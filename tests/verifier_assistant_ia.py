"""
Vérification de la saisie de la clé Groq dans l'application (volet « Assistant IA » de la barre latérale).
Lancer : python tests/verifier_assistant_ia.py

Aucune vraie clé, aucun appel réseau : Groq est simulé. Les clés factices ne sont JAMAIS affichées.

1) Ordre de recherche : clé collée > secrets.toml > variable d'environnement > aucune (mode sans IA)
2) Test de la clé : valide, invalide (401), limite (429), pas d'internet, délai dépassé ; HTTPS, délai maximal,
   et la clé n'apparaît dans aucun message d'erreur
3) Volet de la barre latérale : mode sans IA, activation, erreurs sans plantage, effacement, priorité des secrets
4) Aucune fuite : la clé n'est dans aucun état gardé (journal, dashboard, instantanés de l'autopilote, guide…)
   ni dans aucun export (JSON du dashboard, HTML, recette, Data Story)
"""

import os
import pickle
import sys
from pathlib import Path
from unittest import mock

import requests

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from streamlit.testing.v1 import AppTest  # noqa: E402

from modules import dashboard, recettes  # noqa: E402
from modules.chargement import charger_fichier  # noqa: E402
from modules.guide.llm_groq import URL_MODELES, ErreurLLM, appeler_groq, choisir_cle, tester_cle  # noqa: E402
from modules.story import exports, points  # noqa: E402
from verifier_autopilote import finir_etape  # noqa: E402
from vues.assistant_ia import CLE_SAISIE, CLE_SESSION  # noqa: E402

# Clés FACTICES (jamais affichées : les messages du test disent seulement « clé de la session », etc.)
SESSION, SECRETS, ENVIRONNEMENT = "FACTICE-cle-session-7Hq2", "FACTICE-cle-secrets-9Lm4", "FACTICE-cle-env-3Zx8"


class Reponse:
    def __init__(self, code: int, contenu=None):
        self.status_code, self.contenu = code, contenu or {}

    def json(self):
        return self.contenu


def faux_groq(code=200, exception=None):
    """Une fausse fonction requests.get qui note ce qu'on lui envoie."""
    appels = []

    def envoyer(url, headers, timeout):
        appels.append({"url": url, "headers": headers, "timeout": timeout})
        if exception:
            raise exception
        return Reponse(code)
    envoyer.appels = appels
    return envoyer


# ---------------------------------------------------------------------------
# 1) Ordre de recherche
# ---------------------------------------------------------------------------

class SecretsAbsents:
    """Comme st.secrets sans fichier secrets.toml : toute lecture lève une erreur."""

    def get(self, *_):
        raise FileNotFoundError("pas de secrets.toml")


def verifier_ordre():
    print("1) Ordre de recherche de la clé")
    secrets, env = {"GROQ_API_KEY": SECRETS}, {"GROQ_API_KEY": ENVIRONNEMENT}
    cas = [
        ((SESSION, secrets, env), SESSION, "session"),
        ((None, secrets, env), SECRETS, "secrets"),
        (("", secrets, env), SECRETS, "secrets"),                 # champ vide : ignoré
        (("   ", {}, env), ENVIRONNEMENT, "environnement"),        # espaces seulement : ignoré
        ((None, SecretsAbsents(), env), ENVIRONNEMENT, "environnement"),   # pas de fichier secrets.toml
        ((None, {}, {}), None, None),
        ((None, SecretsAbsents(), {}), None, None),
        ((f"  {SESSION}\n", {}, {}), SESSION, "session"),          # espaces du copier-coller retirés
    ]
    for arguments, cle, source in cas:
        resultat = choisir_cle(*arguments)
        assert resultat[0] == cle and resultat[2] == source, source   # (jamais la clé dans le message)
    assert choisir_cle(None, {"GROQ_API_KEY": SECRETS, "GROQ_MODELE": "autre"}, {})[1] == "autre"
    print("   ✔ clé collée > secrets.toml > variable d'environnement > aucune ; champ vide ou espaces ignorés ; "
          "pas de fichier secrets.toml → sans plantage")


# ---------------------------------------------------------------------------
# 2) Test de la clé
# ---------------------------------------------------------------------------

def verifier_test_de_la_cle():
    print("2) Tester une clé (Groq simulé)")
    envoyer = faux_groq(200)
    tester_cle(f" {SESSION} ", envoyer)
    appel = envoyer.appels[0]
    assert appel["url"] == URL_MODELES and appel["url"].startswith("https://")
    assert appel["headers"]["Authorization"] == f"Bearer {SESSION}" and 0 < appel["timeout"] <= 20
    assert len(envoyer.appels) == 1
    print("   ✔ clé valide : UN seul appel, en HTTPS, avec un délai maximal")
    erreurs = [(faux_groq(401), "cle_refusee", "Clé invalide"), (faux_groq(403), "cle_refusee", "Clé invalide"),
               (faux_groq(429), "limite", "Limite"), (faux_groq(500), "service", "500"),
               (faux_groq(exception=requests.ConnectionError("hors ligne")), "reseau", "connexion internet"),
               (faux_groq(exception=requests.Timeout()), "reseau", "secondes")]
    for envoyer, code, morceau in erreurs:
        try:
            tester_cle(SESSION, envoyer)
            raise AssertionError(f"{code} accepté")
        except ErreurLLM as erreur:
            assert erreur.code == code and morceau in str(erreur), (code, str(erreur))
            assert SESSION not in str(erreur) and "FACTICE" not in str(erreur)
    for vide in ("", "   ", None):
        try:
            tester_cle(vide, faux_groq(200))
            raise AssertionError("clé vide acceptée")
        except ErreurLLM as erreur:
            assert erreur.code == "cle_absente"
    print("   ✔ 401 / 403 → « Clé invalide », 429 → limite, 500, pas d'internet, délai dépassé, champ vide : "
          "message clair, jamais la clé dans le message")
    # Pendant l'utilisation du guide : mêmes erreurs, toujours sans la clé
    for code, attendu in [(401, "cle_refusee"), (429, "limite")]:
        try:
            appeler_groq([], SESSION, envoyer=lambda *a, **k: Reponse(code))
        except ErreurLLM as erreur:
            assert erreur.code == attendu and SESSION not in str(erreur)
    print("   ✔ pendant l'utilisation (guide) : 401 et 429 donnent une ErreurLLM (le guide passe en mode sans IA)")


# ---------------------------------------------------------------------------
# 3) Le volet de la barre latérale
# ---------------------------------------------------------------------------

def lancer(df=None, secrets=None) -> AppTest:
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=240)
    if df is not None:
        app.session_state["donnees"] = df
        app.session_state["donnees_originales"] = df.copy()
        app.session_state["nom_fichier"] = "ventes.csv"
        app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": ";"}
        app.session_state["historique"] = []
    for nom, valeur in (secrets or {}).items():
        app.secrets[nom] = valeur
    return app.run()


def legendes(app) -> str:
    return " ".join(c.value for c in app.caption)


def bouton(app, libelle):
    return next(b for b in app.button if b.label == libelle)


def coller_et_tester(app, cle, envoyer):
    next(t for t in app.text_input if t.label == "Clé Groq").set_value(cle)
    with mock.patch("requests.get", envoyer):
        bouton(app, "Tester et activer").click().run()
    assert not app.exception, app.exception


def verifier_volet():
    print("3) Volet « Assistant IA (optionnel) » de la barre latérale")
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GROQ_API_KEY", None)
        app = lancer()
        champ = next(t for t in app.text_input if t.label == "Clé Groq")
        assert champ.proto.type == champ.proto.PASSWORD                  # champ masqué
        assert "Mode sans IA" in legendes(app) and "Assistant IA (optionnel) » de la barre latérale" in legendes(app)
        assert "disparaît quand vous fermez ou rechargez la page" in legendes(app)
        assert any("console.groq.com/keys" in m.value for m in app.markdown)
        assert not any(b.label == "Effacer la clé" for b in app.button)
        print("   ✔ sans clé : « Mode sans IA », renvoi vers le volet dans le guide, lien et 3 étapes, champ masqué")

        for code, exception, morceau in [(401, None, "Clé invalide"), (429, None, "Limite"),
                                         (200, requests.ConnectionError("hors ligne"), "connexion internet")]:
            coller_et_tester(app, SESSION, faux_groq(code, exception))
            assert any(morceau in e.value for e in app.error), morceau
            assert CLE_SESSION not in app.session_state and "Mode sans IA" in legendes(app)
            assert app.session_state[CLE_SAISIE] == ""                    # champ vidé
        print("   ✔ 401, 429, pas d'internet : message clair, reste en mode sans IA, pas de plantage, champ vidé")

        envoyer = faux_groq(200)
        coller_et_tester(app, SESSION, envoyer)
        assert len(envoyer.appels) == 1
        assert any("Clé valide, assistant activé" in s.value for s in app.success)
        assert "Assistant IA actif" in legendes(app) and "clé collée dans l'application" in legendes(app)
        assert "IA Groq connectée" in legendes(app)                       # le guide utilise la clé
        assert app.session_state[CLE_SESSION] == SESSION and app.session_state[CLE_SAISIE] == ""
        textes = " ".join(e.value for e in list(app.markdown) + list(app.caption) + list(app.success)
                          + list(app.error) + list(app.info) + list(app.warning))
        assert SESSION not in textes and "FACTICE" not in textes
        print("   ✔ clé valide : « Clé valide, assistant activé », état « Assistant IA actif », guide connecté ; "
              "la clé n'est affichée nulle part")

        bouton(app, "Effacer la clé").click().run()
        assert not app.exception and CLE_SESSION not in app.session_state
        assert "Mode sans IA" in legendes(app) and not any(b.label == "Effacer la clé" for b in app.button)
        print("   ✔ « Effacer la clé » : retour au mode sans IA, la clé n'est plus en mémoire")

        app = lancer(secrets={"GROQ_API_KEY": SECRETS})
        assert "fichier .streamlit/secrets.toml" in legendes(app)
        coller_et_tester(app, SESSION, faux_groq(200))
        assert "clé collée dans l'application" in legendes(app)
        bouton(app, "Effacer la clé").click().run()
        assert "fichier .streamlit/secrets.toml" in legendes(app)
        os.environ["GROQ_API_KEY"] = ENVIRONNEMENT
        app = lancer()
        assert "variable d'environnement GROQ_API_KEY" in legendes(app)
        os.environ.pop("GROQ_API_KEY")
        print("   ✔ dans l'application : secrets.toml utilisé sans saisie ; la clé collée passe devant ; "
              "une fois effacée, retour à secrets.toml ; variable d'environnement en dernier")


# ---------------------------------------------------------------------------
# 4) Aucune fuite dans les états gardés ni dans les exports
# ---------------------------------------------------------------------------

def contient_la_cle(valeur) -> bool:
    try:
        return SESSION.encode() in pickle.dumps(valeur)
    except Exception:  # objet impossible à sérialiser (ex. fonction) : on lit son texte
        return SESSION in repr(valeur)


def verifier_fuites():
    print("4) La clé n'est copiée nulle part")
    df = charger_fichier("ventes.csv", (RACINE / "data" / "ventes.csv").read_bytes())[0]
    app = lancer(df)
    coller_et_tester(app, SESSION, faux_groq(200))
    # Un peu d'activité : un graphique dans le dashboard, l'autopilote lancé (instantanés de l'état)
    app.switch_page("vues/visualisation.py").run()
    bouton(app, "Ajouter au dashboard").click().run()
    assert not app.exception
    with mock.patch("modules.guide.llm_groq.requests.post", side_effect=requests.ConnectionError("hors ligne")):
        next(t for t in app.toggle if t.label == "Mode Autopilote").set_value(True).run()
        app.text_area[0].set_value("Analyser les ventes").run()
        bouton(app, "Lancer l'autopilote").click().run()
        if "autopilote" not in app.session_state:   # but jugé vague : on choisit le premier but proposé
            app.button(key="auto_proposition_0").click().run()
        next(t for t in app.toggle if t.label == "Questions de compréhension").set_value(False).run()
        finir_etape(app)                            # une étape jouée : un instantané de l'état est gardé
        finir_etape(app)
    assert not app.exception, app.exception
    etat = app.session_state.to_dict()
    assert "autopilote" in etat and etat.get("journal") and etat["dashboard"]["elements"]
    assert etat["autopilote"]["etats"] and "autopilote_sauvegarde" in etat   # des instantanés existent bien
    fuites = [nom for nom, valeur in etat.items() if nom != CLE_SESSION and contient_la_cle(valeur)]
    assert not fuites, f"clé trouvée dans : {fuites}"
    print(f"   ✔ {len(etat)} entrées de la mémoire vérifiées (journal, dashboard, guide, instantanés de l'autopilote…) : "
          "la clé n'est que dans sa propre case")

    sauvegarde = dashboard.construire_sauvegarde(etat["dashboard"], etat["historique"], "ventes.csv")
    textes = {"sauvegarde JSON du dashboard": dashboard.vers_json(sauvegarde),
              "export HTML du dashboard": dashboard.exporter_html(etat["dashboard"], df),
              "recette JSON": recettes.vers_json(recettes.creer_recette(etat["historique"], list(df.columns), "ventes.csv")),
              "Data Story HTML": exports.exporter_html(points.analyser(df, "ventes.csv"))}
    for nom, texte in textes.items():
        assert SESSION not in texte and "FACTICE" not in texte, nom
    fichiers = [f for f in RACINE.rglob("*") if f.is_file() and ".venv" not in f.parts and ".git" not in f.parts
                and "__pycache__" not in f.parts and f.name != Path(__file__).name]
    assert not any(SESSION.encode() in f.read_bytes() for f in fichiers)
    assert not (RACINE / ".streamlit" / "secrets.toml").exists()
    print(f"   ✔ exports ({', '.join(textes)}) : sans la clé ; aucun fichier du projet ne la contient "
          f"({len(fichiers)} fichiers lus), aucun secrets.toml créé")


if __name__ == "__main__":
    verifier_ordre()
    verifier_test_de_la_cle()
    verifier_volet()
    verifier_fuites()
    print("\nToutes les vérifications de l'assistant IA sont passées ✅")
