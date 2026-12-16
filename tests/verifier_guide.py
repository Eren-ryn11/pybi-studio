"""
Vérifications du guide (Phase 3, bloc A).

Lancement (depuis la racine du projet) :  python tests/verifier_guide.py

Une FAUSSE IA remplace Groq : elle renvoie des réponses JSON préparées à l'avance
(ou des erreurs), ce qui permet de tout tester sans clé ni internet.
"""

import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from modules.chargement import charger_fichier
from modules.dashboard import nouvel_element
from modules.filtres import appliquer_filtres
from modules.graphiques import creer_figure
from modules.guide import evenements, mode_scripte, moteur, plan
from modules.guide.actions import ErreurAction, valider_action
from modules.guide.llm_groq import ErreurLLM, appeler_groq, lire_configuration, lire_json
from modules.kpi import calculer_kpi
from modules.qualite import bornes_iqr, format_nombre
from verifier_etape3_4 import preparer, widget


FICHIERS = ["ventes.csv", "etudiants.csv", "ingenierie.xlsx"]
EXEMPLES = FICHIERS
TERMES = mode_scripte.TERMES


def brut(fichier: str) -> pd.DataFrame:
    return charger_fichier(fichier, (RACINE / "data" / fichier).read_bytes())[0]


def lancer(df: pd.DataFrame | None, nom: str = "", ia=None) -> AppTest:
    """L'application avec (ou sans) données, et (ou sans) fausse IA."""
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=180)
    if df is not None:
        app.session_state["donnees"] = df
        app.session_state["donnees_originales"] = df.copy()
        app.session_state["nom_fichier"] = nom
        app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
        app.session_state["historique"] = []
    if ia is not None:
        app.session_state["llm_de_test"] = ia
    return app.run()


def guide(app) -> dict:
    return app.session_state["guide"]


def cliquer(app, libelle: str):
    widget(app.button, libelle).click().run()
    assert not app.exception, (libelle, app.exception)


def ecrire(app, texte: str):
    app.chat_input[0].set_value(texte).run()
    assert not app.exception, (texte, app.exception)


def textes(app) -> str:
    return "\n".join(m["texte"] for m in guide(app)["messages"])


def derouler(app, max_tours: int = 30) -> int:
    """Suit le guide jusqu'au bout : « Fais-le pour moi », et répond à chaque question."""
    tours, bloque = 0, 0
    while guide(app)["phase"] != "termine" and tours < max_tours:
        tours += 1
        g = guide(app)
        avant = (len(g["messages"]), [e["statut"] for e in g["plan"]])
        if g["question"] and g["question"].get("libre"):
            ecrire(app, "Pour que les calculs restent justes et éviter les erreurs")
        elif g["question"]:
            widget(app.radio, "Ta réponse").set_value(g["question"]["bonne"]).run()
            cliquer(app, "Valider ma réponse")
        else:
            cliquer(app, "Fais-le pour moi")
        apres = (len(guide(app)["messages"]), [e["statut"] for e in guide(app)["plan"]])
        bloque = bloque + 1 if apres[1] == avant[1] and not guide(app)["question"] else 0
        if bloque >= 3:
            raise AssertionError(f"Le guide tourne en rond : {g['messages'][-1]['texte'][:200]}")
    assert guide(app)["phase"] == "termine", textes(app)[-1500:]
    return tours


class FausseIA:
    """Simule Groq : une réponse JSON par type de tâche, et garde une copie de tout ce qui est envoyé."""

    def __init__(self, objectif=None, discussion=None, dashboard=None, erreur=None):
        self.objectif, self.discussion, self.dashboard, self.erreur = objectif, discussion, dashboard, erreur
        self.appels = []

    def __call__(self, messages):
        demande = json.loads(messages[-1]["content"])
        tache = demande["tache"].split(" :")[0]
        self.appels.append({"tache": tache, "messages": messages, "taille": len(json.dumps(messages))})
        if self.erreur:
            raise self.erreur
        if tache == "interpreter_but":
            return {"message": "J'ai compris ton but.", "objectif": self.objectif}
        if tache == "commenter":
            return {"message": "Commentaire de la fausse IA.", "action": None}
        if tache == "evaluer":
            return {"message": "Évaluation de la fausse IA : c'est juste.", "evaluation": "juste"}
        if tache == "dashboard":
            return {"message": "Voici ton dashboard.", "action": self.dashboard}
        return self.discussion or {"message": "Réponse libre.", "action": None}


# ---------------------------------------------------------------------------
# 1) Parcours complet SANS IA sur les 3 fichiers
# ---------------------------------------------------------------------------

def verifier_parcours_sans_ia():
    print("1) Parcours complet sans IA (objectifs proposés, QCM, « Fais-le pour moi »)")
    for fichier, numero in [("ingenierie.xlsx", 0), ("ventes.csv", 1), ("etudiants.csv", 2), ("etudiants.csv", 0)]:
        app = lancer(brut(fichier), fichier)
        cliquer(app, "Démarrer une analyse")
        assert "Le connais-tu" in textes(app)
        cliquer(app, "Non, aide-moi")
        assert len(guide(app)["propositions"]) == 3
        objectif = guide(app)["propositions"][numero]
        cliquer(app, f"Objectif {numero + 1}")
        tours = derouler(app)

        g = guide(app)
        types = [e["type"] for e in app.session_state["journal"]]
        assert "etape_preparation" in types and "graphique_ajoute" in types
        nb_questions = sum(m["texte"] == f"**{mode_scripte.QUESTION}**" for m in g["messages"])
        assert nb_questions >= 3 and "Bravo" in textes(app)
        if objectif["type"] == "prediction":
            assert app.session_state["ml_resultats"]["cible"] == objectif["cible"]
            if fichier == "etudiants.csv":  # Admis = Moyenne ≥ 10 : le guide doit écarter la fuite
                assert "Moyenne" not in app.session_state["ml_resultats"]["colonnes"]
        else:
            assert len(app.session_state["dashboard"]["elements"]) >= 2
        etapes = " · ".join(f"{e['cle']}={e['statut']}" for e in g["plan"])
        print(f"   ✔ {fichier} — « {objectif['texte']} » : terminé en {tours} clics, "
              f"{len(app.session_state['historique'])} étape(s) de préparation, {nb_questions} questions | {etapes}")


# ---------------------------------------------------------------------------
# 2) Parcours complet AVEC une fausse IA
# ---------------------------------------------------------------------------

BUTS = {  # but écrit par l'utilisateur -> objectif que renvoie la fausse IA
    "ventes.csv": ("Je veux comparer le chiffre d'affaires selon la région",
                   {"type": "comparaison", "texte": "Quelle région rapporte le plus ?",
                    "colonnes": ["Région", "Chiffre d'affaires (€)"], "cible": None}),
    "etudiants.csv": ("Je veux savoir si on peut prédire l'admission",
                      {"type": "prediction", "texte": "Peut-on prédire l'admission ?", "colonnes": ["Admis"],
                       "cible": "Admis"}),
    "ingenierie.xlsx": ("Suivre la consommation dans le temps",
                        {"type": "evolution", "texte": "Comment évolue la consommation ?",
                         "colonnes": ["Date mesure", "Consommation (kWh)"], "cible": None}),
}


def verifier_parcours_avec_ia():
    print("2) Parcours complet avec une fausse IA (but écrit, réponses libres évaluées)")
    for fichier, (but, objectif) in BUTS.items():
        df = brut(fichier)
        ia = FausseIA(objectif=objectif)
        app = lancer(df, fichier, ia)
        cliquer(app, "Démarrer une analyse")
        cliquer(app, "Oui, je le connais")
        ecrire(app, but)
        assert guide(app)["objectif"]["colonnes"] == objectif["colonnes"]
        derouler(app)

        taches = {a["tache"] for a in ia.appels}
        assert {"interpreter_but", "commenter", "evaluer"} <= taches, taches
        assert "Commentaire de la fausse IA." in textes(app) and "Évaluation de la fausse IA" in textes(app)
        # Les faits (chiffres) restent ceux de pandas, même avec l'IA
        for evenement in app.session_state["journal"]:
            if evenement["type"] in evenements.EVENEMENTS_A_COMMENTER:
                assert evenements.decrire(evenement) in textes(app), evenements.decrire(evenement)

        # Ce qui est envoyé : jamais les lignes du fichier
        envoye = " ".join(json.dumps(a["messages"], ensure_ascii=False) for a in ia.appels)
        premiere_colonne = df.columns[0]
        valeurs_identifiant = df[premiere_colonne].dropna().astype(str).unique()
        if len(valeurs_identifiant) > 50:  # colonne de type identifiant : aucune valeur ne doit partir
            assert not any(f'"{v}"' in envoye for v in valeurs_identifiant[:200]), "valeur d'identifiant envoyée"
        taille_max = max(a["taille"] for a in ia.appels)
        assert taille_max < 40_000, taille_max
        print(f"   ✔ {fichier} — « {but} » : {len(ia.appels)} appels à l'IA ({', '.join(sorted(taches))}), "
              f"message le plus gros : {taille_max // 1000} ko, aucune ligne du fichier envoyée")

    # Objectif invalide renvoyé par l'IA -> le guide comprend le but tout seul (mots-clés)
    ia = FausseIA(objectif={"type": "prediction", "colonnes": ["Colonne inventée"], "cible": "Colonne inventée"})
    app = lancer(preparer(RACINE / "data" / "etudiants.csv"), "etudiants.csv", ia)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Oui, je le connais")
    ecrire(app, "Je veux prédire l'admission (Admis)")
    assert guide(app)["objectif"]["cible"] == "Admis"
    print("   ✔ objectif invalide proposé par l'IA (colonne inventée) : ignoré, but compris par mots-clés")


# ---------------------------------------------------------------------------
# 3) Mode sans IA : erreurs de l'IA en cours de route
# ---------------------------------------------------------------------------

def verifier_ia_en_panne():
    print("3) IA indisponible : le guide continue sans elle")
    for erreur in [ErreurLLM("Impossible de joindre l'IA Groq : vérifie ta connexion internet.", "reseau"),
                   ErreurLLM("Limite d'utilisation gratuite de Groq atteinte : réessaie dans une minute.", "limite"),
                   ErreurLLM("L'IA a répondu dans un format inattendu (JSON invalide).", "json")]:
        ia = FausseIA(erreur=erreur)
        app = lancer(brut("ventes.csv"), "ventes.csv", ia)
        cliquer(app, "Démarrer une analyse")
        cliquer(app, "Oui, je le connais")
        ecrire(app, "Comparer le chiffre d'affaires par région")
        assert guide(app)["objectif"]["type"] == "comparaison"   # compris par mots-clés
        derouler(app)
        assert textes(app).count(str(erreur)) == 1                # prévenu une seule fois
        assert "Bravo" in textes(app)                              # questions à choix multiples
        print(f"   ✔ erreur « {erreur.code} » : prévenu une fois, parcours terminé en mode scripté")

    # Pas de clé : mode sans IA dès le départ, sans aucun appel
    app = lancer(brut("ventes.csv"), "ventes.csv")
    cliquer(app, "Démarrer une analyse")
    assert any("Mode sans IA" in c.value for c in app.caption)
    print("   ✔ pas de clé API : badge « Mode sans IA », le guide fonctionne (voir parcours 1)")


# ---------------------------------------------------------------------------
# 4) Liste blanche : actions valides et invalides
# ---------------------------------------------------------------------------

def refuser(action, df, attendu: str):
    try:
        valider_action(action, df, EXEMPLES, TERMES)
    except ErreurAction as erreur:
        assert attendu in str(erreur), (action, str(erreur))
        return str(erreur)
    raise AssertionError(f"Action acceptée à tort : {action}")


def verifier_liste_blanche():
    print("4) Liste blanche : validation des actions")
    df = preparer(RACINE / "data" / "ventes.csv")
    valides = [
        {"nom": "aller_a_la_page", "parametres": {"page": "qualite"}},
        {"nom": "choisir_exemple", "parametres": {"fichier": "ventes.csv"}},
        {"nom": "appliquer_etape_preparation", "parametres": {"etape": {"action": "supprimer_doublons"}}},
        {"nom": "appliquer_etape_preparation",
         "parametres": {"etape": {"action": "valeurs_manquantes", "colonne": "Canal", "methode": "plus_frequente"}}},
        {"nom": "definir_graphique", "parametres": {"definition": {"type": "barres", "x": "Région",
                                                                   "y": "Chiffre d'affaires (€)", "agregation": "somme"}}},
        {"nom": "definir_graphique", "parametres": {"definition": {"type": "lignes", "x": "Date",
                                                                   "y": "Quantité", "periode": "mois"}}},
        {"nom": "ajouter_kpi", "parametres": {"colonne": "Quantité", "calcul": "somme"}},
        {"nom": "ajouter_kpi", "parametres": {"colonne": None, "calcul": "nombre"}},
        {"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Canal", "type": "categories",
                                                           "valeurs": ["Magasin"]}}},
        {"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Quantité", "type": "plage", "min": 2, "max": 5}}},
        {"nom": "construire_dashboard", "parametres": {"titre": "Test", "kpis": [{"colonne": None, "calcul": "nombre"}],
                                                       "graphiques": [{"type": "camembert", "x": "Canal"}]}},
        {"nom": "entrainer_modele", "parametres": {"cible": "Canal"}},
        {"nom": "expliquer_terme", "parametres": {"terme": "r²"}},
    ]
    for action in valides:
        propre = valider_action(action, df, EXEMPLES, TERMES)
        assert propre["nom"] == action["nom"]
    print(f"   ✔ {len(valides)} actions valides acceptées (chacune essayée à blanc avec les fonctions de modules/)")

    # Paramètres en trop : supprimés (seules les clés connues passent)
    propre = valider_action({"nom": "appliquer_etape_preparation",
                             "parametres": {"etape": {"action": "supprimer_doublons", "code": "__import__('os')"}}},
                            df, EXEMPLES, TERMES)
    assert propre["parametres"]["etape"] == {"action": "supprimer_doublons"}
    print("   ✔ clé inconnue glissée dans une étape (« code ») : retirée avant exécution")

    invalides = [
        ({"nom": "executer_code", "parametres": {"code": "import os; os.remove('x')"}}, "refusée"),
        ({"nom": "eval", "parametres": {}}, "refusée"),
        ("supprime tout", "mal formée"),
        ({"nom": "aller_a_la_page", "parametres": {"page": "admin"}}, "impossible"),
        ({"nom": "choisir_exemple", "parametres": {"fichier": "../../etc/passwd"}}, "impossible"),
        ({"nom": "appliquer_etape_preparation", "parametres": {"etape": {"action": "valeurs_manquantes",
                                                                         "colonne": "Inventée", "methode": "mediane"}}},
         "n'existe pas"),
        ({"nom": "appliquer_etape_preparation", "parametres": {"etape": {"action": "valeurs_manquantes",
                                                                         "colonne": "Canal", "methode": "moyenne"}}},
         "impossible"),  # pas de moyenne sur du texte
        ({"nom": "appliquer_etape_preparation", "parametres": {"etape": {"action": "rm -rf"}}}, "impossible"),
        ({"nom": "appliquer_etape_preparation", "parametres": {"etape": {"action": "harmoniser_texte",
                                                                         "colonne": "Devise"}}}, "ne changerait rien"),
        ({"nom": "appliquer_etape_preparation", "parametres": {"etape": "supprimer_doublons"}}, "objet JSON"),
        ({"nom": "definir_graphique", "parametres": {"definition": {"type": "camembert", "x": "Quantité",
                                                                   "y": "Région"}}}, "nombres"),
        ({"nom": "definir_graphique", "parametres": {"definition": {"type": "nuage", "x": "Région",
                                                                   "y": "Quantité"}}}, "impossible"),
        ({"nom": "definir_graphique", "parametres": {"definition": {"type": "camembert_3d", "x": "Région"}}}, "impossible"),
        ({"nom": "ajouter_kpi", "parametres": {"colonne": "Région", "calcul": "somme"}}, "impossible"),
        ({"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Canal", "type": "categories",
                                                            "valeurs": ["Téléportation"]}}}, "absente"),
        ({"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Quantité", "type": "plage",
                                                            "min": 1000, "max": 2000}}}, "aucune ligne"),
        ({"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Canal", "type": "plage", "min": 1,
                                                            "max": 2}}}, "impossible"),
        ({"nom": "construire_dashboard", "parametres": {"graphiques": [{"type": "nuage", "x": "Inventée"}]}},
         "Aucun élément valide"),
        ({"nom": "entrainer_modele", "parametres": {"cible": "Devise"}}, "une seule catégorie"),
        ({"nom": "entrainer_modele", "parametres": {"cible": "Région", "tache": "regression"}}, "impossible"),
        ({"nom": "expliquer_terme", "parametres": {"terme": "astrologie"}}, "pas de mini-cours"),
    ]
    for action, attendu in invalides:
        refuser(action, df, attendu)
    message = refuser({"nom": "ajouter_kpi", "parametres": {"colonne": "Quantité", "calcul": "somme"}}, None,
                      "Aucune donnée")
    print(f"   ✔ {len(invalides) + 1} actions invalides refusées avec un message clair, ex. « {message} »")

    # Dashboard partiellement valide : les bons éléments sont gardés, les autres expliqués
    propre = valider_action({"nom": "construire_dashboard", "parametres": {
        "kpis": [{"colonne": "Quantité", "calcul": "somme"}, {"colonne": "Région", "calcul": "moyenne"}],
        "graphiques": [{"type": "barres", "x": "Région"}, {"type": "nuage", "x": "Inventée", "y": "Quantité"}]}},
        df, EXEMPLES, TERMES)["parametres"]
    assert len(propre["kpis"]) == 1 and len(propre["graphiques"]) == 1 and len(propre["refus"]) == 2
    print("   ✔ dashboard à moitié valide : 2 éléments gardés, 2 écartés avec leur raison")


def verifier_actions_ia_dans_l_interface():
    print("5) Actions proposées par l'IA dans l'interface : validées, confirmées ou refusées")
    df = preparer(RACINE / "data" / "ventes.csv")
    refus = [
        {"message": "Je lance du code.", "action": {"nom": "executer_python", "parametres": {"code": "print(1)"}}},
        {"message": "Je nettoie.", "action": {"nom": "appliquer_etape_preparation",
                                             "parametres": {"etape": {"action": "supprimer_colonne",
                                                                      "colonne": "Colonne inventée"}}}},
        {"message": "Je filtre.", "action": {"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Canal"}}}},
        {"message": "Texte.", "action": "DROP TABLE"},
    ]
    for reponse in refus:
        ia = FausseIA(discussion=reponse)
        app = lancer(df, "ventes.csv", ia)
        cliquer(app, "Démarrer une analyse")
        cliquer(app, "Non, aide-moi")
        cliquer(app, "Objectif 1")
        avant = app.session_state["donnees"].copy()
        ecrire(app, "Que me conseilles-tu ?")
        assert "Action refusée" in textes(app) and not app.exception
        assert app.session_state["donnees"].equals(avant) and not guide(app)["action_proposee"]
    print(f"   ✔ {len(refus)} actions dangereuses ou invalides de l'IA refusées dans le chat, données intactes")

    # Action valide qui modifie : proposée, puis exécutée seulement après « Oui, fais-le »
    graphique = {"nom": "definir_graphique", "parametres": {"definition": {"type": "barres", "x": "Région",
                                                                          "y": "Quantité", "agregation": "somme"}}}
    ia = FausseIA(discussion={"message": "Je te propose ce graphique.", "action": graphique})
    app = lancer(df, "ventes.csv", ia)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")
    ecrire(app, "Un graphique des quantités par région ?")
    assert guide(app)["action_proposee"] and not app.session_state["dashboard"]["elements"]
    cliquer(app, "Non merci")
    assert not app.session_state["dashboard"]["elements"]
    ecrire(app, "Un graphique des quantités par région ?")
    cliquer(app, "Oui, fais-le")
    elements = app.session_state["dashboard"]["elements"]
    assert len(elements) == 1 and elements[0]["definition"]["x"] == "Région"
    print("   ✔ action valide de l'IA : rien n'est fait avant « Oui, fais-le » ; « Non merci » l'annule")

    # Navigation proposée par l'IA : exécutée tout de suite (ne modifie rien)
    ia = FausseIA(discussion={"message": "Regarde la qualité.",
                              "action": {"nom": "aller_a_la_page", "parametres": {"page": "qualite"}}})
    app = lancer(df, "ventes.csv", ia)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")
    ecrire(app, "Où vois-je les problèmes ?")
    assert app.session_state["page_ouverte"] == "qualite"
    print("   ✔ « aller_a_la_page » proposée par l'IA : page Qualité ouverte directement")


# ---------------------------------------------------------------------------
# 6) Erreurs de l'API Groq (fausse fonction d'envoi HTTP)
# ---------------------------------------------------------------------------

def fausse_reponse(code: int, contenu) -> requests.Response:
    reponse = requests.Response()
    reponse.status_code = code
    reponse._content = (contenu if isinstance(contenu, bytes) else json.dumps(contenu).encode())
    return reponse


def reponse_groq(texte: str) -> dict:
    return {"choices": [{"message": {"content": texte}}]}


def verifier_erreurs_groq():
    print("6) Erreurs de l'API Groq")
    messages = [{"role": "user", "content": "{}"}]

    def lever(exception):
        def envoyer(*args, **kwargs):
            raise exception
        return envoyer

    def repondre(code, contenu):
        return lambda *args, **kwargs: fausse_reponse(code, contenu)

    cas = [
        ("pas de clé", None, None, "cle_absente"),
        ("pas d'internet", "cle", lever(requests.ConnectionError("hors ligne")), "reseau"),
        ("délai dépassé", "cle", lever(requests.Timeout("trop long")), "reseau"),
        ("limite atteinte (429)", "cle", repondre(429, {"error": "rate limit"}), "limite"),
        ("clé refusée (401)", "cle", repondre(401, {"error": "invalid key"}), "cle_refusee"),
        ("erreur serveur (500)", "cle", repondre(500, {"error": "boom"}), "service"),
        ("réponse illisible", "cle", repondre(200, b"<html>pas du json</html>"), "json"),
        ("JSON invalide dans le message", "cle", repondre(200, reponse_groq("Bonjour, voici ma réponse")), "json"),
        ("JSON sans « message »", "cle", repondre(200, reponse_groq('{"action": null}')), "json"),
    ]
    for description, cle, envoyer, code in cas:
        try:
            appeler_groq(messages, cle, envoyer=envoyer) if envoyer else appeler_groq(messages, cle)
        except ErreurLLM as erreur:
            assert erreur.code == code, (description, erreur.code)
            print(f"   ✔ {description} → « {erreur} »")
            continue
        raise AssertionError(description)

    # Réponses correctes, y compris entourées de ```json
    ok = appeler_groq(messages, "cle", envoyer=repondre(200, reponse_groq('{"message": "Salut", "action": null}')))
    assert ok == {"message": "Salut", "action": None}
    assert lire_json('```json\n{"message": "ok"}\n```') == {"message": "ok"}
    assert lire_json('Voici : {"message": "ok", "action": null} !')["message"] == "ok"
    assert lire_configuration({}) == (None, "llama-3.3-70b-versatile")
    assert lire_configuration({"GROQ_API_KEY": "abc", "GROQ_MODELE": "autre"}) == ("abc", "autre")
    print("   ✔ réponses valides lues (y compris entourées de ```json) ; clé et modèle lus dans les secrets")


# ---------------------------------------------------------------------------
# 7) Le guide donne le même résultat que les actions manuelles
# ---------------------------------------------------------------------------

def executer_par_le_guide(df, nom, action) -> AppTest:
    """Fait exécuter une action par le guide, par le vrai chemin de l'interface (« Oui, fais-le »)."""
    app = lancer(df, nom)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")
    app.session_state["guide"]["action_proposee"] = valider_action(action, df, EXEMPLES, TERMES)
    app.run()
    cliquer(app, "Oui, fais-le")
    return app


def verifier_equivalence():
    print("7) Actions du guide = actions manuelles")
    df = preparer(RACINE / "data" / "etudiants.csv")

    # a) Préparation : valeurs manquantes de « Note maths » par la médiane
    manuel = lancer(df, "etudiants.csv")
    manuel.switch_page("vues/preparation.py").run()
    widget(manuel.selectbox, "Opération").set_value("Valeurs manquantes").run()
    widget(manuel.selectbox, "Colonne").set_value("Note maths").run()
    widget(manuel.radio, "Que faire des cellules vides ?").set_value("mediane").run()
    cliquer(manuel, "Appliquer")
    etape = {"action": "valeurs_manquantes", "colonne": "Note maths", "methode": "mediane"}
    par_guide = executer_par_le_guide(df, "etudiants.csv", {"nom": "appliquer_etape_preparation",
                                                            "parametres": {"etape": etape}})
    assert manuel.session_state["historique"] == par_guide.session_state["historique"] == [etape]
    pd.testing.assert_frame_equal(manuel.session_state["donnees"], par_guide.session_state["donnees"])
    print("   ✔ préparation (valeurs manquantes → médiane) : mêmes données, même historique")

    # b) Graphique : moyenne de « Moyenne » par « Filière »
    manuel = lancer(df, "etudiants.csv")
    manuel.switch_page("vues/visualisation.py").run()
    widget(manuel.selectbox, "Axe X").set_value("Filière").run()
    widget(manuel.selectbox, "Axe Y (valeur)").set_value("Moyenne").run()
    widget(manuel.selectbox, "Calcul").set_value("moyenne").run()
    cliquer(manuel, "Ajouter au dashboard")
    par_guide = executer_par_le_guide(df, "etudiants.csv", {"nom": "definir_graphique", "parametres": {
        "definition": {"type": "barres", "x": "Filière", "y": "Moyenne", "agregation": "moyenne"}}})
    a = manuel.session_state["dashboard"]["elements"][0]
    b = par_guide.session_state["dashboard"]["elements"][0]
    assert a["definition"] == b["definition"] and a["titre"] == b["titre"], (a["definition"], b["definition"])
    fig_a, fig_b = creer_figure(df, a["definition"])[0], creer_figure(df, b["definition"])[0]
    assert list(fig_a.data[0].y) == list(fig_b.data[0].y)
    print(f"   ✔ graphique : même définition, même titre (« {a['titre']} »), mêmes valeurs tracées")

    # c) KPI : moyenne de « Âge »
    manuel = lancer(df, "etudiants.csv")
    manuel.switch_page("vues/visualisation.py").run()
    widget(manuel.selectbox, "Colonne du KPI").set_value("Âge").run()
    widget(manuel.selectbox, "Calcul du KPI").set_value("moyenne").run()
    cliquer(manuel, "Ajouter le KPI au dashboard")
    par_guide = executer_par_le_guide(df, "etudiants.csv", {"nom": "ajouter_kpi",
                                                            "parametres": {"colonne": "Âge", "calcul": "moyenne"}})
    a = manuel.session_state["dashboard"]["elements"][0]
    b = par_guide.session_state["dashboard"]["elements"][0]
    assert a["definition"] == b["definition"] and calculer_kpi(df, a["definition"]) == calculer_kpi(df, b["definition"])
    print(f"   ✔ KPI : même définition, même valeur ({calculer_kpi(df, a['definition'])['texte']})")

    # d) Filtre global du dashboard : « Filière » = deux valeurs
    filieres = sorted(df["Filière"].dropna().unique())[:2]
    element = nouvel_element("kpi", "Nombre", {"colonne": None, "calcul": "nombre", "libelle": "Nombre"}, [])
    manuel = lancer(df, "etudiants.csv")
    manuel.session_state["dashboard"] = {"elements": [element], "filtres": [], "titre": ""}
    manuel.switch_page("vues/dashboard.py").run()
    version = manuel.session_state["version_donnees"] if "version_donnees" in manuel.session_state else 0
    manuel.multiselect(key=f"dash_{version}_colonnes").set_value(["Filière"]).run()
    manuel.multiselect(key=f"dash_{version}_Filière").set_value(filieres).run()
    assert not manuel.exception
    filtre_manuel = manuel.session_state["dashboard"]["filtres"]
    par_guide = lancer(df, "etudiants.csv")
    par_guide.session_state["dashboard"] = {"elements": [element], "filtres": [], "titre": ""}
    cliquer(par_guide, "Démarrer une analyse")
    cliquer(par_guide, "Non, aide-moi")
    cliquer(par_guide, "Objectif 1")
    par_guide.session_state["guide"]["action_proposee"] = valider_action(
        {"nom": "definir_filtre", "parametres": {"filtre": {"colonne": "Filière", "type": "categories",
                                                           "valeurs": filieres}}}, df, EXEMPLES, TERMES)
    par_guide.run()
    cliquer(par_guide, "Oui, fais-le")
    filtre_guide = par_guide.session_state["dashboard"]["filtres"]
    assert filtre_manuel == filtre_guide, (filtre_manuel, filtre_guide)
    nb = len(appliquer_filtres(df, filtre_guide)[0])
    assert any(f":material/filter_alt: {nb} ligne(s)" in c.value for c in par_guide.caption)
    print(f"   ✔ filtre global : même filtre, {nb} lignes gardées dans les deux cas")

    # e) Machine Learning : prédire « Filière »
    manuel = lancer(df, "etudiants.csv")
    manuel.switch_page("vues/machine_learning.py").run()
    widget(manuel.selectbox, "Colonne à prédire").set_value("Filière").run()
    cliquer(manuel, "Entraîner les modèles")
    par_guide = executer_par_le_guide(df, "etudiants.csv", {"nom": "entrainer_modele", "parametres": {"cible": "Filière"}})
    a, b = manuel.session_state["ml_resultats"], par_guide.session_state["ml_resultats"]
    assert a["colonnes"] == b["colonnes"] and a["meilleur"] == b["meilleur"]
    for m1, m2 in zip(a["modeles"], b["modeles"]):
        assert all(np.isclose(m1["metriques"][k], m2["metriques"][k]) for k in m1["metriques"])
    # La page Machine Learning affiche directement les résultats du guide (pas de « vos choix ont changé »)
    assert par_guide.session_state["page_ouverte"] == "machine_learning"
    assert not any("ont changé" in i.value for i in par_guide.info)
    assert any(s.value.startswith("**Verdict") for s in list(par_guide.success) + list(par_guide.warning)
               + list(par_guide.error))
    print("   ✔ Machine Learning : mêmes colonnes, même meilleur modèle, mêmes métriques ; la page affiche "
          "les résultats du guide")


# ---------------------------------------------------------------------------
# 8) Le guide détecte les actions faites à la main
# ---------------------------------------------------------------------------

def verifier_detection():
    print("8) Détection des actions de l'utilisateur (journal d'événements)")
    df = preparer(RACINE / "data" / "ventes.csv")
    app = lancer(df, "ventes.csv")
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 2")

    def dernier():
        return app.session_state["journal"][-1]

    # Étape de préparation à la main
    app.switch_page("vues/preparation.py").run()
    widget(app.selectbox, "Opération").set_value("Valeurs manquantes").run()
    widget(app.selectbox, "Colonne").set_value("Canal").run()
    widget(app.radio, "Que faire des cellules vides ?").set_value("supprimer").run()
    cliquer(app, "Appliquer")
    evenement = next(e for e in reversed(app.session_state["journal"]) if e["type"] == "etape_preparation")
    assert evenement["source"] == "utilisateur"
    assert evenement["details"]["lignes_avant"] - evenement["details"]["lignes_apres"] == df["Canal"].isna().sum()
    assert evenements.decrire(evenement) in textes(app) and guide(app)["question"]
    print(f"   ✔ étape appliquée à la main → « {evenements.decrire(evenement)} » + commentaire + question")
    cliquer(app, "Passer")

    # Graphique ajouté à la main
    app.switch_page("vues/visualisation.py").run()
    widget(app.selectbox, "Axe X").set_value("Région").run()
    cliquer(app, "Ajouter au dashboard")
    assert any(e["type"] == "graphique_ajoute" for e in app.session_state["journal"])
    assert "Graphique « Nombre de lignes par Région » ajouté" in textes(app)
    print("   ✔ graphique ajouté à la main → événement « graphique_ajoute » commenté")
    cliquer(app, "Passer")

    # Filtre sur la page Visualisation
    version = app.session_state["version_donnees"]
    app.multiselect(key=f"visu_{version}_colonnes").set_value(["Canal"]).run()
    app.multiselect(key=f"visu_{version}_Canal").set_value(["Magasin"]).run()
    evenement = next(e for e in reversed(app.session_state["journal"]) if e["type"] == "filtre_modifie")
    attendu = int((app.session_state["donnees"]["Canal"] == "Magasin").sum())
    assert evenement["details"]["lignes_restantes"] == attendu
    print(f"   ✔ filtre → « {evenements.decrire(evenement)} » (compte vérifié avec pandas)")
    cliquer(app, "Passer")

    # Modèle entraîné à la main
    app.switch_page("vues/machine_learning.py").run()
    cliquer(app, "Entraîner les modèles")
    evenement = next(e for e in reversed(app.session_state["journal"]) if e["type"] == "modele_entraine")
    assert evenements.decrire(evenement) in textes(app)
    print(f"   ✔ modèle entraîné à la main → « {evenements.decrire(evenement)[:90]}… »")

    # Ouvrir une page ne déclenche pas de question
    cliquer(app, "Passer")
    nb = len(guide(app)["messages"])
    app.switch_page("vues/qualite.py").run()
    assert dernier()["type"] == "page_visitee" and guide(app)["question"] is None
    print("   ✔ simple ouverture de page : notée (pour le plan) mais ni commentée ni questionnée")


# ---------------------------------------------------------------------------
# 9) Mode professeur, dashboard en une phrase, instructions
# ---------------------------------------------------------------------------

def verifier_professeur_et_dashboard():
    print("9) Mode professeur et dashboard en une phrase")
    df = preparer(RACINE / "data" / "etudiants.csv")
    app = lancer(df, "etudiants.csv")
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")

    ecrire(app, "Explique-moi la médiane de l'âge")
    assert f"médiane = {format_nombre(round(df['Âge'].median(), 2))}" in guide(app)["messages"][-1]["texte"]
    ecrire(app, "c'est quoi l'IQR ?")
    bas, haut = bornes_iqr(df["Âge"])
    cours = guide(app)["messages"][-1]["texte"]
    assert "IQR" in cours and "Q1" in cours
    print(f"   ✔ « explique-moi la médiane de l'âge » → médiane pandas ({format_nombre(df['Âge'].median())}) ; IQR expliqué")

    app.switch_page("vues/machine_learning.py").run()
    cliquer(app, "Entraîner les modèles")
    cliquer(app, "Passer")
    ecrire(app, "Je ne comprends pas le F1, ça veut dire quoi ?")
    resultats = app.session_state["ml_resultats"]
    meilleur = next(m for m in resultats["modeles"] if m["cle"] == resultats["meilleur"])
    assert f"F1 = {format_nombre(round(meilleur['metriques']['F1'], 2))}" in guide(app)["messages"][-1]["texte"]
    print(f"   ✔ « ça veut dire quoi le F1 ? » → F1 réel du modèle ({format_nombre(round(meilleur['metriques']['F1'], 2))})")

    # Dashboard en une phrase, sans IA
    ventes = preparer(RACINE / "data" / "ventes.csv")
    app = lancer(ventes, "ventes.csv")
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")
    ecrire(app, "Fais-moi un dashboard du chiffre d'affaires par région et son évolution par mois")
    elements = app.session_state["dashboard"]["elements"]
    resume = [(e["genre"], e["definition"].get("type"), e["definition"].get("x") or e["definition"].get("colonne"))
              for e in elements]
    assert ("graphique", "barres", "Région") in resume and ("graphique", "lignes", "Date") in resume
    assert ("kpi", None, "Chiffre d'affaires (€)") in resume
    assert app.session_state["page_ouverte"] == "dashboard" and not app.exception
    print(f"   ✔ « un dashboard du CA par région et son évolution par mois » (sans IA) → {resume}")

    # Avec la fausse IA : son action est validée ; l'élément invalide est écarté
    ia = FausseIA(dashboard={"nom": "construire_dashboard", "parametres": {
        "titre": "Ventes", "kpis": [{"colonne": "Quantité", "calcul": "somme"}],
        "graphiques": [{"type": "camembert", "x": "Canal"}, {"type": "barres", "x": "Colonne fantôme"}]}})
    app = lancer(ventes, "ventes.csv", ia)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 1")
    ecrire(app, "Un tableau de bord des ventes par canal")
    assert len(app.session_state["dashboard"]["elements"]) == 2 and "Graphique écarté" in textes(app)
    print("   ✔ dashboard demandé à l'IA : 2 éléments valides construits, l'élément inventé est écarté")


def textes_page(app) -> set[str]:
    """Libellés visibles d'une page (widgets, titres, onglets, textes)."""
    vus = set()
    for genre in ("button", "selectbox", "radio", "multiselect", "text_input", "toggle", "number_input", "slider",
                  "button_group"):
        vus |= {w.label for w in getattr(app, genre)}
    for genre in ("markdown", "subheader", "title", "header", "caption", "expander"):
        vus |= {str(getattr(e, "value", getattr(e, "label", ""))) for e in app.get(genre)}
    vus |= {t.label for t in app.tabs}
    return vus


def verifier_instructions():
    print("10) Instructions « Montre-moi » : les libellés cités existent vraiment")
    df = preparer(RACINE / "data" / "ventes.csv")
    app = lancer(df, "ventes.csv")
    for page, libelles in [
        ("preparation", ["Nouvelle action", "Opération", "Colonne", "Appliquer", "Que faire des cellules vides ?"]),
        ("visualisation", ["Axe X", "Axe Y (valeur)", "Type de graphique", "Calcul", "Ajouter au dashboard",
                           ":material/speed: Indicateur (KPI)"]),
        ("machine_learning", ["Colonne à prédire", "Colonnes explicatives", "Entraîner les modèles"]),
        ("donnees", ["Utiliser un exemple", "Dataset d'exemple", "Charger cet exemple"]),
        ("qualite", ["Problèmes détectés"]),
    ]:
        app.switch_page(plan.PAGES[page]["fichier"]).run()
        if page == "preparation":  # les options apparaissent une fois l'opération choisie
            widget(app.selectbox, "Opération").set_value("Valeurs manquantes").run()
        visibles = textes_page(app)
        manquants = [l for l in libelles if not any(l in v for v in visibles)]
        assert not manquants, (page, manquants)
    app.switch_page("vues/preparation.py").run()
    assert widget(app.selectbox, "Opération").options == list(plan.OPERATIONS_PREPARATION.values())
    print("   ✔ tous les libellés des instructions existent dans les pages ; menu « Opération » identique")

    # Montre-moi : ouvre la page de l'étape et lance le guidage par flèches (détaillé dans verifier_guidage.py)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, "Objectif 2")
    cliquer(app, "Montre-moi")
    assert app.session_state["page_ouverte"] == "qualite" and guide(app)["guidage"]["etape"] == "qualite"
    assert "Problèmes détectés" in textes(app)
    print("   ✔ « Montre-moi » : page Qualité ouverte, instructions données, guidage par flèches lancé")


def verifier_journal_pur():
    print("11) Journal et plan (sans interface)")
    journal = []
    for numero in range(1, 400):
        journal = evenements.ajouter(journal, "page_visitee", {"page_cle": "qualite", "titre": "Qualité"})
    assert len(journal) == evenements.TAILLE_MAX_JOURNAL and journal[-1]["numero"] == 399
    assert evenements.depuis(journal, 397) == journal[-2:]
    df = brut("ventes.csv")
    resume = plan.resumer_dataset(df)
    assert resume["nb_lignes"] == len(df) and {c["nom"] for c in resume["colonnes"]} == set(df.columns)
    assert all(len(json.dumps(c, ensure_ascii=False)) < 400 for c in resume["colonnes"])
    print(f"   ✔ journal limité à {evenements.TAILLE_MAX_JOURNAL} événements ; résumé du dataset : "
          f"{len(json.dumps(resume, ensure_ascii=False))} caractères pour {len(df)} lignes")


if __name__ == "__main__":
    verifier_journal_pur()
    verifier_liste_blanche()
    verifier_erreurs_groq()
    verifier_parcours_sans_ia()
    verifier_parcours_avec_ia()
    verifier_ia_en_panne()
    verifier_actions_ia_dans_l_interface()
    verifier_equivalence()
    verifier_detection()
    verifier_professeur_et_dashboard()
    verifier_instructions()
    print("\nToutes les vérifications du guide sont passées ✅")
