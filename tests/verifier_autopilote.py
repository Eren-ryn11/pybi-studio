"""
Vérification du Mode Autopilote.
Lancer : python tests/verifier_autopilote.py

1) Scénarios par règles : 3 fichiers, 3 buts différents ; chaque action passe la liste blanche
2) Buts vagues, fichier sans cible évidente
3) Scénario par IA simulée : actions refusées, chiffres retirés, IA en panne -> règles
4) Lecture complète dans l'application (sans IA et avec IA simulée) : vraies pages, vrais résultats,
   données originales intactes, état de chaque étape = rejeu de l'historique sur les originales
5) Lecteur : pause, vitesse, avance automatique geste par geste, retour à une étape (repère et barre) qui
   la REJOUE depuis l'état d'avant, « Rejouer cette étape », relance
6) Fin : « Reprendre la main », « Adopter ce résultat », « Annuler tout »
7) Gestes : format des micro-étapes, effet réel visible dans les listes, questions de compréhension,
   plan B (gestes impossibles à construire, élément absent), configuration envoyée à la flèche
La flèche elle-même (JavaScript) est vérifiée dans Chrome : tests/verifier_autopilote_navigateur.py
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules.guide import autopilote  # noqa: E402
from modules.guide.actions import valider_action  # noqa: E402
from modules.guide.llm_groq import ErreurLLM  # noqa: E402
from modules.guide.mode_scripte import TERMES  # noqa: E402
from modules.preparation import appliquer_etape, rejouer  # noqa: E402
from verifier_guide import brut  # noqa: E402

# Un but différent pour chaque fichier, et le type d'objectif attendu
BUTS = [("ingenierie.xlsx", "savoir quels facteurs influencent la panne", "prediction"),
        ("ventes.csv", "comparer le chiffre d'affaires selon la région", "comparaison"),
        ("etudiants.csv", "y a-t-il un lien entre les heures d'étude et la note de maths ?", "relation")]


class FausseIA:
    """Simule Groq pour la tâche « autopilote » : renvoie le scénario donné (ou lève une erreur)."""

    def __init__(self, reponse=None, erreur=None):
        self.reponse, self.erreur, self.appels = reponse, erreur, []

    def __call__(self, messages):
        self.appels.append(messages)
        if self.erreur:
            raise self.erreur
        return self.reponse


def reponse_ia(df: pd.DataFrame, cible: str) -> dict:
    """Un scénario « IA » plausible, avec des pièges : action interdite, colonne inventée, chiffres dans le texte."""
    quantite = next(c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != cible)
    return {"message": "Voici mon scénario.",
            "objectif": {"type": "prediction", "colonnes": [cible], "cible": cible, "texte": "Ce qui explique la cible"},
            "scenario": [
                {"titre": "Nettoyer", "action": {"nom": "appliquer_etape_preparation",
                                                 "parametres": {"etape": {"action": "supprimer_doublons"}}},
                 "pourquoi": "Les doublons faussent les calculs. Il y en a 42 dans le fichier.",
                 "lecture": "Regarde l'historique."},
                {"titre": "Tout effacer", "action": {"nom": "supprimer_fichier", "parametres": {}}},
                {"titre": "Graphique inventé", "action": {"nom": "definir_graphique", "parametres": {
                    "definition": {"type": "barres", "x": "Colonne qui n'existe pas", "y": None}}}},
                {"titre": "Histogramme", "action": {"nom": "definir_graphique", "parametres": {
                    "definition": {"type": "histogramme", "x": quantite, "y": None}}},
                 "pourquoi": "Voir la répartition.", "lecture": "Les barres hautes sont les valeurs fréquentes."},
                {"titre": "Modèle", "action": {"nom": "entrainer_modele", "parametres": {"cible": cible}},
                 "pourquoi": "Prédire la cible.", "lecture": "Lis le verdict."},
            ]}


# ---------------------------------------------------------------------------
# 1) et 2) Scénarios
# ---------------------------------------------------------------------------

def verifier_scenarios():
    print("1) Scénarios par règles : 3 fichiers, 3 buts")
    for fichier, but, type_attendu in BUTS:
        df = brut(fichier)
        scenario = autopilote.construire_scenario(but, df)
        assert scenario["objectif"]["type"] == type_attendu, (fichier, scenario["objectif"])
        simulees = df
        for etape in scenario["etapes"]:
            assert set(etape) == {"titre", "page", "action", "explication", "terme", "micro"}
            for m in etape["micro"]:
                assert m["type"] in ("regarder", "cliquer", "choisir", "saisir") and m["bulle"] and m["cible"]["libelle"]
            if etape["action"]:  # exactement un geste exécute l'action
                assert sum(m["action"] for m in etape["micro"]) == 1, etape["titre"]
            assert etape["explication"]["quoi"] and etape["page"] in autopilote.PAGES
            if etape["action"]:  # chaque action passe la liste blanche sur les données de ce moment-là
                assert valider_action(etape["action"], simulees, [], TERMES)["nom"] == etape["action"]["nom"]
                if etape["action"]["nom"] == "appliquer_etape_preparation":
                    simulees = appliquer_etape(simulees, etape["action"]["parametres"]["etape"])
        assert scenario["etapes"][-1]["titre"] == "Bilan"
        print(f"   ✔ {fichier} « {but} » → {type_attendu} {scenario['objectif']['colonnes']} : "
              f"{len(scenario['etapes'])} étapes ({', '.join(e['titre'][:25] for e in scenario['etapes'])})")

    print("2) Buts vagues, fichier sans cible évidente")
    ventes = brut("ventes.csv")
    for but in ["analyse mes données", "fais quelque chose", "quelle tendance ?"]:
        assert autopilote.construire_scenario(but, ventes)["objectif"] is None
    assert len(autopilote.buts_proposes(ventes)) == 3
    print("   ✔ « analyse mes données », « fais quelque chose », « quelle tendance ? » : but trop vague, "
          "3 buts proposés")
    hasard = np.random.default_rng(0)
    sans_cible = pd.DataFrame({"Identifiant": [f"ID{i}" for i in range(80)],
                               "Commentaire": [f"texte libre numéro {i}" for i in range(80)],
                               "Mesure": hasard.normal(size=80)})
    scenario = autopilote.construire_scenario("prédire ce qui influence le commentaire", sans_cible)
    assert scenario["objectif"] is None or scenario["objectif"]["type"] != "prediction"
    if scenario["objectif"]:
        assert any("descriptive" in m for m in scenario["messages"])
    print(f"   ✔ fichier sans cible prédictible : {'analyse descriptive annoncée' if scenario['objectif'] else 'buts proposés'}"
          ", pas d'erreur")


def verifier_ia():
    print("3) Scénario par IA simulée")
    df = brut("ingenierie.xlsx")
    ia = FausseIA(reponse_ia(df, "Panne"))
    scenario = autopilote.construire_scenario("quels facteurs influencent la panne", df, ia)
    assert scenario["source"] == "ia" and len(ia.appels) == 1
    envoye = ia.appels[0][-1]["content"]
    assert "Panne" in envoye and str(df.iloc[0, 0]) not in envoye  # des statistiques, jamais les lignes
    noms = [e["action"]["nom"] if e["action"] else None for e in scenario["etapes"]]
    assert noms == [None, None, "appliquer_etape_preparation", "definir_graphique", "entrainer_modele", None], noms
    refus = scenario["messages"]
    assert len(refus) == 2 and any("supprimer_fichier" in r for r in refus) and any("n'existe pas" in r or "introuvable" in r
                                                                                     for r in refus), refus
    textes = " ".join(" ".join(e["explication"].values()) for e in scenario["etapes"][2:-1])
    assert "42" not in textes and "Les doublons faussent les calculs." in textes
    print(f"   ✔ IA : {len(scenario['etapes'])} étapes gardées, 2 refusées ({refus[0][:60]}… ; {refus[1][:50]}…), "
          "phrase avec un chiffre inventé retirée, aucune ligne du fichier envoyée")

    for erreur, description in [(ErreurLLM("Limite atteinte", "limite"), "IA en panne (limite Groq)"),
                                (None, "réponse sans scénario utilisable")]:
        ia = FausseIA({"message": "?", "scenario": "pas une liste"} if erreur is None else None, erreur)
        scenario = autopilote.construire_scenario("quels facteurs influencent la panne", df, ia)
        assert scenario["source"] == "regles" and scenario["etapes"] and scenario["messages"], scenario["messages"]
        print(f"   ✔ {description} : scénario par règles, avec le message « {scenario['messages'][-1][:70]} »")


# ---------------------------------------------------------------------------
# Outils pour piloter l'application
# ---------------------------------------------------------------------------

def lancer(fichier: str, ia=None) -> tuple[AppTest, pd.DataFrame]:
    df = brut(fichier)
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=240)
    app.session_state["donnees"] = df
    app.session_state["donnees_originales"] = df.copy()
    app.session_state["nom_fichier"] = fichier
    app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
    app.session_state["historique"] = []
    if ia is not None:
        app.session_state["llm_de_test"] = ia
    app.run()
    return app, df


def bouton(app, libelle):
    return next(b for b in app.button if b.label == libelle)


def cliquer(app, libelle):
    bouton(app, libelle).click().run()
    assert not app.exception, (libelle, app.exception)


def demarrer(app, but):
    next(t for t in app.toggle if t.label == "Mode Autopilote").set_value(True).run()
    app.text_area[0].set_value(but).run()
    cliquer(app, "Lancer l'autopilote")


def auto(app) -> dict:
    return app.session_state["autopilote"]


def page_affichee(app) -> str:
    return app.session_state["page_ouverte"]


def questions(app, actives: bool):
    next(t for t in app.toggle if t.label == "Questions de compréhension").set_value(actives).run()


def geste_suivant(app):
    """Comme si le temps du geste en cours était écoulé : le minuteur passe au geste suivant."""
    auto(app)["debut"] = time.time() - 100
    app.run()
    assert not app.exception, app.exception


def finir_etape(app):
    """Joue tous les gestes de l'étape affichée, puis sa fin, jusqu'à l'étape suivante (sans questions)."""
    depart = (auto(app)["position"], auto(app)["rejeu"])
    for _ in range(40):
        if (auto(app)["position"], auto(app)["rejeu"]) != depart or not auto(app)["lecture"]:
            return
        geste_suivant(app)
    raise AssertionError("l'étape ne se termine pas")


def valeur_widget(app, libelle):
    valeurs = [w.value for w in list(app.selectbox) + list(app.radio) + list(app.multiselect) if w.label == libelle]
    return valeurs[0] if valeurs else "(absent)"


def verifier_etat(app, originales_avant: pd.DataFrame):
    """Les originales n'ont pas bougé ; les données affichées = rejeu de l'historique sur les originales."""
    originales = app.session_state["donnees_originales"]
    pd.testing.assert_frame_equal(originales, originales_avant)
    pd.testing.assert_frame_equal(app.session_state["donnees"], rejouer(originales, app.session_state["historique"]))


# ---------------------------------------------------------------------------
# 4) Lecture complète
# ---------------------------------------------------------------------------

def verifier_lecture_complete():
    print("4) Lecture complète dans l'application, geste par geste")
    cas = [(fichier, but, None) for fichier, but, _ in BUTS]
    cas.append(("ingenierie.xlsx", "quels facteurs influencent la panne", "ia"))
    for fichier, but, mode in cas:
        ia = FausseIA(reponse_ia(brut(fichier), "Panne")) if mode == "ia" else None
        app, df = lancer(fichier, ia)
        originales_avant = df.copy()
        demarrer(app, but)
        questions(app, False)
        a = auto(app)
        assert a["source"] == ("ia" if mode else "regles")
        pages, nb_gestes = [], 0
        for position, etape in enumerate(a["etapes"]):
            assert auto(app)["position"] == position and auto(app)["micro"] == 0
            # Chaque geste est montré sur sa page ; l'action n'est faite qu'au geste qui la porte
            for numero, g in enumerate(etape["micro"]):
                assert page_affichee(app) == (g["page"] or page_affichee(app)), (position, numero, page_affichee(app))
                if g["action"]:
                    assert position not in auto(app)["etats"] or not auto(app)["action_faite"]
                geste_suivant(app)
                nb_gestes += 1
                verifier_etat(app, originales_avant)
            # Fin d'étape : la page du résultat, l'état final enregistré
            assert auto(app)["micro"] == len(etape["micro"]) and auto(app)["action_faite"]
            assert page_affichee(app) == etape["page"], (position, page_affichee(app), etape["page"])
            pages.append(etape["page"])
            if etape["action"] and etape["action"]["nom"] == "entrainer_modele":
                assert app.session_state["ml_resultats"]["cible"] == "Panne"
                assert any(s.value.startswith("**Verdict") for s in list(app.success) + list(app.warning) + list(app.error))
            geste_suivant(app)  # fin de l'étape écoulée : l'étape suivante commence (à la dernière : pause)
        assert not auto(app)["lecture"] and any("Adopter ce résultat" == b.label for b in app.button)
        resultats = [auto(app)["etats"][i]["resultat"] for i in range(len(a["etapes"]))]
        nb_dashboard = len(app.session_state["dashboard"]["elements"])
        print(f"   ✔ {fichier} ({'IA simulée' if mode else 'sans IA'}) : {len(pages)} étapes, {nb_gestes} gestes, pages "
              f"{' → '.join(dict.fromkeys(pages))} ; {len(app.session_state['historique'])} corrections, "
              f"{nb_dashboard} élément(s) au dashboard ; originales intactes après chaque geste")
        print(f"     ex. résultat : « {next(r for r in resultats if r.startswith(('Verdict', 'Résultat')))[:110]}… »")


# ---------------------------------------------------------------------------
# 5) et 6) Lecteur et fin
# ---------------------------------------------------------------------------

def verifier_lecteur():
    print("5) Lecteur : avance automatique, vitesse, pause, retour qui rejoue l'étape, Rejouer, relance")
    app, df = lancer("ventes.csv")
    originales_avant = df.copy()
    demarrer(app, "comparer le chiffre d'affaires selon la région")
    questions(app, False)
    assert auto(app)["lecture"] and (auto(app)["position"], auto(app)["micro"]) == (0, 0)

    # Avance automatique : temps du geste écoulé -> geste suivant
    geste_suivant(app)
    assert (auto(app)["position"], auto(app)["micro"]) == (0, 1)
    # Vitesse : la durée du geste change
    app.segmented_control[0].set_value("rapide").run()
    assert auto(app)["vitesse"] == "rapide" and autopilote.duree_actuelle(auto(app)) == autopilote.DUREES_MICRO["rapide"]
    app.segmented_control[0].set_value("lent").run()
    assert autopilote.duree_actuelle(auto(app)) == autopilote.DUREES_MICRO["lent"]
    # Pause : figée au geste en cours, même après plusieurs relances ; la reprise continue au même geste
    auto(app)["debut"] = time.time() - 2
    cliquer(app, "Pause")
    fige = (auto(app)["position"], auto(app)["micro"], round(auto(app)["ecoule"]))
    app.run()
    app.run()
    assert (auto(app)["position"], auto(app)["micro"], round(auto(app)["ecoule"])) == fige and fige[2] == 2
    config = autopilote.config_fleche(auto(app), time.time() + 30, "")
    assert config["pause"] and config["ecoule"] == round(auto(app)["ecoule"], 2)  # le temps envoyé à la flèche ne bouge plus
    cliquer(app, "Lecture")
    assert auto(app)["lecture"] and (auto(app)["position"], auto(app)["micro"]) == fige[:2]
    print(f"   ✔ geste suivant quand le temps est écoulé ; vitesses (rapide {autopilote.DUREES_MICRO['rapide']} s, lent "
          f"{autopilote.DUREES_MICRO['lent']} s par geste) ; pause figée au geste {fige[1] + 1} ({fige[2]} s écoulées), "
          "reprise au même geste")

    # Jouer jusqu'à l'étape « Visualiser », puis la terminer
    position_graphique = next(i for i, e in enumerate(auto(app)["etapes"])
                              if e["action"] and e["action"]["nom"] == "definir_graphique")
    while auto(app)["position"] < position_graphique:
        finir_etape(app)
    finir_etape(app)
    assert len(app.session_state["dashboard"]["elements"]) == 1
    calculs = len(auto(app)["etats"])

    # Retour par le repère : l'étape REPART de l'état d'avant elle (dashboard vide) et rejoue ses gestes
    repere = next(b for b in app.button if b.label.startswith(f"{position_graphique + 1}. "))
    repere.click().run()
    a = auto(app)
    assert (a["position"], a["micro"]) == (position_graphique, 0) and not a["action_faite"]
    assert app.session_state["dashboard"]["elements"] == [] and page_affichee(app) == "visualisation"
    assert app.session_state["historique"] == auto(app)["etats"][position_graphique - 1]["historique"]
    verifier_etat(app, originales_avant)
    geste_suivant(app)
    geste_suivant(app)  # onglet, puis Axe X : la liste affiche le choix de l'autopilote
    x_attendu = auto(app)["etapes"][position_graphique]["action"]["parametres"]["definition"]["x"]
    assert valeur_widget(app, "Axe X") == x_attendu, valeur_widget(app, "Axe X")
    finir_etape(app)
    assert len(app.session_state["dashboard"]["elements"]) == 1 and len(auto(app)["etats"]) == calculs
    print(f"   ✔ retour à l'étape {position_graphique + 1} par son repère : dashboard VIDE (état d'avant), gestes rejoués "
          f"(« Axe X » = {x_attendu} dans la liste), puis le graphique est rajouté ; aucun recalcul")

    # Barre : même chose ; « Rejouer cette étape » aussi
    app.select_slider[0].set_value(1).run()
    assert (auto(app)["position"], auto(app)["micro"]) == (1, 0) and page_affichee(app) == "qualite"
    geste_suivant(app)
    rejeu = auto(app)["rejeu"]
    cliquer(app, "Rejouer cette étape")
    assert (auto(app)["position"], auto(app)["micro"]) == (1, 0) and auto(app)["rejeu"] == rejeu + 1
    for _ in range(3):  # relances de Streamlit : on reste au même geste
        app.run()
    assert (auto(app)["position"], auto(app)["micro"]) == (1, 0) and not app.exception
    print("   ✔ barre → étape 2 rejouée depuis le début ; « Rejouer cette étape » repart au geste 1 (nouvelle clé "
          "pour la flèche) ; 3 relances : même geste")

    print("6) Reprendre la main, Adopter, Annuler")
    # Reprendre la main au milieu de l'étape 3 : l'application garde l'état affiché, le guide revient
    next(b for b in app.button if b.label.startswith("3. ")).click().run()
    attendu = auto(app)["etats"][1]["historique"]  # état d'avant l'étape 3
    geste_suivant(app)
    cliquer(app, "Reprendre la main")
    assert app.session_state.get("autopilote") is None and "valeurs_autopilote" not in app.session_state
    assert app.session_state["historique"] == attendu and not app.session_state["autopilote_mode"]
    assert any(b.label == "Démarrer une analyse" for b in app.button)  # le panneau du guide est revenu
    verifier_etat(app, originales_avant)
    print(f"   ✔ « Reprendre la main » pendant l'étape 3 : {len(attendu)} correction(s) gardée(s), listes libérées, "
          "mode Autopilote éteint, le guide revient")

    # Adopter : tout l'état final est gardé
    app, df = lancer("etudiants.csv")
    originales_avant = df.copy()
    demarrer(app, BUTS[2][1])
    questions(app, False)
    while not autopilote.derniere(auto(app)) or auto(app)["lecture"]:
        finir_etape(app)
    final = copy.deepcopy(auto(app)["etats"][auto(app)["position"]])
    cliquer(app, "Adopter ce résultat")
    assert app.session_state["historique"] == final["historique"] and len(final["historique"]) > 0
    assert app.session_state["dashboard"]["elements"] == final["dashboard"]["elements"]
    verifier_etat(app, originales_avant)
    print(f"   ✔ « Adopter » : {len(final['historique'])} corrections et {len(final['dashboard']['elements'])} "
          "éléments de dashboard gardés, originales intactes")

    # Annuler tout : l'application revient EXACTEMENT comme avant (même objet DataFrame, même page)
    app, df = lancer("ingenierie.xlsx")
    avant_donnees = app.session_state["donnees"]
    avant_dashboard = copy.deepcopy(app.session_state["dashboard"])
    demarrer(app, BUTS[0][1])
    questions(app, False)
    while app.session_state.get("ml_resultats") is None:
        finir_etape(app)
    cliquer(app, "Annuler tout")
    assert app.session_state["donnees"] is avant_donnees and app.session_state["historique"] == []
    assert app.session_state["dashboard"] == avant_dashboard and "ml_resultats" not in app.session_state
    assert page_affichee(app) == "donnees" and not app.exception and "valeurs_autopilote" not in app.session_state
    pd.testing.assert_frame_equal(app.session_state["donnees_originales"], df)
    print("   ✔ « Annuler tout » après l'entraînement : mêmes données (même objet), historique vide, dashboard "
          "et modèle d'avant, retour à la page Données")


# ---------------------------------------------------------------------------
# 7) Gestes, questions, plan B
# ---------------------------------------------------------------------------

def verifier_gestes():
    print("7) Gestes : effet réel, questions de compréhension, plan B")
    # a) Une correction de préparation : chaque liste affiche la valeur choisie, puis « Appliquer » agit
    app, df = lancer("ventes.csv")
    originales_avant = df.copy()
    demarrer(app, BUTS[1][1])
    questions(app, False)
    position = next(i for i, e in enumerate(auto(app)["etapes"])
                    if e["action"] and e["action"]["parametres"].get("etape", {}).get("action") == "valeurs_manquantes")
    next(b for b in app.button if b.label.startswith(f"{position + 1}. ")).click().run()
    etape = auto(app)["etapes"][position]
    correction = etape["action"]["parametres"]["etape"]
    historique_avant = list(app.session_state["historique"])
    vus = []
    for g in etape["micro"]:
        geste_suivant(app)
        if g["type"] == "choisir":
            libelle = g["cible"]["libelle"]
            attendu = next(iter(v for k, v in g["imposer"].items()))
            vus.append(f"{libelle} = {valeur_widget(app, libelle)}")
            assert valeur_widget(app, libelle) == attendu, (libelle, valeur_widget(app, libelle), attendu)
            assert app.session_state["historique"] == historique_avant  # choisir ne modifie pas les données
    assert app.session_state["historique"] == historique_avant + [correction]
    verifier_etat(app, originales_avant)
    print(f"   ✔ « {etape['titre'][:45]}… » : {' ; '.join(vus)} visibles dans les listes, données inchangées "
          "jusqu'au clic sur « Appliquer », puis correction ajoutée à l'historique")

    # b) Questions de compréhension : QCM sans IA (bonne et mauvaise réponse), réponse libre avec IA
    questions(app, True)
    cliquer(app, "Rejouer cette étape")
    for _ in etape["micro"]:
        geste_suivant(app)
    q = auto(app)["question"]
    assert q and not q["libre"] and not auto(app)["lecture"] and q["question"] == "Qu'as-tu compris du but de cette action ?"
    assert any(r.label == "Ta réponse" for r in app.radio)
    assert autopilote.config_fleche(auto(app), time.time(), "") is None  # pas de flèche pendant la question
    mauvaise = next(i for i in range(len(q["choix"])) if i != q["bonne"])
    app.radio(key=f"auto_qcm_{auto(app)['rejeu']}").set_value(mauvaise).run()
    cliquer(app, "Valider ma réponse")
    assert auto(app)["avis"]["juste"] is False and "Pas tout à fait" in auto(app)["avis"]["texte"]
    assert auto(app)["lecture"] and auto(app)["question"] is None
    geste_suivant(app)  # la fin d'étape écoulée : étape suivante
    assert auto(app)["position"] == position + 1
    print(f"   ✔ fin d'étape : pause + « {q['question']} » (QCM, pas de flèche) ; mauvaise réponse corrigée "
          "(« Pas tout à fait… » + la bonne réponse), puis la lecture reprend")

    ia = FausseIA({"message": "Bravo, c'est bien l'idée : on évite de fausser les calculs.", "evaluation": "juste"})
    app, _ = lancer("ventes.csv", ia)
    demarrer(app, BUTS[1][1])  # le scénario de la fausse IA n'est pas valide : règles, mais l'IA évalue les réponses
    next(b for b in app.button if b.label.startswith("3. ")).click().run()
    for _ in auto(app)["etapes"][2]["micro"]:
        geste_suivant(app)
    assert auto(app)["question"]["libre"] and any(t.label == "Ta réponse" for t in app.text_input)
    app.text_input(key=f"auto_reponse_{auto(app)['rejeu']}").set_value("Pour ne pas compter deux fois une vente").run()
    cliquer(app, "Valider ma réponse")
    assert auto(app)["avis"]["texte"].startswith("Bravo") and "evaluer" in ia.appels[-1][0]["content"] + ia.appels[-1][-1]["content"]
    print("   ✔ avec IA : réponse libre envoyée à l'IA (tâche « evaluer » du guide), avis affiché, lecture reprise")

    # c) Questions désactivées : l'étape suivante arrive sans pause
    app, _ = lancer("ventes.csv")
    demarrer(app, BUTS[1][1])
    questions(app, False)
    next(b for b in app.button if b.label.startswith("3. ")).click().run()
    finir_etape(app)
    assert auto(app)["position"] == 3 and auto(app)["lecture"] and auto(app)["question"] is None
    print("   ✔ « Questions de compréhension » désactivé : lecture continue")

    # d) Plan B côté Python : gestes impossibles à construire -> l'étape se joue sans flèche
    scenario = autopilote.construire_scenario(BUTS[1][1], brut("ventes.csv"))
    etape = dict(scenario["etapes"][2], micro=None, action={"nom": "appliquer_etape_preparation", "parametres": {}})
    assert autopilote.avec_micro_etapes([etape])[0]["micro"] == []
    app, df = lancer("ventes.csv")
    demarrer(app, BUTS[1][1])
    questions(app, False)
    auto(app)["etapes"][2]["micro"] = []  # comme si aucun geste n'avait pu être construit
    next(b for b in app.button if b.label.startswith("3. ")).click().run()
    assert autopilote.en_fin_d_etape(auto(app)) and auto(app)["action_faite"]
    assert len(app.session_state["historique"]) == 1 and not app.exception
    print("   ✔ plan B (Python) : sans gestes, l'étape est faite directement, comme avant ; la lecture continue")

    # e) Ce qui est envoyé à la flèche : rien de plus que le geste (pas de données)
    app, _ = lancer("etudiants.csv")
    demarrer(app, BUTS[2][1])
    config = autopilote.config_fleche(auto(app), time.time(), ".x")
    assert set(config) == {"cle", "cible", "type", "bulle", "geste", "duree", "ecoule", "pause", "exclure"}
    html = [e for e in app.get("html") if "pybi-auto-ancre" in str(e.proto)]
    assert html and "window.pybiFleches" in str(html[0].proto) and "__CONFIG__" not in str(html[0].proto)
    print("   ✔ chorégraphie injectée (outils communs + autopilote.js) avec la configuration du geste en cours")


if __name__ == "__main__":
    verifier_scenarios()
    verifier_ia()
    verifier_lecture_complete()
    verifier_lecteur()
    verifier_gestes()
    print("\nToutes les vérifications de l'autopilote sont passées ✅")
