"""
Vérification des nouveaux modèles (KNN, Gradient Boosting, SVM) de la page Machine Learning.
Lancer : python tests/verifier_modeles.py

1) Tous les modèles sur chaque fichier : aucun plantage, mêmes données de test, temps mesuré,
   validation croisée recalculée indépendamment, verdict / importance / prédictions pour chacun
2) Réglages avancés : bien transmis aux algorithmes, K trop grand corrigé
3) Cas limites : peu de lignes, une seule classe, catégorie très rare, modèle qui échoue, garde-fou de durée
4) Gros fichier : version allégée par défaut, SVM sur un échantillon
5) Interface : cases à cocher, réglages, colonne « Temps », chaque modèle examiné sans erreur
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules import ml, simulation  # noqa: E402
from modules.ml import (  # noqa: E402
    MODELES, MODELES_LEGERS, NOM_SCORE, champs_formulaire, detecter_fuites, entrainer_et_comparer,
    importances_du_modele, modele_par_cle, predire, predire_un_cas,
)
from verifier_etape3_4 import choisir, lancer_app, preparer, widget  # noqa: E402
from verifier_etape5 import CAS, attendre_erreur, colonnes_par_defaut  # noqa: E402

TOUS = list(MODELES)
NOUVEAUX = ["knn", "boosting", "svm"]


def colonnes_sans_fuite(df, cible, tache):
    colonnes = colonnes_par_defaut(df, cible)
    fuites = {f["colonne"] for f in detecter_fuites(df, cible, colonnes, tache)}
    return [c for c in colonnes if c not in fuites]


def cas_typique(df, resultats):
    """Un cas saisi dans « Prédire un cas » : les valeurs par défaut du formulaire."""
    return {champ["colonne"]: champ["defaut"] for champ in champs_formulaire(df, resultats["roles"])}


# ---------------------------------------------------------------------------
# 1) Tous les modèles sur chaque fichier
# ---------------------------------------------------------------------------

def verifier_tous_les_modeles():
    print(f"1) Les {len(TOUS)} modèles sur chaque fichier (classification et régression)")
    for fichier, cible, tache in CAS:
        df = preparer(RACINE / "data" / fichier)
        colonnes = colonnes_sans_fuite(df, cible, tache)
        r = entrainer_et_comparer(df, cible, colonnes, tache, choix_modeles=TOUS)
        assert [m["cle"] for m in r["modeles"]] == TOUS, [m["cle"] for m in r["modeles"]]
        nom_score = NOM_SCORE[tache]

        for m in r["modeles"]:
            # même pipeline : préparation (imputation, encodage, échelle) puis l'algorithme
            assert [nom for nom, _ in m["pipeline"].steps] == ["preparation", "modele"]
            # même découpage 80/20 : une prédiction par ligne de test, pour chaque modèle
            assert len(m["predictions_test"]) == r["nb_test"] == len(r["y_test"])
            assert m["duree"] > 0 and all(np.isfinite(v) for v in m["metriques"].values()), m
            # verdict et surapprentissage pour chaque modèle
            assert simulation.fiabilite(r, m["cle"])["niveau"] in ("fiable", "moyen", "peu fiable")
            ml.alerte_surapprentissage(m)
            # importance par permutation, prédiction d'un cas et d'un fichier
            importances = importances_du_modele(r, m["cle"])
            assert sorted(importances["Colonne"]) == sorted(colonnes)
            un_cas = predire_un_cas(r, m["cle"], cas_typique(df, r))
            if tache == "classification":
                assert abs(sum(un_cas["probabilites"].values()) - 100) < 0.5, un_cas
                assert str(un_cas["prediction"]) in r["classes"]
            else:
                assert np.isfinite(float(un_cas["prediction"]))
            sortie = predire(r, m["cle"], df.head(25))
            assert len(sortie) == 25 and sortie[f"Prédiction ({cible})"].notna().all()

        # Validation croisée recalculée sans passer par le module, pour un nouveau modèle :
        # même découpage (5 parties mélangées avec la même graine) => même score
        knn = modele_par_cle(r, "knn")
        X = ml.preparer_x(df.dropna(subset=[cible]), r["roles"])
        y = ml.preparer_cible(df.dropna(subset=[cible])[cible], tache)
        stratifier = y if tache == "classification" and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=ml.PART_TEST, random_state=ml.GRAINE,
                                                       stratify=stratifier)
        assert X_test.index.equals(r["X_test"].index)  # même découpage 80/20 que le module
        if tache == "classification":
            plis = StratifiedKFold(int(min(5, y_train.value_counts().min())), shuffle=True, random_state=ml.GRAINE)
        else:
            plis = KFold(5, shuffle=True, random_state=ml.GRAINE)
        attendu = cross_val_score(clone(knn["pipeline"]), X_train, y_train, cv=plis,
                                  scoring=ml.SCORE_PRINCIPAL[tache]).mean()
        assert np.isclose(attendu, knn["cv_moyenne"]), (attendu, knn["cv_moyenne"])

        resume = " | ".join(f"{m['cle']} {m['metriques'][nom_score]:.2f} ({m['duree']:.2f} s)" for m in r["modeles"][1:])
        print(f"   ✔ {fichier} / {cible} : {resume} → meilleur « {r['meilleur']} », verdict {r['verdict']['niveau']}")
    print("   ✔ pour chaque modèle : même pipeline, même test, validation croisée identique à un recalcul "
          "indépendant (KNN), verdict, importance, prédiction d'un cas (probabilités = 100 %) et d'un fichier")


# ---------------------------------------------------------------------------
# 2) Réglages avancés
# ---------------------------------------------------------------------------

def verifier_reglages():
    print("2) Réglages avancés")
    df = preparer(RACINE / "data" / "ingenierie.xlsx")
    colonnes = colonnes_sans_fuite(df, "Panne", "classification")
    reglages = {"knn": {"voisins": 3, "poids": "distance"}, "boosting": {"arbres": 30, "taux": 0.3, "profondeur": 2},
                "svm": {"C": 10.0, "noyau": "linear"}}
    r = entrainer_et_comparer(df, "Panne", colonnes, "classification", choix_modeles=NOUVEAUX, reglages=reglages)
    knn = modele_par_cle(r, "knn")["pipeline"].named_steps["modele"]
    boosting = modele_par_cle(r, "boosting")["pipeline"].named_steps["modele"]
    svm = modele_par_cle(r, "svm")["pipeline"].named_steps["modele"].estimator
    assert (knn.n_neighbors, knn.weights) == (3, "distance")
    assert (boosting.n_estimators, boosting.learning_rate, boosting.max_depth) == (30, 0.3, 2)
    assert (svm.C, svm.kernel) == (10.0, "linear")
    assert [m["cle"] for m in r["modeles"]] == ["reference"] + NOUVEAUX
    print("   ✔ réglages transmis (K=3 pondéré, 30 arbres taux 0,3 profondeur 2, SVM linéaire C=10) ; "
          "seuls les modèles cochés (+ la référence) sont entraînés")

    # Réglage partiel : le reste garde sa valeur par défaut
    r = entrainer_et_comparer(df, "Panne", colonnes, "classification", choix_modeles=["knn"],
                              reglages={"knn": {"voisins": 15}})
    assert modele_par_cle(r, "knn")["pipeline"].named_steps["modele"].weights == "uniform"
    assert r["reglages"]["svm"] == ml.REGLAGES_DEFAUT["svm"]

    # K plus grand que le nombre de lignes d'un essai : ramené, avec une alerte
    petit = df.sample(40, random_state=1)
    r = entrainer_et_comparer(petit, "Panne", colonnes, "classification", choix_modeles=["knn"],
                              reglages={"knn": {"voisins": 50}})
    alerte = next(a for a in r["alertes"] if a.startswith("KNN"))
    assert r["reglages"]["knn"]["voisins"] < 50
    print(f"   ✔ réglage partiel complété par les défauts ; K = 50 sur 40 lignes : « {alerte} »")


# ---------------------------------------------------------------------------
# 3) Cas limites
# ---------------------------------------------------------------------------

def verifier_cas_limites():
    print("3) Cas limites : aucun plantage")
    hasard = np.random.default_rng(0)
    n = 300
    base = pd.DataFrame({"a": hasard.normal(size=n), "b": hasard.normal(size=n),
                         "texte": hasard.choice(["x", "y", "z"], size=n)})
    base["classe"] = np.where(base["a"] + base["b"] > 0, "Haut", "Bas")
    base["valeur"] = 3 * base["a"] - base["b"] + hasard.normal(scale=0.3, size=n)

    # Le minimum de lignes (30), en classification et en régression
    for cible, tache in [("classe", "classification"), ("valeur", "regression")]:
        r = entrainer_et_comparer(base.head(30), cible, ["a", "b", "texte"], tache, choix_modeles=TOUS)
        assert len(r["modeles"]) >= 5 and any("Peu de données" in a for a in r["alertes"])
        print(f"   ✔ 30 lignes ({tache}) : {len(r['modeles']) - 1} modèles entraînés, alerte « peu de données »"
              + ("" if len(r["modeles"]) == len(TOUS) else f", retiré(s) : {[a[:40] for a in r['alertes'] if 'retiré' in a]}"))

    attendre_erreur(lambda: entrainer_et_comparer(base.assign(classe="Haut"), "classe", ["a", "b"],
                                                  "classification", choix_modeles=TOUS),
                    "une seule catégorie", "une seule classe")
    attendre_erreur(lambda: entrainer_et_comparer(base, "classe", ["a", "b"], "classification", choix_modeles=[]),
                    "au moins un modèle", "aucun modèle coché")

    # Une catégorie présente 2 fois seulement : certains modèles peuvent échouer, ils sont retirés proprement
    rare = base.copy()
    rare.loc[:1, "classe"] = "Rare"
    r = entrainer_et_comparer(rare, "classe", ["a", "b", "texte"], "classification", choix_modeles=TOUS)
    retires = [a for a in r["alertes"] if "retiré de la comparaison" in a]
    print(f"   ✔ catégorie présente 2 fois : {len(r['modeles']) - 1} modèle(s) entraîné(s), "
          f"{len(retires)} retiré(s) avec un message, aucune exception")

    # Un modèle qui plante (simulé) : retiré avec un message, les autres continuent
    vrai_creer = ml.creer_modele

    def creer_en_panne(cle, tache, reglages=None):
        if cle == "boosting":
            raise MemoryError("mémoire insuffisante (simulée)")
        return vrai_creer(cle, tache, reglages)

    ml.creer_modele = creer_en_panne
    try:
        r = entrainer_et_comparer(base, "classe", ["a", "b"], "classification", choix_modeles=TOUS)
        assert "boosting" not in [m["cle"] for m in r["modeles"]] and len(r["modeles"]) == len(TOUS) - 1
        assert any("Gradient Boosting" in a and "retiré" in a for a in r["alertes"])
        attendre_erreur(lambda: entrainer_et_comparer(base, "classe", ["a"], "classification",
                                                      choix_modeles=["boosting"]),
                        "Aucun des modèles", "seul modèle coché qui plante")
    finally:
        ml.creer_modele = vrai_creer
    print(f"   ✔ modèle qui plante (simulé) : retiré avec un message, les {len(TOUS) - 2} autres sont comparés")

    # Garde-fou de durée (budget ramené à 0 s) : référence + un modèle, puis arrêt avec un message
    budget = ml.BUDGET_SECONDES
    ml.BUDGET_SECONDES = 0
    try:
        r = entrainer_et_comparer(base, "classe", ["a", "b"], "classification", choix_modeles=TOUS)
    finally:
        ml.BUDGET_SECONDES = budget
    arret = next(a for a in r["alertes"] if a.startswith("Entraînement arrêté"))
    assert len(r["modeles"]) == 2 and "SVM" in arret
    print(f"   ✔ garde-fou de durée : « {arret[:110]}… »")


# ---------------------------------------------------------------------------
# 4) Gros fichier
# ---------------------------------------------------------------------------

def verifier_gros_fichier():
    print("4) Gros fichier (50 000 lignes)")
    df = preparer(RACINE / "data" / "ventes.csv")
    gros = pd.concat([df] * (50_000 // len(df) + 1)).head(50_000).reset_index(drop=True)
    assert ml.modeles_par_defaut(len(gros)) == MODELES_LEGERS and ml.alerte_gros_dataset(len(gros))
    assert ml.alerte_gros_dataset(len(df)) is None and len(ml.modeles_par_defaut(len(df))) == len(TOUS) - 1
    cible = "Chiffre d'affaires (€)"
    colonnes = colonnes_par_defaut(gros, cible)

    debut = time.perf_counter()
    r = entrainer_et_comparer(gros, cible, colonnes, "regression")  # version allégée par défaut
    allegee = time.perf_counter() - debut
    assert [m["cle"] for m in r["modeles"]] == ["reference"] + MODELES_LEGERS

    debut = time.perf_counter()
    r = entrainer_et_comparer(gros, cible, colonnes, "regression", choix_modeles=["svm", "knn"])
    lents = time.perf_counter() - debut
    assert any("échantillon de 5 000 lignes" in a for a in r["alertes"])
    print(f"   ✔ version allégée par défaut ({', '.join(MODELES_LEGERS)}) : {allegee:.1f} s ; "
          f"KNN + SVM cochés quand même : {lents:.1f} s (SVM sur un échantillon de 5 000 lignes)")


# ---------------------------------------------------------------------------
# 5) Interface
# ---------------------------------------------------------------------------

def verifier_interface():
    print("5) Interface Streamlit")
    for fichier, cible in [("etudiants.csv", "Admis"), ("ingenierie.xlsx", "Panne"),
                           ("ventes.csv", "Chiffre d'affaires (€)")]:
        df = preparer(RACINE / "data" / fichier)
        app = lancer_app(df, fichier)
        app.switch_page("vues/machine_learning.py").run()
        choisir(app, "Colonne à prédire", cible)
        cases = {c.label: c for c in app.checkbox}
        noms = [MODELES[c]["nom"] for c in TOUS if c != "reference"]
        assert all(cases[n].value for n in noms), "tous les modèles doivent être cochés par défaut"
        assert {"Nombre de voisins (K)", "Nombre d'arbres", "Profondeur des arbres"} <= {w.label for w in app.number_input}
        widget(app.button, "Entraîner les modèles").click().run()
        assert not app.exception, app.exception
        tableau = app.dataframe[0].value
        assert len(tableau) == len(TOUS) and "Temps (s)" in tableau.columns and (tableau["Temps (s)"] > 0).all()

        # Chaque modèle examiné : détails, importance, « Et si ? », prédiction d'un cas
        examen = widget(app.selectbox, "Modèle à examiner et à utiliser pour prédire")
        for cle in TOUS:
            examen.set_value(cle).run()
            assert not app.exception, (cle, app.exception)
            widget(app.button, "Prédire").click().run()
            assert not app.exception, (cle, app.exception)
            examen = widget(app.selectbox, "Modèle à examiner et à utiliser pour prédire")
        print(f"   ✔ {fichier} / {cible} : {len(TOUS) - 1} cases cochées par défaut, réglages présents, "
              f"{len(TOUS)} lignes avec leur temps, "
              "chaque modèle examiné et utilisé pour prédire sans erreur")

    # Décocher des modèles et changer un réglage : seuls les cochés sont comparés, avec le bon réglage
    for case in app.checkbox:
        if case.label in (MODELES["svm"]["nom"], MODELES["foret"]["nom"]):
            case.uncheck()
    widget(app.number_input, "Nombre de voisins (K)").set_value(12)
    app.run()
    assert any("Vos choix ont changé" in i.value for i in app.info)
    widget(app.button, "Entraîner les modèles").click().run()
    resultats = app.session_state["ml_resultats"]
    assert [m["cle"] for m in resultats["modeles"]] == [c for c in TOUS if c not in ("svm", "foret")]
    assert modele_par_cle(resultats, "knn")["pipeline"].named_steps["modele"].n_neighbors == 12
    assert not any("Vos choix ont changé" in i.value for i in app.info)
    print("   ✔ SVM et forêt décochés, K = 12 : message « choix changés », puis les autres modèles + la référence, K = 12")

    # Tout décocher : bouton désactivé, pas de plantage
    for case in app.checkbox:
        if case.label in [MODELES[c]["nom"] for c in TOUS]:
            case.uncheck()
    app.run()
    assert widget(app.button, "Entraîner les modèles").disabled and not app.exception
    print("   ✔ aucun modèle coché : bouton « Entraîner » désactivé, avec une explication")


if __name__ == "__main__":
    verifier_tous_les_modeles()
    verifier_reglages()
    verifier_cas_limites()
    verifier_gros_fichier()
    verifier_interface()
    print("\nToutes les vérifications des nouveaux modèles sont passées ✅")
