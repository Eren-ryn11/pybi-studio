"""
Vérification des quatre travaux : type de problème, modèles pénalisés, comparateur allégé, onglet « Corrélations ».

Les mesures sont RECALCULÉES ici à la main (boucles Python : moyennes, sommes de carrés, rangs, khi-deux),
sans réutiliser modules/correlations.py.

1) Type de problème : règle, bandeau, forçage, avertissements, refus du guide
2) Modèles pénalisés en classification : mêmes noms, logistique L2 / L1 / elasticnet (saga), aide, explication
3) Corrélations nombre / nombre (Pearson, Spearman, signe)
4) Catégorie / nombre (η) et catégorie / catégorie (V de Cramér)
5) Cible binaire 0/1 : machines.csv, cible « panne »
6) Valeurs manquantes (calcul par paire), colonne constante, identifiant, dates, fichier trop petit
7) Fuite de données simulée, colonnes redondantes, grand nombre de colonnes
8) Guide (liste blanche, flèches, instructions) et Autopilote (étape, question de compréhension)
9) Pages (AppTest) : onglet Corrélations, lien vers le Machine Learning, bandeau du type de problème
"""

import math
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

from modules import correlations as C
from modules import ml
from modules.chargement import charger_fichier
from modules.guide import autopilote, evenements, guidage, mode_scripte
from modules.guide.actions import ErreurAction, valider_action
from modules.guide.plan import instructions_action

MACHINES = RACINE / "tests" / "donnees" / "machines.csv"   # copie du fichier machines.csv de l'utilisateur
alea = np.random.default_rng(0)


def charger(chemin: Path) -> pd.DataFrame:
    return charger_fichier(chemin.name, chemin.read_bytes())[0]


def machines_01() -> pd.DataFrame:
    """machines.csv avec « panne » codée 0 / 1 (le cas du bug signalé)."""
    df = charger(MACHINES)
    df["panne"] = (df["panne"] == "Oui").astype(int)
    return df


# ---------------------------------------------------------------------------
# Calculs à la main
# ---------------------------------------------------------------------------

def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))


def rangs(valeurs):
    """Rang de chaque valeur (1 = la plus petite) ; ex aequo : moyenne de leurs rangs."""
    ordre = sorted(range(len(valeurs)), key=lambda i: valeurs[i])
    r = [0.0] * len(valeurs)
    i = 0
    while i < len(ordre):
        j = i
        while j + 1 < len(ordre) and valeurs[ordre[j + 1]] == valeurs[ordre[i]]:
            j += 1
        for k in range(i, j + 1):
            r[ordre[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def eta(categories, valeurs):
    moyenne = sum(valeurs) / len(valeurs)
    groupes = {}
    for c, v in zip(categories, valeurs):
        groupes.setdefault(str(c), []).append(v)
    entre = sum(len(g) * (sum(g) / len(g) - moyenne) ** 2 for g in groupes.values())
    totale = sum((v - moyenne) ** 2 for v in valeurs)
    return math.sqrt(entre / totale)


def cramer(a, b):
    lignes, colonnes = sorted(set(map(str, a))), sorted(set(map(str, b)))
    n = len(a)
    compte = {(x, y): 0 for x in lignes for y in colonnes}
    for x, y in zip(a, b):
        compte[(str(x), str(y))] += 1
    total_ligne = {x: sum(compte[(x, y)] for y in colonnes) for x in lignes}
    total_colonne = {y: sum(compte[(x, y)] for x in lignes) for y in colonnes}
    khi = sum((compte[(x, y)] - total_ligne[x] * total_colonne[y] / n) ** 2 / (total_ligne[x] * total_colonne[y] / n)
              for x in lignes for y in colonnes)
    return min(1.0, math.sqrt(khi / (n * (min(len(lignes), len(colonnes)) - 1))))


def completes(df, a, b):
    """Les couples (a, b) des lignes où les deux cellules sont remplies."""
    return [(x, y) for x, y in zip(df[a].tolist(), df[b].tolist()) if not pd.isna(x) and not pd.isna(y)]


def proche(a, b, tolerance=1e-9):
    return abs(a - b) <= tolerance


# ---------------------------------------------------------------------------
# 1) Type de problème
# ---------------------------------------------------------------------------

def verifier_type_probleme():
    print("1) Type de problème")
    cas = [
        (pd.Series([0, 1] * 50, name="panne"), "classification"),          # le bug : 0/1 -> classification
        (pd.Series([0.0, 1.0] * 50, name="panne"), "classification"),      # 0/1 lus comme décimaux
        (pd.Series([0.0, 1.0, None] * 30, name="panne"), "classification"),  # avec des cellules vides
        (pd.Series([1.5, 2.5] * 30, name="x"), "classification"),          # 2 valeurs, même non entières
        (pd.Series(list(range(1, 11)) * 6, name="note"), "classification"),  # 10 valeurs entières
        (pd.Series(list(range(11)) * 6, name="age"), "regression"),        # 11 valeurs entières
        (pd.Series([1.5, 2.5, 3.5] * 20, name="x"), "regression"),         # 3 valeurs non entières
        (pd.Series(alea.normal(size=100), name="mesure"), "regression"),
        (pd.Series(["Oui", "Non"] * 10, name="panne"), "classification"),
        (pd.Series([True, False] * 10, name="b"), "classification"),
    ]
    for serie, attendu in cas:
        assert ml.detecter_tache(serie)[0] == attendu, (serie.name, serie.head(3).tolist(), attendu)
    print(f"   ✔ {len(cas)} cibles : 0/1 (entiers, décimaux, avec vides), 2 valeurs, 10 entiers → classification ; "
          "11 entiers, 3 décimaux, nombres continus → régression ; texte et booléens → classification")
    df = machines_01()
    assert ml.detecter_tache(df["panne"])[0] == "classification"
    assert ml.resume_tache(df["panne"], "classification") == "classification (la cible a 2 catégories : 0, 1)"
    assert ml.resume_tache(df["temperature_C"], "regression") == "régression (la cible est un nombre continu)"
    print("   ✔ machines.csv, « panne » 0/1 : classification ; bandeau « classification (la cible a 2 catégories : 0, 1) »")
    assert ml.avertissement_forcage(df["panne"], "regression") and not ml.avertissement_forcage(df["panne"], "classification")
    assert ml.avertissement_forcage(df["temperature_C"], "classification")
    assert not ml.avertissement_forcage(df["temperature_C"], "regression")
    print("   ✔ avertissement si on force une régression sur une cible à 2 valeurs, ou une classification sur un nombre "
          "continu ; aucun sinon")
    try:
        valider_action({"nom": "entrainer_modele", "parametres": {"cible": "panne", "tache": "regression"}},
                       df, [], mode_scripte.TERMES)
        raise AssertionError("régression forcée acceptée")
    except ErreurAction as erreur:
        assert "refusé" in str(erreur)
    print("   ✔ le guide (IA) ne peut pas imposer une régression sur « panne » 0/1")
    repartition = ml.desequilibre(df["panne"])
    oui = (df["panne"] == 1).mean()
    assert proche(repartition["parts"]["1"], oui) and repartition["desequilibre"] == (oui < 0.15)
    rare = pd.Series(["a"] * 90 + ["b"] * 10)
    assert ml.desequilibre(rare)["desequilibre"] and ml.desequilibre(rare)["minoritaire"] == "b"
    print(f"   ✔ déséquilibre : « 1 » = {100 * oui:.1f} % (pas d'alerte) ; une catégorie à 10 % → alerte (seuil 15 %)")


# ---------------------------------------------------------------------------
# 2) Modèles pénalisés
# ---------------------------------------------------------------------------

def verifier_penalises():
    print("2) Ridge / Lasso / ElasticNet en classification")
    for cle, part_l1 in [("ridge", 0.0), ("lasso", 1.0), ("elasticnet", 0.5)]:
        assert ml.nom_modele(cle, "classification") == ml.nom_modele(cle, "regression") == ml.MODELES[cle]["nom"]
        recherche = ml.creer_modele_regularise(cle, "classification")
        logistique = recherche.estimator
        assert isinstance(logistique, LogisticRegression)
        if part_l1:
            assert logistique.solver == "saga" and logistique.l1_ratio == part_l1
        assert "régression logistique" in ml.MODELES[cle]["aide_classification"]
    assert "L2" in ml.MODELES["ridge"]["aide_classification"]
    assert all(mot in ml.EXPLICATION_PENALITE for mot in ("régularisation", "surapprentissage", "nouvelles", "zéro"))
    preparation = ml.construire_preparation({"a": "nombre"})
    assert "StandardScaler" in str(preparation)
    print("   ✔ mêmes noms dans les deux tâches ; en classification : LogisticRegression L2, L1 et elasticnet (saga), "
          "variables standardisées ; aide « Ridge = régression logistique avec pénalité L2 » ; explication de la pénalité")


# ---------------------------------------------------------------------------
# 3) et 4) Les trois mesures
# ---------------------------------------------------------------------------

def verifier_mesures():
    print("3) Nombre / nombre")
    x = alea.normal(size=200)
    df = pd.DataFrame({"x": x, "y": 3 * x + alea.normal(size=200), "z": -x ** 3 + 0.1 * alea.normal(size=200),
                       "bruit": alea.normal(size=200)})
    for methode in ("pearson", "spearman"):
        r = C.analyser(df, list(df.columns), None, methode)
        for a in df.columns:
            for b in df.columns:
                if a == b:
                    continue
                xs, ys = [p[0] for p in completes(df, a, b)], [p[1] for p in completes(df, a, b)]
                attendu = pearson(rangs(xs), rangs(ys)) if methode == "spearman" else pearson(xs, ys)
                assert proche(r["valeur"].loc[a, b], attendu, 1e-9), (methode, a, b)
                assert proche(r["force"].loc[a, b], abs(attendu), 1e-9)
    r_p, r_s = C.analyser(df, list(df.columns)), C.analyser(df, list(df.columns), None, "spearman")
    assert r_p["valeur"].loc["x", "z"] < 0 and r_s["force"].loc["x", "z"] > r_p["force"].loc["x", "z"]
    assert r_s["force"].loc["x", "z"] > 0.9
    print(f"   ✔ Pearson et Spearman égaux au calcul à la main (rangs avec ex aequo) ; signe gardé (x / −x³ : "
          f"{r_p['valeur'].loc['x', 'z']:+.2f}) ; Spearman voit le lien non linéaire ({r_s['force'].loc['x', 'z']:.2f} "
          f"contre {r_p['force'].loc['x', 'z']:.2f})")

    print("4) Catégorie / nombre (η) et catégorie / catégorie (V de Cramér)")
    groupe = alea.choice(list("ABC"), 300)
    df = pd.DataFrame({"groupe": groupe, "valeur": np.select([groupe == "A", groupe == "B"], [10, 20], 30) +
                       alea.normal(0, 5, 300), "pareil": np.where(groupe == "A", "x", "y"),
                       "independante": alea.choice(["u", "v"], 300), "fixe": np.select([groupe == "A", groupe == "B"],
                                                                                         [1.0, 2.0], 3.0)})
    r = C.analyser(df, list(df.columns))
    assert proche(r["force"].loc["groupe", "valeur"], eta(df["groupe"].tolist(), df["valeur"].tolist()), 1e-9)
    assert r["mesure"].loc["groupe", "valeur"] == "η (êta)" and proche(r["force"].loc["groupe", "fixe"], 1.0, 1e-9)
    for a, b in [("groupe", "pareil"), ("groupe", "independante"), ("pareil", "independante")]:
        assert proche(r["force"].loc[a, b], cramer(df[a].tolist(), df[b].tolist()), 1e-9), (a, b)
        assert r["mesure"].loc[a, b] == "V de Cramér"
    assert r["force"].loc["groupe", "independante"] < 0.2 and proche(r["force"].loc["pareil", "pareil"], 1.0)
    assert set(r["mesures_utilisees"]) == {"nombre / nombre", "catégorie / nombre", "catégorie / catégorie"}
    print(f"   ✔ η égal au calcul à la main ({r['force'].loc['groupe', 'valeur']:.3f}) ; la catégorie qui fixe le nombre "
          f"→ η = 1 ; V de Cramér égal au khi-deux à la main (colonnes indépendantes : "
          f"{r['force'].loc['groupe', 'independante']:.3f}) ; les 3 mesures sont indiquées")


# ---------------------------------------------------------------------------
# 5) Cible binaire 0/1 (machines.csv)
# ---------------------------------------------------------------------------

def verifier_cible_binaire():
    print("5) machines.csv, cible « panne » codée 0/1")
    df = machines_01()
    gardees, exclues = C.colonnes_analysables(df)
    assert "machine_id" in exclues and "panne" in gardees
    r = C.analyser(df, gardees, "panne")
    classement = C.lien_avec_cible(r)
    for ligne in classement.to_dict("records"):
        colonne = ligne["Variable"]
        paires = completes(df, colonne, "panne")
        if C.genre(df[colonne]) == "nombre":
            attendu = abs(pearson([p[0] for p in paires], [p[1] for p in paires]))
            # avec une cible 0/1, |Pearson| = η (rapport de corrélation) : les deux lectures concordent
            assert proche(attendu, eta([p[1] for p in paires], [p[0] for p in paires]), 1e-9)
        else:
            attendu = cramer([p[0] for p in paires], [p[1] for p in paires])
        assert proche(ligne["Force du lien"], attendu, 1e-9) and ligne["Lignes utilisées"] == len(paires)
    assert list(classement["Force du lien"]) == sorted(classement["Force du lien"], reverse=True)
    premiere = classement.iloc[0]
    print(f"   ✔ classement trié, chaque force recalculée ; la plus liée : « {premiere['Variable']} » "
          f"({premiere['Mesure']} = {premiere['Force du lien']:.2f}, {premiere['Signe']}, lien {premiere['Niveau']}) ; "
          f"« machine_id » exclu ({exclues['machine_id']})")
    phrases = [C.phrase_lien(l, "panne") for l in classement.head(3).to_dict("records")]
    assert all("« panne »" in p for p in phrases)
    print(f"   ✔ phrase : {phrases[0][:110]}…")


# ---------------------------------------------------------------------------
# 6) Valeurs manquantes, exclusions, petit fichier
# ---------------------------------------------------------------------------

def verifier_cas_difficiles():
    print("6) Valeurs manquantes, exclusions, petit fichier")
    df = pd.DataFrame({"a": [1.0, 2, 3, None, 5, 6, 7, 8, None, 10, 11, 12],
                       "b": [2.0, None, 6, 8, 10, 13, 14, 15, 18, None, 22, 25],
                       "cat": ["x", "y", None, "x", "y", "x", "y", "x", "y", "x", "y", "x"],
                       "constante": [7] * 12, "id": [f"L{i}" for i in range(12)], "rang": list(range(1, 13)),
                       "date": pd.date_range("2024-01-01", periods=12)})
    gardees, exclues = C.colonnes_analysables(df)
    assert gardees == ["a", "b", "cat"], gardees
    assert "constante" in exclues["constante"] and "identifiant" in exclues["id"] and "identifiant" in exclues["rang"]
    assert "dates" in exclues["date"]
    print("   ✔ exclus avec la raison : colonne constante, identifiant texte, numéros qui se suivent, dates")
    r = C.analyser(df, gardees)
    paires = completes(df, "a", "b")
    assert r["lignes"].loc["a", "b"] == len(paires) == 8
    assert proche(r["valeur"].loc["a", "b"], pearson([p[0] for p in paires], [p[1] for p in paires]), 1e-12)
    assert r["lignes"].loc["a", "cat"] == len(completes(df, "a", "cat"))
    print(f"   ✔ calcul par paire : « a » / « b » sur les {len(paires)} lignes où les deux sont remplies (valeur exacte), "
          "nombre de lignes gardé pour chaque paire")
    try:
        C.analyser(df.head(9), gardees)
        raise AssertionError("9 lignes acceptées")
    except C.ErreurCorrelations as erreur:
        assert "au moins 10" in str(erreur)
    assert C.niveau(0.05) == "très faible" and C.niveau(0.1) == "faible" and C.niveau(0.3) == "moyen" \
        and C.niveau(0.6) == "fort" and C.niveau(float("nan")) == "non calculable"
    print("   ✔ moins de 10 lignes : message clair ; lecture 0,1 faible / 0,3 moyen / 0,6 fort")


# ---------------------------------------------------------------------------
# 7) Fuite, redondance, grand nombre de colonnes
# ---------------------------------------------------------------------------

def verifier_fuite_et_taille():
    print("7) Fuite de données, colonnes redondantes, grand nombre de colonnes")
    df = machines_01()
    df["code_panne"] = df["panne"] * 100 + alea.normal(0, 1, len(df))     # calculée à partir de la cible
    df["vibration_x2"] = df["vibration_mm_s"] * 2 + alea.normal(0, 0.05, len(df))   # copie d'une colonne
    gardees, _ = C.colonnes_analysables(df)
    r = C.analyser(df, gardees, "panne")
    assert [f["colonne"] for f in C.fuites(r)] == ["code_panne"]
    redondantes = {(p["a"], p["b"]) for p in C.paires_redondantes(r)}
    assert ("vibration_mm_s", "vibration_x2") in redondantes and all("panne" not in paire for paire in redondantes)
    assert "code_panne" not in C.variables_pour_ml(r) and "vibration_mm_s" in C.variables_pour_ml(r)
    print("   ✔ fuite simulée « code_panne » (lien > 0,95) signalée et retirée des variables proposées au ML ; "
          "« vibration_mm_s » / « vibration_x2 » signalées redondantes (≥ 0,85)")
    tableau = C.tableau_paires(r)
    n = len(r["colonnes"])
    assert len(tableau) == n * (n - 1) // 2 and set(tableau.columns) >= {"Colonne A", "Colonne B", "Mesure", "Lignes utilisées"}
    print(f"   ✔ tableau CSV : une ligne par paire ({len(tableau)} paires pour {n} colonnes)")
    large = pd.DataFrame(alea.normal(size=(300, 60)), columns=[f"c{i}" for i in range(60)])
    gardees, _ = C.colonnes_analysables(large)
    try:
        C.analyser(large, gardees)
        raise AssertionError("60 colonnes acceptées")
    except C.ErreurCorrelations as erreur:
        assert "maximum 40" in str(erreur)
    debut = time.perf_counter()
    r = C.analyser(large, gardees[:C.MAX_COLONNES])
    duree = time.perf_counter() - debut
    figure = C.figure_matrice(r, masquer_haut=True)
    assert np.isnan(np.array(figure.data[0].z, dtype=float)[0, 1]) and not np.isnan(np.array(figure.data[0].z, dtype=float)[1, 0])
    print(f"   ✔ 60 colonnes : refusé au-delà de 40 (avec message) ; 40 colonnes = 780 paires en {duree:.2f} s ; "
          "triangle du haut masqué")


# ---------------------------------------------------------------------------
# 8) Guide et autopilote
# ---------------------------------------------------------------------------

def verifier_guide_autopilote():
    print("8) Guide (liste blanche, flèches) et Autopilote (étape, question)")
    df = charger(RACINE / "data" / "ingenierie.xlsx")
    action = valider_action({"nom": "analyser_correlations", "parametres": {"cible": "Panne"}}, df, [], mode_scripte.TERMES)
    assert action["parametres"] == {"cible": "Panne", "methode": "pearson"}
    for mauvais in [{"cible": "Machine"}, {"cible": "Date mesure"}, {"cible": "absente"}, {"methode": "kendall"},
                    {"cible": "Panne", "code": "import os"}]:
        try:
            propre = valider_action({"nom": "analyser_correlations", "parametres": mauvais}, df, [], mode_scripte.TERMES)
            assert "code" not in propre["parametres"], "paramètre inconnu transmis"
        except ErreurAction:
            pass
    print("   ✔ liste blanche : cible identifiant, date ou absente et mesure inconnue refusées ; paramètre inconnu ignoré")
    micro = guidage.micro_etapes(action)
    assert [m["cible"]["libelle"] for m in micro] == ["Corrélations", "Variable cible (facultatif)",
                                                       "Force du lien avec la cible"]
    assert all(m["cible"]["libelle"] in guidage.ELEMENTS_INTERFACE for m in micro)
    page, texte, _ = instructions_action(action)
    assert page == "visualisation" and "Corrélations" in texte
    print("   ✔ « Montre-moi » : 3 flèches (onglet, cible, classement) et instructions écrites (plan B)")
    objectif = autopilote.objectif_depuis_but("savoir quels facteurs influencent la panne", df)
    scenario = autopilote.construire_scenario("savoir quels facteurs influencent la panne", df, None, objectif)
    titres = [e["titre"] for e in scenario["etapes"]]
    etape = scenario["etapes"][titres.index("Corrélations avec la cible")]
    assert titres.index("Corrélations avec la cible") < titres.index("Entraîner les modèles")
    assert etape["action"]["nom"] == "analyser_correlations" and etape["micro"]
    assert {"visualisation.onglet": "Corrélations"} in [m["imposer"] for m in etape["micro"]]
    evenement = {"numero": 4, "type": "correlations_analysees", "details": {}}
    question = mode_scripte.question_comprehension(evenement)
    assert question and "cause" in question["choix"][question["bonne"]]
    assert "correlations_analysees" in evenements.TYPES
    print("   ✔ autopilote (ingenierie, panne) : étape « Corrélations avec la cible » avant l'entraînement, gestes "
          "rejoués, question de compréhension « lien, pas cause »")


# ---------------------------------------------------------------------------
# 9) Pages
# ---------------------------------------------------------------------------

def lancer(df, nom):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=240)
    app.session_state["donnees"] = df
    app.session_state["donnees_originales"] = df.copy()
    app.session_state["nom_fichier"] = nom
    app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": ";"}
    app.session_state["historique"] = []
    return app.run()


def widget(liste, libelle):
    return next(w for w in liste if w.label == libelle)


def verifier_pages():
    print("9) Pages (AppTest)")
    df = machines_01()
    app = lancer(df, "machines.csv")
    app.switch_page("vues/machine_learning.py").run()
    widget(app.selectbox, "Colonne à prédire").set_value("panne").run()
    assert not app.exception, app.exception
    assert any("Type de problème détecté : classification (la cible a 2 catégories : 0, 1)" in i.value for i in app.info)
    choix = widget(app.selectbox, "Type de problème")
    assert choix.value == "automatique" and choix.options == ["Automatique", "Classification", "Régression"]
    choix.set_value("regression").run()
    assert any("n'a que 2 valeurs" in w.value for w in app.warning)
    print("   ✔ Machine Learning, machines.csv + panne 0/1 : bandeau « classification », liste Automatique / "
          "Classification / Régression, avertissement si on force la régression")
    widget(app.selectbox, "Type de problème").set_value("automatique").run()
    widget(app.button, "Entraîner les modèles").click().run()
    assert not app.exception, app.exception
    resultats = app.session_state["ml_resultats"]
    assert resultats["tache"] == "classification"
    labels = {m.label for m in app.metric}
    assert {"F1", "Précision", "Rappel"} <= labels and any("Matrice de confusion" in m.value for m in app.markdown)
    print("   ✔ entraînement en classification : F1, précision, rappel et matrice de confusion affichés")

    app = lancer(df, "machines.csv")
    app.switch_page("vues/visualisation.py").run()
    assert any(t.label.endswith("Corrélations") for t in app.tabs)
    widget(app.selectbox, "Variable cible (facultatif)").set_value("panne").run()
    assert not app.exception, app.exception
    assert any(s.value.startswith("Force du lien avec la cible") for s in app.subheader)
    assert sum(m.value.startswith("- «") and "« panne »" in m.value for m in app.markdown) == 3
    assert any("Mesures utilisées" in c.value for c in app.caption)
    assert any("Corrélation n'est pas causalité" in m.value for m in app.markdown)
    assert any(b.label == "Télécharger les corrélations (CSV)" for b in app.get("download_button"))
    print("   ✔ onglet Corrélations : matrice, classement, 3 phrases, mesures indiquées, encadré pédagogique, CSV")
    widget(app.button, "Utiliser ces variables dans le Machine Learning").click().run()
    assert not app.exception, app.exception
    attendues = C.variables_pour_ml(C.analyser(df, C.colonnes_analysables(df)[0], "panne"))
    choisies = widget(app.multiselect, "Colonnes explicatives").value
    assert app.session_state["ml_cible"] == "panne" and set(choisies) == set(attendues), (choisies, attendues)
    assert any(t.value == "Machine Learning" for t in app.title)
    print(f"   ✔ « Utiliser ces variables dans le Machine Learning » : page ML ouverte, cible « panne », "
          f"variables présélectionnées {choisies}")

    # Le guide exécute l'action : l'onglet s'ouvre sur la bonne cible, l'événement est noté
    app = lancer(df, "machines.csv")
    for bouton in ("Démarrer une analyse", "Non, aide-moi", "Objectif 1"):   # comme verifier_guide
        widget(app.button, bouton).click().run()
    app.session_state["guide"]["action_proposee"] = valider_action(
        {"nom": "analyser_correlations", "parametres": {"cible": "panne"}}, df, [], mode_scripte.TERMES)
    app.run()
    widget(app.button, "Oui, fais-le").click().run()
    assert not app.exception, app.exception
    assert widget(app.selectbox, "Variable cible (facultatif)").value == "panne"
    assert any(s.value.startswith("Force du lien avec la cible") for s in app.subheader)
    assert any(e["type"] == "correlations_analysees" for e in app.session_state["journal"])
    print("   ✔ action du guide « analyser_correlations » : Visualisation ouverte, cible réglée, événement noté")

    # Sans colonne de catégories (etudiants réduit aux nombres) et fichier trop petit
    etudiants = charger(RACINE / "data" / "etudiants.csv")
    nombres = etudiants[[c for c in etudiants.columns if C.genre(etudiants[c]) == "nombre"]]
    app = lancer(nombres, "nombres.csv")
    app.switch_page("vues/visualisation.py").run()
    assert not app.exception
    assert list(C.analyser(nombres, C.colonnes_analysables(nombres)[0])["mesures_utilisees"]) == ["nombre / nombre"]
    app = lancer(etudiants.head(8), "petit.csv")
    app.switch_page("vues/visualisation.py").run()
    assert not app.exception and any("au moins 10" in i.value for i in app.info)
    print("   ✔ dataset sans catégorie : seule la mesure nombre / nombre ; 8 lignes : message, pas d'erreur")


if __name__ == "__main__":
    verifier_type_probleme()
    verifier_penalises()
    verifier_mesures()
    verifier_cible_binaire()
    verifier_cas_difficiles()
    verifier_fuite_et_taille()
    verifier_guide_autopilote()
    verifier_pages()
    print("\nTOUT EST BON")
