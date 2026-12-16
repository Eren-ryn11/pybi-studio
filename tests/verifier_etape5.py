"""
Vérifications de l'étape 5 : Machine Learning.

Lancement (depuis la racine du projet) :  python tests/verifier_etape5.py
"""

import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from modules.chargement import charger_fichier
from modules.ml import (
    MAX_CLASSES, MIN_LIGNES, ErreurML, analyser_explicatives, champs_formulaire, detecter_fuites, detecter_tache,
    entrainer_et_comparer, modele_par_cle, phrases_matrice_confusion, predire, predire_un_cas,
    preparer_fichier_a_predire,
)
from verifier_etape3_4 import choisir, etapes_conversion, lancer_app, preparer, widget


# (fichier, cible, tâche attendue)
CAS = [
    ("etudiants.csv", "Admis", "classification"),
    ("etudiants.csv", "Moyenne", "regression"),
    ("ingenierie.xlsx", "Panne", "classification"),
    ("ingenierie.xlsx", "Consommation (kWh)", "regression"),
    ("ventes.csv", "Canal", "classification"),
    ("ventes.csv", "Chiffre d'affaires (€)", "regression"),
]


def colonnes_par_defaut(df, cible):
    return [a["colonne"] for a in analyser_explicatives(df, cible) if a["inclure"]]


def entrainer(df, cible, tache, colonnes=None):
    return entrainer_et_comparer(df, cible, colonnes or colonnes_par_defaut(df, cible), tache)


# ---------------------------------------------------------------------------
# 1) Classification et régression sur les fichiers de data/
# ---------------------------------------------------------------------------

def verifier_entrainements():
    print("1) Classification et régression sur chaque fichier")
    for fichier, cible, tache_attendue in CAS:
        df = preparer(RACINE / "data" / fichier)
        tache, _ = detecter_tache(df[cible])
        assert tache == tache_attendue, (fichier, cible, tache)

        debut = time.perf_counter()
        r = entrainer(df, cible, tache)
        duree = time.perf_counter() - debut

        # Séparation 80 / 20
        assert r["nb_entrainement"] + r["nb_test"] == r["nb_lignes"] == df[cible].notna().sum()
        assert abs(r["nb_test"] - 0.2 * r["nb_lignes"]) <= 1

        # Meilleur modèle = meilleur score en validation croisée (hors référence)
        candidats = [m for m in r["modeles"] if m["cle"] != "reference"]
        assert r["meilleur"] == max(candidats, key=lambda m: m["cv_moyenne"])["cle"]

        # Référence naïve, recalculée à la main
        reference = modele_par_cle(r, "reference")
        y_test = r["y_test"]
        y_train = preparer_y_train(df, cible, tache, r)
        if tache == "classification":
            majoritaire = y_train.value_counts().idxmax()
            assert np.isclose(reference["metriques"]["Exactitude"], (y_test == majoritaire).mean())
        else:
            assert np.isclose(reference["metriques"]["MAE"], (y_test - y_train.mean()).abs().mean())

        # Le pipeline n'a appris que sur l'entraînement : médianes de l'imputation = médianes des 80 %
        pipeline = modele_par_cle(r, r["meilleur"])["pipeline"]
        preparation = pipeline.named_steps["preparation"]
        if "nombres" in preparation.named_transformers_:
            colonnes_nombres = preparation.transformers_[[t[0] for t in preparation.transformers_].index("nombres")][2]
            X_train = df.loc[y_train.index, colonnes_nombres].apply(pd.to_numeric, errors="coerce")
            medianes = preparation.named_transformers_["nombres"].named_steps["imputation"].statistics_
            assert np.allclose(medianes, X_train.median().values), "imputation ajustée hors de l'entraînement"

        # Matrice de confusion : les phrases reprennent les vrais comptes
        if tache == "classification":
            meilleur = modele_par_cle(r, r["meilleur"])
            matrice = confusion_matrix(y_test, meilleur["predictions_test"], labels=r["classes"])
            phrases = phrases_matrice_confusion(y_test, meilleur["predictions_test"], r["classes"])
            assert all(f"Sur {matrice[i].sum()} cas" in phrases[i] for i in range(len(r["classes"])))

        # Importances : une valeur par colonne explicative
        assert sorted(r["importances"]["Colonne"]) == sorted(r["colonnes"])

        # Reproductible (graine fixe). Tolérance d'un milliardième : la forêt additionne les votes
        # de ses arbres en parallèle, dans un ordre variable, ce qui change parfois la 16e décimale.
        r2 = entrainer(df, cible, tache)
        for m1, m2 in zip(r["modeles"], r2["modeles"]):
            assert all(np.isclose(m1["metriques"][k], m2["metriques"][k], rtol=1e-9) for k in m1["metriques"])

        nom_score = "F1" if tache == "classification" else "R²"
        meilleur = modele_par_cle(r, r["meilleur"])
        print(f"   ✔ {fichier} / {cible} ({tache}) : {meilleur['nom']}, {nom_score} test "
              f"{meilleur['metriques'][nom_score]:.2f} vs référence {reference['metriques'][nom_score]:.2f} "
              f"→ « {r['verdict']['niveau']} » | top variable : {r['importances']['Colonne'][0]} | "
              f"{len(r['alertes'])} alerte(s) | {duree:.1f} s")


def preparer_y_train(df, cible, tache, r):
    """Retrouve y d'entraînement : toutes les lignes avec une cible, sauf celles du test."""
    from modules.ml import preparer_cible
    y = preparer_cible(df[cible].dropna(), tache)
    return y.drop(r["y_test"].index)


def verifier_guidage():
    print("2) Guidage : exclusions par défaut, fuites, dates")
    df = preparer(RACINE / "data" / "etudiants.csv")
    exclues = {a["colonne"]: a["raison"] for a in analyser_explicatives(df, "Admis") if not a["inclure"]}
    assert "identifiant" in exclues["ID étudiant"]
    fuites = detecter_fuites(df, "Admis", colonnes_par_defaut(df, "Admis"), "classification")
    assert [f["colonne"] for f in fuites] == ["Moyenne"]
    print(f"   ✔ étudiants : « ID étudiant » exclu ({exclues['ID étudiant']}) ; "
          f"fuite détectée : « Moyenne » (Admis = Moyenne ≥ 10)")

    # Fuite « combinée » (Moyenne = moyenne des deux notes) : non détectable colonne par colonne,
    # mais signalée par l'alerte « score presque parfait »
    r = entrainer(df, "Moyenne", "regression")
    assert detecter_fuites(df, "Moyenne", r["colonnes"], "regression") == []
    assert any("presque parfait" in a for a in r["alertes"])
    print("   ✔ « Moyenne » = moyenne de deux notes : pas de fuite par colonne seule, mais alerte « score presque parfait »")

    # Sans la fuite, le verdict est plus modeste
    colonnes = [c for c in colonnes_par_defaut(df, "Admis") if c != "Moyenne"]
    r = entrainer(df, "Admis", "classification", colonnes)
    print(f"   ✔ sans « Moyenne » : verdict « {r['verdict']['niveau']} » (F1 test "
          f"{modele_par_cle(r, r['meilleur'])['metriques']['F1']:.2f})")

    ventes = charger_fichier("ventes.csv", (RACINE / "data" / "ventes.csv").read_bytes())[0]
    exclues = {a["colonne"]: a["raison"] for a in analyser_explicatives(ventes, "Canal") if not a["inclure"]}
    assert "constante" in exclues["Devise"] and "date écrite en texte" in exclues["Date"]
    print("   ✔ ventes brutes : « Devise » exclue (constante), « Date » exclue (date écrite en texte)")

    ingenierie = preparer(RACINE / "data" / "ingenierie.xlsx")
    analyse = {a["colonne"]: a for a in analyser_explicatives(ingenierie, "Panne")}
    assert analyse["Date mesure"]["inclure"] and "année" in analyse["Date mesure"]["raison"]
    assert not analyse["Machine"]["inclure"] and "trop de valeurs" in analyse["Machine"]["raison"]
    r = entrainer(ingenierie, "Panne", "classification")
    pipeline = modele_par_cle(r, "foret")["pipeline"]
    dates = pipeline.named_steps["preparation"].named_transformers_["dates"]
    X = ingenierie[["Date mesure"]].head(3)
    assert dates.named_steps["extraction"].transform(X).shape[1] == 3
    print("   ✔ ingénierie : « Date mesure » transformée en année / mois / jour de la semaine ; "
          "« Machine » exclue (59 valeurs)")


# ---------------------------------------------------------------------------
# 3) Cas limites
# ---------------------------------------------------------------------------

def attendre_erreur(fonction, mot_cle: str, description: str):
    try:
        fonction()
    except ErreurML as erreur:
        assert mot_cle in str(erreur), (description, str(erreur))
        print(f"   ✔ {description} : « {erreur} »")
        return
    raise AssertionError(f"{description} : une erreur claire était attendue")


def verifier_cas_limites():
    print("3) Cas limites")
    hasard = np.random.default_rng(0)
    n = 300
    base = pd.DataFrame({"a": hasard.normal(size=n), "b": hasard.choice(["x", "y", "z"], n),
                         "c": hasard.normal(size=n)})

    attendre_erreur(lambda: entrainer(base.assign(cible="Oui"), "cible", "classification", ["a", "b"]),
                    "une seule catégorie", "cible avec une seule classe")
    attendre_erreur(lambda: entrainer(base.assign(cible=np.nan), "cible", "classification", ["a", "b"]),
                    "entièrement vide", "cible entièrement manquante")
    attendre_erreur(lambda: entrainer(base.head(20).assign(cible=["A", "B"] * 10), "cible", "classification", ["a"]),
                    f"au moins {MIN_LIGNES}", "trop peu de lignes (20)")
    attendre_erreur(lambda: entrainer(base.assign(cible=[f"C{i % 40}" for i in range(n)]), "cible",
                                      "classification", ["a"]), f"maximum {MAX_CLASSES}", "trop de classes (40)")
    attendre_erreur(lambda: entrainer(base.assign(cible="x"), "cible", "regression", ["a"]),
                    "n'est pas une colonne de nombres", "régression sur du texte")
    attendre_erreur(lambda: entrainer_et_comparer(base.assign(cible=1), "cible", [], "classification"),
                    "au moins une colonne", "aucune colonne explicative")

    # Cible partiellement manquante : lignes écartées + alerte
    partielle = base.assign(cible=np.where(base["a"] > 0, "Haut", "Bas"))
    partielle.loc[:29, "cible"] = np.nan
    r = entrainer(partielle, "cible", "classification", ["a", "b"])
    assert r["nb_lignes"] == n - 30 and any("écartées" in a for a in r["alertes"])
    print(f"   ✔ cible partiellement manquante : 30 lignes écartées, {r['nb_lignes']} utilisées")

    # Peu de lignes (50) : entraînement possible, avec alerte
    r = entrainer(partielle.dropna().head(50), "cible", "classification", ["a", "b"])
    assert any("Peu de données" in a for a in r["alertes"])
    print("   ✔ 50 lignes : entraînement possible, alerte « peu de données »")

    # Classes déséquilibrées
    desequilibre = base.assign(cible=np.where(np.arange(n) < 15, "Rare", "Courant"))
    r = entrainer(desequilibre, "cible", "classification", ["a", "b"])
    assert any("déséquilibrées" in a for a in r["alertes"])
    print("   ✔ classes déséquilibrées (5 %) : alerte")

    # Surapprentissage : cible au hasard -> la forêt apprend par cœur
    bruit = base.assign(cible=hasard.choice(["A", "B"], n))
    r = entrainer(bruit, "cible", "classification", ["a", "b", "c"])
    assert any("Surapprentissage" in a for a in r["alertes"]) and r["verdict"]["niveau"] == "peu fiable"
    print("   ✔ cible au hasard : alerte de surapprentissage et verdict « peu fiable »")

    # Texte à nombreuses valeurs ajouté de force (300 valeurs différentes)
    identifiants = base.assign(ident=[f"ID{i}" for i in range(n)], cible=np.where(base["a"] > 0, "Haut", "Bas"))
    assert not next(a for a in analyser_explicatives(identifiants, "cible") if a["colonne"] == "ident")["inclure"]
    r = entrainer(identifiants, "cible", "classification", ["a", "ident"])
    print(f"   ✔ texte à 300 valeurs ajouté de force : entraînement OK (regroupement des valeurs rares), "
          f"verdict « {r['verdict']['niveau']} »")

    # Colonne explicative entièrement vide ajoutée de force
    vide = base.assign(vide=np.nan, cible=np.where(base["a"] > 0, "Haut", "Bas"))
    try:
        entrainer(vide, "cible", "classification", ["a", "vide"])
        print("   ✔ colonne explicative entièrement vide ajoutée de force : entraînement OK")
    except ErreurML as erreur:
        print(f"   ✔ colonne explicative entièrement vide : « {erreur} »")


# ---------------------------------------------------------------------------
# 4) Prédiction
# ---------------------------------------------------------------------------

def verifier_predictions():
    print("4) Prédiction d'un cas et d'un fichier")
    df = preparer(RACINE / "data" / "ventes.csv")
    r = entrainer(df, "Canal", "classification")

    # Formulaire : valeurs par défaut -> prédiction + probabilités
    valeurs = {champ["colonne"]: champ["defaut"] for champ in champs_formulaire(df, r["roles"])}
    resultat = predire_un_cas(r, r["meilleur"], valeurs)
    assert resultat["prediction"] in r["classes"] and np.isclose(sum(resultat["probabilites"].values()), 100, atol=0.2)
    print(f"   ✔ un cas (valeurs typiques) : « {resultat['prediction']} », probabilités {resultat['probabilites']}")

    # Catégorie jamais vue
    valeurs[next(c for c, role in r["roles"].items() if role == "categorie")] = "Valeur inconnue"
    predire_un_cas(r, r["meilleur"], valeurs)
    print("   ✔ catégorie jamais vue à l'entraînement : prédiction sans erreur")

    # Fichier brut (dates en texte, séparateur ;) : la préparation est rejouée sur les colonnes
    brut = charger_fichier("ventes.csv", (RACINE / "data" / "ventes.csv").read_bytes())[0]
    prepare, messages = preparer_fichier_a_predire(brut, etapes_conversion(brut) + [{"action": "supprimer_doublons"}])
    sortie = predire(r, r["meilleur"], prepare)
    assert len(sortie) == len(brut)  # « supprimer les doublons » n'est pas rejoué : une prédiction par ligne
    assert sortie["Probabilité (%)"].between(0, 100).all()
    print(f"   ✔ fichier entier : {len(sortie)} lignes prédites (dates converties, aucune ligne retirée)")

    # Régression sur un fichier
    r = entrainer(df, "Chiffre d'affaires (€)", "regression")
    sortie = predire(r, r["meilleur"], df.head(20))
    assert sortie["Prédiction (Chiffre d'affaires (€))"].notna().all()

    attendre_erreur(lambda: predire(r, r["meilleur"], df.drop(columns=["Quantité"])),
                    "absente", "fichier sans une colonne nécessaire")


# ---------------------------------------------------------------------------
# 5) Interface
# ---------------------------------------------------------------------------

def verifier_interface():
    print("5) Interface Streamlit")
    for fichier, cible, tache in CAS:
        df = preparer(RACINE / "data" / fichier)
        app = lancer_app(df, fichier)
        app.switch_page("vues/machine_learning.py").run()
        choisir(app, "Colonne à prédire", cible)
        assert widget(app.selectbox, "Type de problème").value == "automatique"   # type détecté, gardé tel quel
        assert any(f"Type de problème détecté : {'classification' if tache == 'classification' else 'régression'}"
                   in i.value for i in app.info)
        widget(app.button, "Entraîner les modèles").click().run()
        erreurs = [e.value for e in app.error if not e.value.startswith(("**Verdict", "**Attention : modèle peu fiable"))]  # « peu fiable » s'affiche en rouge
        assert not app.exception and not erreurs, (fichier, cible, app.exception, erreurs)
        assert any(e.value.startswith("**Verdict") for e in list(app.success) + list(app.warning) + list(app.error))
        graphiques = len(app.get("plotly_chart"))
        widget(app.button, "Prédire").click().run()
        assert not app.exception
        print(f"   ✔ {fichier} / {cible} : entraînement, verdict, {graphiques} graphiques, prédiction d'un cas")

    # Cas limites dans l'interface : message d'erreur, pas de plantage
    ventes = preparer(RACINE / "data" / "ventes.csv")
    app = lancer_app(ventes, "ventes.csv")
    app.switch_page("vues/machine_learning.py").run()
    # Cible proposée par défaut : la dernière colonne prédictible (pas un identifiant)
    for fichier, attendue in [("etudiants.csv", "Admis"), ("ingenierie.xlsx", "Panne")]:
        autre = lancer_app(preparer(RACINE / "data" / fichier), fichier)
        autre.switch_page("vues/machine_learning.py").run()
        assert autre.selectbox[0].value == attendue, (fichier, autre.selectbox[0].value)
    print(f"   ✔ cible proposée par défaut : « Admis » (étudiants), « Panne » (ingénierie), ventes : "
          f"« {app.selectbox[0].value} »")

    # Cible inutilisable : signalée dès l'étape 1, bouton désactivé
    choisir(app, "Colonne à prédire", "Devise")
    assert not app.exception and "une seule catégorie" in app.error[0].value
    assert widget(app.button, "Entraîner les modèles").disabled
    print(f"   ✔ cible constante (« Devise ») signalée avant l'entraînement, bouton désactivé : "
          f"« {app.error[0].value} »")
    machine = lancer_app(preparer(RACINE / "data" / "ingenierie.xlsx"), "ingenierie.xlsx")
    machine.switch_page("vues/machine_learning.py").run()
    choisir(machine, "Colonne à prédire", "Machine")
    assert "59 catégories" in machine.error[0].value and widget(machine.button, "Entraîner les modèles").disabled
    print(f"   ✔ cible à 59 valeurs (« Machine ») : « {machine.error[0].value} »")

    # Changer de type : la régression est proposée seulement pour les nombres
    choisir(app, "Colonne à prédire", "Région")
    assert widget(app.selectbox, "Type de problème").options == ["Automatique", "Classification"]
    choisir(app, "Colonne à prédire", "Quantité")
    widget(app.selectbox, "Type de problème").set_value("classification").run()
    widget(app.button, "Entraîner les modèles").click().run()
    assert not app.exception and not [e for e in app.error if not e.value.startswith(("**Verdict", "**Attention : modèle peu fiable"))]
    print("   ✔ « Quantité » (nombre) prédite en classification sur demande ; texte : régression non proposée")


def verifier_gros_fichier():
    print("6) Fluidité sur 50 000 lignes")
    df = preparer(RACINE / "data" / "ventes.csv")
    gros = pd.concat([df] * (50_000 // len(df) + 1)).head(50_000).reset_index(drop=True)
    for cible, tache in [("Canal", "classification"), ("Chiffre d'affaires (€)", "regression")]:
        debut = time.perf_counter()
        colonnes = colonnes_par_defaut(gros, cible)
        detecter_fuites(gros, cible, colonnes, tache)
        milieu = time.perf_counter()
        r = entrainer(gros, cible, tache)
        print(f"   ✔ {cible} ({tache}) : fuites {milieu - debut:.1f} s, entraînement de {len(r['modeles'])} modèles "
              f"{time.perf_counter() - milieu:.1f} s (validation croisée sur {r['nb_lignes_validation']} lignes)")


if __name__ == "__main__":
    verifier_entrainements()
    verifier_guidage()
    verifier_cas_limites()
    verifier_predictions()
    verifier_interface()
    verifier_gros_fichier()
    print("\nToutes les vérifications de l'étape 5 sont passées ✅")
