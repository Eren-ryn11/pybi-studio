"""
Vérification des modèles linéaires : régularisation, coefficients, descente de gradient.
Lancer : python tests/verifier_lineaires.py

1) Descente de gradient : mêmes coefficients que scikit-learn ET qu'un calcul indépendant
   (équations normales pour la régression, gradient nul au minimum pour la classification)
2) Ridge / Lasso / ElasticNet : meilleur alpha, coefficients recalculés, chemin (Lasso met des zéros), phrase
3) Colonnes très corrélées, dataset minuscule, une seule colonne explicative
4) Alertes de la descente : divergence, trop lent
5) Équations w1, w2… recalculées (régression) ; schémas simple / polynomial contre des moindres carrés à la main
6) Interface : onglet « Équations et schémas » (les onglets « Modèles linéaires avancés » et « Surface 3D » sont retirés)
7) Gros fichier : durée raisonnable
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules import lineaires, ml  # noqa: E402
from modules.ml import entrainer_et_comparer, modele_par_cle  # noqa: E402
from modules.types_colonnes import role_colonne  # noqa: E402
from verifier_etape3_4 import choisir, lancer_app, preparer, widget  # noqa: E402
from verifier_etape5 import colonnes_par_defaut  # noqa: E402

LINEAIRES = ["lineaire", "ridge", "lasso", "elasticnet"]


def colonnes_nombres(df, cible, exclues=()):
    return [c for c in df.columns if c != cible and c not in exclues and role_colonne(df[c]) == "nombre"]


def descendre(demo, taux, iterations):
    penalite = lineaires.penalite_sklearn(len(demo["y"])) if demo["logistique"] else 0.0
    resultat = lineaires.descente_de_gradient(demo["X"], demo["y"], taux, iterations, demo["logistique"], penalite)
    reference = lineaires.solution_sklearn(demo["X"], demo["y"], demo["logistique"])
    return resultat, reference, lineaires.diagnostiquer(resultat, reference, taux)


# ---------------------------------------------------------------------------
# 1) Descente de gradient contre scikit-learn et contre un calcul indépendant
# ---------------------------------------------------------------------------

def verifier_descente():
    print("1) Descente de gradient : coefficients comparés à scikit-learn et à un calcul indépendant")
    # Régression (ventes) : la solution exacte s'obtient aussi par les « équations normales » (moindres carrés)
    ventes = preparer(RACINE / "data" / "ventes.csv")
    cible = "Chiffre d'affaires (€)"
    demo = lineaires.preparer_demo(ventes, cible, colonnes_nombres(ventes, cible), "regression")
    resultat, reference, diagnostic = descendre(demo, 0.1, 500)
    X1 = np.column_stack([demo["X"], np.ones(len(demo["y"]))])           # colonne de 1 pour la constante b
    exacte = np.linalg.lstsq(X1, demo["y"], rcond=None)[0]
    assert diagnostic["niveau"] == "ok", diagnostic
    assert np.allclose(resultat["w"], exacte[:-1], atol=1e-3) and np.isclose(resultat["b"], exacte[-1], atol=1e-3)
    assert np.allclose(reference["w"], exacte[:-1], atol=1e-6)
    print(f"   ✔ ventes.csv (régression, {len(demo['noms'])} colonnes) : écart max descente / scikit-learn "
          f"{diagnostic['ecart_max']:.1e}, identique aux moindres carrés calculés à la main "
          f"(w = {np.round(resultat['w'], 2).tolist()})")

    # Classification (étudiants, sans la fuite « Moyenne ») : au minimum, le gradient doit être nul
    etudiants = preparer(RACINE / "data" / "etudiants.csv")
    demo = lineaires.preparer_demo(etudiants, "Admis", colonnes_nombres(etudiants, "Admis", ["Moyenne"]),
                                   "classification", "Oui")
    resultat, reference, diagnostic = descendre(demo, 1.0, 5000)
    assert diagnostic["niveau"] == "ok", diagnostic
    assert diagnostic["ecart_max"] < 0.05, diagnostic
    n = len(demo["y"])
    penalite = lineaires.penalite_sklearn(n)
    p = lineaires.sigmoide(demo["X"] @ reference["w"] + reference["b"])
    gradient = demo["X"].T @ (p - demo["y"]) / n + penalite * reference["w"]   # formule écrite à la main
    assert np.abs(gradient).max() < 1e-6, gradient
    print(f"   ✔ etudiants.csv (classification « Admis = Oui », {len(demo['noms'])} colonnes) : écart max "
          f"{diagnostic['ecart_max']:.3f} avec scikit-learn, dont la solution annule bien le gradient écrit à la main")


# ---------------------------------------------------------------------------
# 2) Ridge, Lasso, ElasticNet
# ---------------------------------------------------------------------------

def verifier_regularisation():
    print("2) Ridge, Lasso, ElasticNet : alpha, coefficients, chemin, phrase")
    for fichier, cible, tache, exclues in [("ventes.csv", "Chiffre d'affaires (€)", "regression", []),
                                           ("etudiants.csv", "Admis", "classification", ["Moyenne"])]:
        df = preparer(RACINE / "data" / fichier)
        colonnes = [c for c in colonnes_par_defaut(df, cible) if c not in exclues]
        r = entrainer_et_comparer(df, cible, colonnes, tache, choix_modeles=LINEAIRES)
        assert [m["cle"] for m in r["modeles"]] == ["reference"] + LINEAIRES
        classe = lineaires.classe_suivie_par_defaut(r)

        for cle in lineaires.MODELES_REGULARISES:
            courbe, meilleur = lineaires.courbe_alpha(r, cle)
            assert len(courbe) == len(ml.ALPHAS) and np.isclose(courbe.loc[courbe["score"].idxmax(), "alpha"], meilleur)

        tableau = lineaires.tableau_coefficients(r, classe)
        assert list(tableau.columns) == [modele_par_cle(r, c)["nom"] for c in LINEAIRES]
        assert tableau.notna().all().all()

        # Coefficients recalculés directement avec scikit-learn, sur les données préparées
        preparation = modele_par_cle(r, "ridge")["pipeline"].named_steps["preparation"]
        X, y = preparation.transform(r["X_train"]), r["y_train"]
        if tache == "regression":
            _, alpha = lineaires.courbe_alpha(r, "ridge")
            ecart = y.std(ddof=0)
            attendu = Ridge(alpha=alpha).fit(X, (y - y.mean()) / ecart).coef_ * ecart
            gardees = X.std(axis=0) > 0                                    # colonnes non constantes
            noms = preparation.get_feature_names_out()[gardees]
            assert np.allclose(tableau.loc[noms, "Ridge (pénalité L2)"], attendu[gardees])
            assert np.allclose(tableau.loc[noms, "Régression logistique / linéaire"],
                               LinearRegression().fit(X, y).coef_[gardees])
            assert "Date (année)" not in tableau.index                   # toutes les ventes sont de 2024

        # Chemin : à l'alpha le plus grand, Lasso a mis TOUS les coefficients à zéro ; Ridge n'en met aucun
        chemin_lasso = lineaires.chemin_regularisation(r, "lasso", classe)
        non_nuls = (chemin_lasso.abs() > lineaires.SEUIL_ZERO).sum(axis=1)
        assert non_nuls.iloc[-1] == 0 and non_nuls.iloc[0] > non_nuls.iloc[-1], non_nuls.tolist()
        chemin_ridge = lineaires.chemin_regularisation(r, "ridge", classe)
        assert (chemin_ridge.abs() > lineaires.SEUIL_ZERO).all().all()
        assert lineaires.chemin_regularisation(r, "lasso", classe) is chemin_lasso   # gardé en mémoire

        nom = modele_par_cle(r, "lasso")["nom"]
        phrase = lineaires.phrase_interpretation(tableau[nom], nom, cible, tache, classe)
        gardes = int((tableau[nom].abs() > lineaires.SEUIL_ZERO).sum())
        assert f"a gardé {gardes} colonne(s) sur {len(tableau)}" in phrase, phrase
        print(f"   ✔ {fichier} ({tache}) : meilleur alpha = max de la courbe pour les 3 modèles ; "
              f"coefficients recalculés ; Lasso : {non_nuls.iloc[0]} → 0 coefficients non nuls le long du chemin, "
              f"Ridge : aucun zéro")
        print(f"     « {phrase} »")


# ---------------------------------------------------------------------------
# 3) Cas particuliers
# ---------------------------------------------------------------------------

def verifier_cas_particuliers():
    print("3) Colonnes très corrélées, dataset minuscule, une seule colonne")
    hasard = np.random.default_rng(1)
    n = 400
    x1 = hasard.normal(size=n)
    df = pd.DataFrame({"x1": x1, "x1 bis": x1 + hasard.normal(scale=0.05, size=n), "x3": hasard.normal(size=n)})
    df["y"] = 4 * df["x1"] + 2 * df["x3"] + hasard.normal(scale=0.5, size=n)

    # Très corrélées : Lasso garde l'une des deux et met l'autre EXACTEMENT à zéro ;
    # Ridge, quand alpha grandit, partage le poids entre elles (coefficients presque égaux)
    r = entrainer_et_comparer(df, "y", ["x1", "x1 bis", "x3"], "regression", choix_modeles=LINEAIRES)
    lasso = lineaires.tableau_coefficients(r)["Lasso (pénalité L1)"]
    assert min(abs(lasso["x1"]), abs(lasso["x1 bis"])) == 0 and max(abs(lasso["x1"]), abs(lasso["x1 bis"])) > 3
    ridge = lineaires.chemin_regularisation(r, "ridge").loc[10.0]
    assert abs(ridge["x1"] - ridge["x1 bis"]) < 0.2 * abs(ridge["x1"]), ridge
    demo = lineaires.preparer_demo(df, "y", ["x1", "x1 bis", "x3"], "regression")
    assert demo["correlees"] == [("x1", "x1 bis")]
    _, _, rapide = descendre(demo, 0.1, 100)
    resultat, reference, longue = descendre(demo, 0.3, 5000)
    predictions = demo["X"] @ resultat["w"] + resultat["b"]
    assert longue["niveau"] in ("ok", "oscille") and rapide["niveau"] == "lent", (rapide, longue)
    assert np.allclose(predictions, demo["X"] @ reference["w"] + reference["b"], atol=1e-2)
    print(f"   ✔ corrélées (r > 0,95) : Lasso {lasso['x1']:.2f} / {lasso['x1 bis']:.2f} (l'une à zéro), Ridge à "
          f"alpha = 10 : {ridge['x1']:.2f} / {ridge['x1 bis']:.2f} (poids partagé) ; paire signalée ; "
          "descente « lente » en 100 pas, arrivée en 5 000 pas")

    # Dataset minuscule (le minimum : 30 lignes), en régression et en classification
    petit = df.head(30).assign(classe=lambda d: np.where(d["y"] > d["y"].median(), "Haut", "Bas"))
    for cible, tache in [("y", "regression"), ("classe", "classification")]:
        r = entrainer_et_comparer(petit, cible, ["x1", "x3"], tache, choix_modeles=LINEAIRES)
        assert len(r["modeles"]) == 5, [a for a in r["alertes"]]
        classe = lineaires.classe_suivie_par_defaut(r)
        lineaires.tableau_coefficients(r, classe)
        lineaires.chemin_regularisation(r, "elasticnet", classe)
        demo = lineaires.preparer_demo(petit, cible, ["x1", "x3"], tache, classe)
        assert np.isfinite(descendre(demo, 0.1, 200)[0]["erreurs"]).all()
    print("   ✔ 30 lignes : les 3 modèles régularisés, le tableau, le chemin et la descente fonctionnent "
          "(régression et classification)")

    # Une seule colonne explicative
    r = entrainer_et_comparer(df, "y", ["x3"], "regression", choix_modeles=LINEAIRES)
    tableau = lineaires.tableau_coefficients(r)
    phrase = lineaires.phrase_interpretation(tableau["Lasso (pénalité L1)"], "Lasso", "y", "regression")
    assert len(tableau) == 1 and "a gardé 1 colonne(s) sur 1 : « x3 »" in phrase, phrase
    resultat, reference, diagnostic = descendre(lineaires.preparer_demo(df, "y", ["x3"], "regression"), 0.1, 300)
    assert diagnostic["niveau"] == "ok" and np.isclose(resultat["w"][0], reference["w"][0], atol=1e-4)
    print(f"   ✔ une seule colonne : 1 coefficient, « {phrase[:60]}… », descente = scikit-learn")

    # Colonne constante dans la démonstration : retirée, pas de division par zéro
    demo = lineaires.preparer_demo(df.assign(constante=5.0), "y", ["x3", "constante"], "regression")
    assert demo["constantes"] == ["constante"] and demo["noms"] == ["x3"]
    print("   ✔ colonne constante : retirée de la démonstration (pas de division par zéro)")


# ---------------------------------------------------------------------------
# 4) Alertes
# ---------------------------------------------------------------------------

def verifier_alertes():
    print("4) Alertes de la descente")
    ventes = preparer(RACINE / "data" / "ventes.csv")
    cible = "Chiffre d'affaires (€)"
    demo = lineaires.preparer_demo(ventes, cible, colonnes_nombres(ventes, cible), "regression")
    resultat, _, diverge = descendre(demo, 5.0, 300)
    assert diverge["niveau"] == "diverge" and len(resultat["erreurs"]) < 301   # arrêtée dès que l'erreur explose
    _, _, lent = descendre(demo, 0.0001, 300)
    assert lent["niveau"] == "lent"
    print(f"   ✔ taux 5 : « {diverge['message'][:70]}… » (arrêtée après {len(resultat['erreurs']) - 1} pas)")
    print(f"   ✔ taux 0,0001 : « {lent['message'][:80]}… »")


# ---------------------------------------------------------------------------
# 5) Interface
# ---------------------------------------------------------------------------

def verifier_equations():
    """L'équation affichée (b + w1 × x1 + …) doit redonner EXACTEMENT les prédictions du modèle."""
    print("5) Équations w1, w2… (régression) et schémas simple / polynomial")
    for fichier, cible in [("ventes.csv", "Chiffre d'affaires (€)"), ("etudiants.csv", "Heures d'étude / semaine")]:
        df = preparer(RACINE / "data" / fichier)
        r = entrainer_et_comparer(df, cible, colonnes_par_defaut(df, cible), "regression",
                                  choix_modeles=LINEAIRES + ["polynomiale"])
        X = r["X_test"]
        for cle in lineaires.MODELES_A_EQUATION:
            equation = lineaires.equation_du_modele(r, cle)
            pipeline = modele_par_cle(r, cle)["pipeline"]
            preparation = pipeline.named_steps["preparation"]
            # Valeur de chaque terme, recalculée ici : nombres bruts (unité d'origine) ou centrés-réduits,
            # catégories 0/1, carrés et produits pour la polynomiale
            etapes = preparation.named_transformers_["nombres"].named_steps
            nombres = list(etapes["imputation"].feature_names_in_)
            imputation = dict(zip(nombres, etapes["imputation"].statistics_))
            echelle = etapes["echelle"]
            brut = X[nombres].astype(float).fillna(imputation)
            z = (brut - echelle.mean_) / echelle.scale_
            categories = pd.DataFrame(preparation.transform(X), columns=preparation.get_feature_names_out(), index=X.index)
            if "dates" in preparation.named_transformers_:   # (dans tous les modèles, polynomiale comprise)
                # Dates → année, mois, jour de la semaine, AVANT la mise à l'échelle (unité d'origine)
                dates = preparation.named_transformers_["dates"]
                colonnes_dates = next(c for g, _, c in preparation.transformers_ if g == "dates")
                avant_echelle = dates[:-1].transform(X[colonnes_dates])
                for numero, nom in enumerate(dates.get_feature_names_out()):
                    categories[nom] = avant_echelle[:, numero]
            valeurs = {}
            for terme in equation["termes"]["Terme"]:
                if terme in nombres:
                    valeurs[terme] = brut[terme] if equation["unite_origine"] else z[terme]
                elif " × " in terme or terme.endswith("²"):
                    morceaux = terme.split(" × ")
                    produit = np.ones(len(X))
                    for m in morceaux:
                        produit = produit * (z[m[:-1]] ** 2 if m.endswith("²") and m[:-1] in nombres else z[m])
                    valeurs[terme] = produit
                else:
                    valeurs[terme] = categories[terme]
            prediction = equation["constante"] + sum(w * valeurs[t] for t, w in zip(equation["termes"]["Terme"],
                                                                                   equation["termes"]["Valeur"]))
            ecart = float(np.max(np.abs(prediction.to_numpy() - pipeline.predict(X))))
            assert ecart < 1e-6 * max(1, float(np.abs(r["y_test"]).max())), (fichier, cle, ecart)
            assert list(equation["termes"]["Poids"][:2]) == ["w1", "w2"]
        nb = len(lineaires.equation_du_modele(r, "polynomiale")["termes"])
        print(f"   ✔ {fichier} / {cible} : linéaire, Ridge, Lasso, ElasticNet (poids en unité d'origine) et "
              f"polynomiale ({nb} termes : carrés et produits) redonnent les prédictions du modèle (écart < 1e-6)")

    # Schéma : la droite et la courbe, comparées à des moindres carrés écrits ici (matrice 1, x, x², …)
    df = preparer(RACINE / "data" / "ventes.csv")
    for degre in (1, 2, 4):
        a = lineaires.ajustement_une_colonne(df, "Quantité", "Chiffre d'affaires (€)", degre)
        paires = df[["Quantité", "Chiffre d'affaires (€)"]].dropna()
        x, y = paires["Quantité"].to_numpy(float), paires["Chiffre d'affaires (€)"].to_numpy(float)
        matrice = np.column_stack([x ** k for k in range(degre + 1)])
        attendus = np.linalg.lstsq(matrice, y, rcond=None)[0]
        assert np.allclose(a["coefficients"], attendus, rtol=1e-6, atol=1e-6), (degre, a["coefficients"], attendus)
        residus = y - matrice @ attendus
        assert abs(a["r2"] - (1 - residus @ residus / ((y - y.mean()) @ (y - y.mean())))) < 1e-9
    assert lineaires.ajustement_une_colonne(pd.DataFrame({"x": [1, 2] * 10, "y": range(20)}), "x", "y", 2) is None
    assert lineaires.texte_polynome({"coefficients": [1.5, -2.0, 0.25]}, "x", "y") == "y ≈ 1,5 − 2 × x + 0,25 × x²"
    print("   ✔ schémas : droite (degré 1) et courbes (degrés 2 et 4) égales aux moindres carrés calculés à la main, "
          "R² recalculé ; trop peu de valeurs différentes → pas de courbe")


def verifier_interface():
    print("6) Interface : onglet « Équations et schémas »")
    df = preparer(RACINE / "data" / "ventes.csv")
    app = lancer_app(df, "ventes.csv")
    app.switch_page("vues/machine_learning.py").run()
    choisir(app, "Colonne à prédire", "Chiffre d'affaires (€)")
    widget(app.button, "Entraîner les modèles").click().run()
    assert not app.exception, app.exception
    libelles = [t.label for t in app.tabs]
    assert any(l.endswith("Équations et schémas") for l in libelles)
    assert not any(l.endswith(("Modèles linéaires avancés", "Surface 3D")) for l in libelles)
    equations = [m.value for m in app.markdown if "prédit =" in m.value]
    assert len(equations) == 5, equations                     # linéaire, polynomiale, Ridge, Lasso, ElasticNet
    assert any("Régression simple (droite)" in m.value for m in app.markdown)
    widget(app.slider, "Degré du polynôme").set_value(3).run()
    assert any("Régression polynomiale (degré 3)" in m.value for m in app.markdown)
    widget(app.selectbox, "Modèle").set_value("polynomiale").run()
    assert not app.exception
    print(f"   ✔ ventes.csv : 5 équations affichées, onglets « Modèles linéaires avancés » et « Surface 3D » retirés, "
          f"degré 3, schéma de la régression multiple ({len(app.get('plotly_chart'))} graphiques)")

    app = lancer_app(preparer(RACINE / "data" / "etudiants.csv"), "etudiants.csv")
    app.switch_page("vues/machine_learning.py").run()
    choisir(app, "Colonne à prédire", "Admis")
    widget(app.button, "Entraîner les modèles").click().run()
    assert not app.exception and any("affichées en régression" in i.value for i in app.info)
    print("   ✔ etudiants.csv / Admis (classification) : message, pas d'équation")


# ---------------------------------------------------------------------------
# 6) Gros fichier
# ---------------------------------------------------------------------------

def verifier_gros_fichier():
    print("7) Gros fichier (50 000 lignes)")
    df = preparer(RACINE / "data" / "ventes.csv")
    gros = pd.concat([df] * (50_000 // len(df) + 1)).head(50_000).reset_index(drop=True)
    for cible, tache in [("Canal", "classification"), ("Chiffre d'affaires (€)", "regression")]:
        debut = time.perf_counter()
        r = entrainer_et_comparer(gros, cible, colonnes_par_defaut(gros, cible), tache, choix_modeles=LINEAIRES)
        lineaires.chemin_regularisation(r, "lasso", lineaires.classe_suivie_par_defaut(r))
        duree = time.perf_counter() - debut
        assert len(r["modeles"]) == 5 and duree < ml.BUDGET_SECONDES, duree
        print(f"   ✔ {cible} ({tache}) : 4 modèles linéaires + chemin de Lasso en {duree:.0f} s "
              + ("(logistique L1 / ElasticNet sur un échantillon de 5 000 lignes)" if tache == "classification" else ""))


if __name__ == "__main__":
    verifier_descente()
    verifier_regularisation()
    verifier_cas_particuliers()
    verifier_alertes()
    verifier_equations()
    verifier_interface()
    verifier_gros_fichier()
    print("\nToutes les vérifications des modèles linéaires sont passées ✅")
