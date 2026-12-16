"""
Vérifications de la simulation « Et si ? » (Phase 3, bloc C).

Lancement (depuis la racine du projet) :  python tests/verifier_simulation.py

Fichiers testés :
- etudiants.csv, cible « Admis » (Oui / Non). Dans le générateur : Admis = Oui si Moyenne ≥ 10,
  et la Moyenne vient des notes -> la probabilité « Oui » doit monter avec les notes.
- ingenierie.xlsx (les machines), cible « Panne » (0 / 1). Dans le générateur, le risque de panne
  monte avec la vibration, la température et l'usure -> la probabilité « 1 » doit monter avec la vibration.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd

from modules import simulation
from modules.graphiques import graphique_effet_variable
from modules.ml import detecter_fuites, detecter_tache, entrainer_et_comparer, predire_un_cas
from verifier_etape3_4 import lancer_app, preparer, widget
from verifier_etape5 import colonnes_par_defaut


def colonnes_sans_fuite(df, cible):
    """Colonnes cochées par défaut, sans celles qui donnent directement la réponse (« Moyenne » pour « Admis »)."""
    colonnes = colonnes_par_defaut(df, cible)
    fuites = {f["colonne"] for f in detecter_fuites(df, cible, colonnes, detecter_tache(df[cible])[0])}
    return [c for c in colonnes if c not in fuites]


def entrainer(fichier, cible):
    df = preparer(RACINE / "data" / fichier)
    tache = detecter_tache(df[cible])[0]
    return df, entrainer_et_comparer(df, cible, colonnes_sans_fuite(df, cible), tache)


def correlation_rang(x, y) -> float:
    """Corrélation de Spearman : +1 = la courbe monte toujours, -1 = elle descend toujours."""
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


# ---------------------------------------------------------------------------
# 1) Logique pure (modules/simulation.py)
# ---------------------------------------------------------------------------

def verifier_logique(fichier, cible, classe_attendue, variable, sens_attendu, contexte):
    df, resultats = entrainer(fichier, cible)
    cle = resultats["meilleur"]
    champs = simulation.champs_simulation(df, resultats)
    depart = simulation.cas_de_depart(champs)
    classe = simulation.classe_suivie_par_defaut(resultats)
    assert classe == classe_attendue, classe
    print(f"   {fichier} / « {cible} » — colonnes : {', '.join(resultats['colonnes'])}")

    # Le cas de départ est bien typique, et chaque valeur est dans les bornes de son curseur
    for champ in champs:
        valeur = depart[champ["colonne"]]
        if champ["role"] == "nombre":
            serie = pd.to_numeric(df[champ["colonne"]], errors="coerce")
            assert abs(valeur - serie.median()) <= champ["pas"] / 2 + 1e-9, champ
            assert champ["min"] <= serie.min() and serie.max() <= champ["max"], champ
            assert champ["min"] <= valeur <= champ["max"]
        elif champ["role"] == "categorie":
            assert valeur == df[champ["colonne"]].astype(str).value_counts().index[0]
    print("   ✔ cas de départ = médianes / valeurs les plus fréquentes, dans les bornes des curseurs")

    # Sans modification : même prédiction, écart nul, aucune modification listée
    identique = simulation.comparer(resultats, cle, depart, dict(depart), classe)
    assert identique["ecart"] == 0 and simulation.modifications(depart, dict(depart)) == []

    # Les prédictions sont celles du modèle (même résultat que le formulaire « Prédire un cas »)
    attendu = predire_un_cas(resultats, cle, depart)
    assert str(identique["prediction"]) == str(attendu["prediction"])
    assert np.isclose(identique["valeur"], attendu["probabilites"][classe], atol=0.06)
    print(f"   ✔ cas de départ : « {cible} » prédit = {identique['prediction']}, "
          f"P(« {classe} ») = {identique['valeur']:.1f} % (identique à « Prédire un cas »)")

    # Courbe d'effet : toute la plage observée, et le sens attendu.
    # contexte : valeurs changées avant (un élève typique a 14,6 en informatique : il est admis
    # quelle que soit sa note de maths, la courbe serait plate ; avec 9 en informatique, les maths comptent).
    base = depart | contexte
    effet = simulation.effet_variable(resultats, cle, df, base, variable, classe)
    serie = pd.to_numeric(df[variable], errors="coerce")
    assert effet["valeur testée"].iloc[0] == serie.min() and effet["valeur testée"].iloc[-1] == serie.max()
    assert effet["valeur"].between(0, 100).all()
    sens = correlation_rang(effet["valeur testée"], effet["valeur"])
    assert sens * sens_attendu > 0.5, sens
    bas, haut = effet["valeur"].iloc[0], effet["valeur"].iloc[-1]
    print(f"   ✔ {contexte or 'cas de départ'}, « {variable} » de {serie.min():g} à {serie.max():g} ({len(effet)} points) : "
          f"P(« {classe} ») passe de {bas:.1f} % à {haut:.1f} % (sens attendu, corrélation de rang {sens:+.2f})")

    # Un changement d'une seule valeur : l'écart et la liste des modifications sont justes
    actuel = base | {variable: float(serie.max())}
    changement = simulation.comparer(resultats, cle, depart, actuel, classe)
    assert np.isclose(changement["valeur"], effet["valeur"].iloc[-1])
    assert np.isclose(changement["ecart"], changement["valeur"] - changement["valeur_depart"])
    assert [c for c, _, _ in simulation.modifications(depart, actuel)] == [c for c in depart if c in actuel
                                                                          and c in (set(contexte) | {variable})]
    print(f"   ✔ « {variable} » au maximum : écart {changement['ecart']:+.1f} pts par rapport au départ")

    # Toutes les variables : graphique possible (nombres, dates, catégories)
    for colonne, role in resultats["roles"].items():
        effet = simulation.effet_variable(resultats, cle, df, depart, colonne, classe)
        assert len(effet) >= 2 and effet["valeur"].notna().all(), colonne
        if role == "categorie":
            assert set(effet["valeur testée"]) == set(df[colonne].dropna().astype(str).unique())
        graphique_effet_variable(effet, colonne, role, "P", (depart[colonne], 50), (depart[colonne], 50), True)
    print(f"   ✔ courbe d'effet calculée et dessinée pour les {len(resultats['roles'])} variables "
          f"({', '.join(sorted(set(resultats['roles'].values())))})")
    return df, resultats


def verifier_regression():
    df = preparer(RACINE / "data" / "ingenierie.xlsx")
    cible = "Consommation (kWh)"
    resultats = entrainer_et_comparer(df, cible, colonnes_sans_fuite(df, cible), "regression")
    champs = simulation.champs_simulation(df, resultats)
    depart = simulation.cas_de_depart(champs)
    effet = simulation.effet_variable(resultats, resultats["meilleur"], df, depart, "Température (°C)", None)
    sens = correlation_rang(effet["valeur testée"], effet["valeur"])
    assert sens > 0.5, sens  # Consommation = 0,8 × température + ... dans le générateur
    print(f"   ✔ régression (« {cible} ») : la prédiction monte avec la température "
          f"({effet['valeur'].iloc[0]:.1f} → {effet['valeur'].iloc[-1]:.1f} kWh)")


def verifier_details():
    assert simulation.pas_curseur(0, 15, False) == 0.1
    assert simulation.pas_curseur(0, 2, False) == 0.01
    assert simulation.pas_curseur(100, 20000, True) == 1
    assert simulation.arrondir(14.437, 0.1) == 14.4
    grille = simulation.grille_valeurs(pd.DataFrame({"âge": [18, 19, 25, 30]}), "âge", "nombre")
    assert grille == sorted(set(grille)) and all(v % 1 == 0 for v in grille) and grille[0] == 18 and grille[-1] == 30
    print("   ✔ pas des curseurs (0,1 ; 0,01 ; 1), arrondis, grille d'entiers sans doublons")


# ---------------------------------------------------------------------------
# 2) Interface (AppTest)
# ---------------------------------------------------------------------------

def metrique(app, debut_libelle):
    return next(m for m in app.metric if m.label.startswith(debut_libelle))


def entrainer_dans_l_app(df, cible, colonnes):
    app = lancer_app(df, "test")
    app.switch_page("vues/machine_learning.py").run()
    widget(app.selectbox, "Colonne à prédire").set_value(cible).run()
    widget(app.multiselect, "Colonnes explicatives").set_value(colonnes).run()
    widget(app.button, "Entraîner les modèles").click().run()
    assert not app.exception, app.exception
    return app


def verifier_interface(fichier, cible, classe, variable, contexte):
    df = preparer(RACINE / "data" / fichier)
    app = entrainer_dans_l_app(df, cible, colonnes_sans_fuite(df, cible))
    assert any(t.label == ":material/tune: Et si ?" for t in app.tabs)

    probabilite = metrique(app, f"Probabilité « {classe} »")
    assert probabilite.delta.startswith("0 pts") or "0 pts" in probabilite.delta, probabilite.delta
    assert any("Aucune valeur modifiée" in c.value for c in app.caption)
    depart = probabilite.value

    # On change le contexte, puis on fait passer la variable du minimum au maximum
    for colonne, valeur in contexte.items():
        widget(app.slider, colonne).set_value(valeur).run()
    curseur = widget(app.slider, variable)
    curseur.set_value(curseur.min).run()
    bas = metrique(app, f"Probabilité « {classe} »")
    widget(app.slider, variable).set_value(curseur.max).run()
    assert not app.exception
    haut = metrique(app, f"Probabilité « {classe} »")

    def pourcent(texte):
        return float(texte.replace(" %", "").replace(",", "."))
    assert pourcent(haut.value) > pourcent(bas.value), (bas.value, haut.value)
    assert "par rapport au départ" in haut.delta
    modifie = next(c.value for c in app.caption if c.value.startswith("Modifié : "))
    assert f"« {variable} »" in modifie and all(f"« {c} »" in modifie for c in contexte)
    assert app.get("plotly_chart"), "graphique d'effet absent"
    print(f"   ✔ {fichier} : {contexte or ''} « {variable} » du min au max → P(« {classe} ») {bas.value} → "
          f"{haut.value} ; affiché : « {haut.delta} »")

    # Variable du graphique : par défaut la plus importante ; on peut en choisir une autre
    choix = widget(app.selectbox, "Variable à faire varier")
    assert choix.value == app.session_state["ml_resultats"]["importances"]["Colonne"].iloc[0]
    for autre in choix.options:
        widget(app.selectbox, "Variable à faire varier").set_value(autre).run()
        assert not app.exception, autre
    print(f"   ✔ graphique d'effet affiché pour chacune des {len(choix.options)} variables "
          f"(par défaut : « {choix.value} », la plus importante)")

    # Retour au cas de départ
    widget(app.button, "Revenir au cas de départ").click().run()
    assert metrique(app, f"Probabilité « {classe} »").value == depart
    assert any("Aucune valeur modifiée" in c.value for c in app.caption)
    print("   ✔ « Revenir au cas de départ » remet tous les curseurs à leur valeur typique")

    # Un nouvel entraînement remet la simulation à zéro
    widget(app.slider, variable).set_value(widget(app.slider, variable).max).run()
    widget(app.button, "Entraîner les modèles").click().run()
    assert any("Aucune valeur modifiée" in c.value for c in app.caption) and not app.exception
    print("   ✔ nouvel entraînement : la simulation repart du cas de départ")
    return app


def verifier_avertissement():
    # Modèle sans vraie information : la cible est tirée au hasard -> verdict « peu fiable »
    df = preparer(RACINE / "data" / "etudiants.csv")
    df["Tirage"] = np.random.default_rng(0).choice(["A", "B"], len(df))
    app = entrainer_dans_l_app(df, "Tirage", ["Âge", "Heures d'étude / semaine", "Taux de présence (%)"])
    assert app.session_state["ml_resultats"]["verdict"]["niveau"] == "peu fiable"
    assert any(e.value.startswith("**Attention : modèle peu fiable.**") for e in app.error)
    print("   ✔ cible tirée au hasard : avertissement rouge « modèle peu fiable » dans l'onglet Et si ?")

    # Le modèle choisi compte : la référence naïve est toujours « peu fiable », même si le meilleur est fiable
    df = preparer(RACINE / "data" / "ingenierie.xlsx")
    app = entrainer_dans_l_app(df, "Consommation (kWh)", colonnes_sans_fuite(df, "Consommation (kWh)"))
    assert not any(e.value.startswith("**Attention : modèle peu fiable.**") for e in app.error)
    widget(app.selectbox, "Modèle à examiner et à utiliser pour prédire").set_value("reference").run()
    assert any(e.value.startswith("**Attention : modèle peu fiable.**") for e in app.error)
    metrique_regression = metrique(app, "« Consommation (kWh) » prédit")
    print(f"   ✔ régression fiable : pas d'avertissement ; avec la référence naïve : avertissement affiché "
          f"(prédiction constante {metrique_regression.value})")


if __name__ == "__main__":
    print("1) Logique de la simulation")
    verifier_details()
    verifier_logique("etudiants.csv", "Admis", "Oui", "Note maths", +1, {"Note informatique": 9.0})
    verifier_logique("ingenierie.xlsx", "Panne", "1", "Vibration (mm/s)", +1, {})
    verifier_regression()
    print("2) Interface : onglet « Et si ? »")
    verifier_interface("etudiants.csv", "Admis", "Oui", "Note maths", {"Note informatique": 9.0})
    verifier_interface("ingenierie.xlsx", "Panne", "1", "Vibration (mm/s)", {})
    verifier_avertissement()
    print("\nToutes les vérifications de la simulation sont passées ✅")
