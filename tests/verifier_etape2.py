"""
Vérifications de l'étape 2 : pages Qualité et Préparation.

Lancement (depuis la racine du projet) :  python tests/verifier_etape2.py

Les chiffres (doublons, manquants, moyennes, quartiles...) sont recalculés
SANS pandas, avec les modules standards de Python (csv, openpyxl, statistics),
pour vérifier les résultats de l'application par un calcul indépendant.
"""

import csv
import io
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np
import openpyxl
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.chargement import charger_fichier, detecter_encodage, detecter_separateur
from modules.export import vers_csv, vers_excel
from modules.preparation import (
    ErreurPreparation, apercu_effet, appliquer_etape, effet_nul, methodes_manquants_possibles, rejouer, types_possibles,
)
from modules.qualite import (
    bornes_iqr, calculer_score, detecter_problemes, est_numerique, est_texte, nb_espaces_superflus,
    resumer_colonnes, variantes_texte,
)


FICHIERS = sorted(f for f in (RACINE / "data").iterdir() if f.suffix in (".csv", ".xlsx"))
compteur = Counter()  # nombre de vérifications réussies, par catégorie


def ok(categorie: str):
    compteur[categorie] += 1


# ---------------------------------------------------------------------------
# Lecture indépendante des fichiers (sans pandas)
# ---------------------------------------------------------------------------

def lire_brut(chemin: Path) -> tuple[list[str], list[tuple]]:
    """Renvoie (en-têtes, lignes) ; une cellule vide vaut None."""
    if chemin.suffix == ".xlsx":
        feuille = openpyxl.load_workbook(chemin, read_only=True).active
        lignes = [tuple(ligne) for ligne in feuille.iter_rows(values_only=True)]
    else:
        contenu = chemin.read_bytes()
        texte = contenu.decode(detecter_encodage(contenu))
        lignes = [tuple(c if c != "" else None for c in ligne)
                  for ligne in csv.reader(io.StringIO(texte), delimiter=detecter_separateur(texte))]
    return list(lignes[0]), lignes[1:]


def nombres(valeurs) -> list[float]:
    """Valeurs non vides converties en nombres."""
    return [float(v) for v in valeurs if v is not None and not (isinstance(v, float) and np.isnan(v))]


# ---------------------------------------------------------------------------
# 1) Chiffres de la page Qualité
# ---------------------------------------------------------------------------

def verifier_chiffres_qualite():
    print("1) Chiffres de la page Qualité comparés à un calcul indépendant")
    for chemin in FICHIERS:
        df, _ = charger_fichier(chemin.name, chemin.read_bytes())
        entetes, lignes = lire_brut(chemin)
        problemes = detecter_problemes(df)
        score = calculer_score(df, problemes)
        resume = resumer_colonnes(df).set_index("Colonne")

        # Doublons : nombre de lignes - nombre de lignes distinctes
        doublons_brut = len(lignes) - len(set(lignes))
        assert score["nb_doublons"] == doublons_brut, (chemin.name, score["nb_doublons"], doublons_brut)
        ok("qualité")

        # Manquants : total et par colonne
        vides_brut = sum(cellule is None for ligne in lignes for cellule in ligne)
        assert score["nb_vides"] == vides_brut, (chemin.name, score["nb_vides"], vides_brut)
        for numero, nom in enumerate(entetes):
            vides_colonne = sum(ligne[numero] is None for ligne in lignes)
            assert resume.loc[nom, "Manquants"] == vides_colonne, (chemin.name, nom)
            ok("qualité")

        # Score = moyenne des 3 notes
        attendu = round(((1 - vides_brut / (len(lignes) * len(entetes)))
                         + (1 - doublons_brut / len(lignes))
                         + (1 - score["nb_colonnes_anomalie"] / len(entetes))) * 100 / 3)
        assert score["score"] == attendu
        ok("qualité")

        # Aberrantes : quartiles recalculés avec le module statistics
        for nom in df.columns:
            if bornes_iqr(df[nom]) is None:
                continue
            valeurs = nombres(df[nom])
            q1, _, q3 = statistics.quantiles(valeurs, n=4, method="inclusive")
            bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            attendues = sum(v < bas or v > haut for v in valeurs)
            assert resume.loc[nom, "Aberrantes"] == attendues, (chemin.name, nom)
            ok("qualité")

        print(f"   ✔ {chemin.name}: {doublons_brut} doublons, {vides_brut} vides, score {score['score']}/100, "
              f"{len(problemes)} problèmes ({', '.join(sorted({p['type'] for p in problemes}))})")


def verifier_cas_limites_qualite():
    print("2) Cas limites de la page Qualité")
    propre = pd.DataFrame({"Ville": ["Oran", "Alger", "Tlemcen"], "Valeur": [1, 2, 3]})
    problemes = detecter_problemes(propre)
    assert problemes == [] and calculer_score(propre, problemes)["score"] == 100
    print("   ✔ dataset sans problème : aucun problème, score 100")

    exemple = pd.DataFrame({"Ville": ["Oran", "oran ", "ORAN", "Alger", " Alger"],
                            "Vide": [None] * 5, "Fixe": ["A"] * 5, "Nb": ["1,5", "2", "3", "4", "5"]})
    types = {(p["colonne"], p["type"]) for p in detecter_problemes(exemple)}
    assert ("Ville", "Textes incohérents") in types
    assert ("Vide", "Colonne vide") in types
    assert ("Fixe", "Colonne constante") in types
    assert ("Nb", "Nombres écrits en texte") in types
    assert sorted(map(sorted, variantes_texte(exemple["Ville"]))) == [[" Alger", "Alger"], ["ORAN", "Oran", "oran "]]
    print("   ✔ « Oran » / « oran  » / « ORAN », colonne vide, constante, nombres en texte : détectés")

    une_ligne = pd.DataFrame({"a": [1.0], "b": [None]})
    calculer_score(une_ligne, detecter_problemes(une_ligne))
    resumer_colonnes(une_ligne)
    print("   ✔ dataset d'une seule ligne : pas de plantage")


# ---------------------------------------------------------------------------
# 3) Chaque opération de préparation, sur chaque fichier
# ---------------------------------------------------------------------------

def verifier_operations(chemin: Path):
    df, _ = charger_fichier(chemin.name, chemin.read_bytes())
    copie_originale = df.copy()

    # --- Doublons
    attendus = len(df) - len(set(map(tuple, df.astype(str).values)))
    apres = appliquer_etape(df, {"action": "supprimer_doublons"})
    assert len(apres) == len(df) - attendus and apres.duplicated().sum() == 0
    assert apercu_effet(df, {"action": "supprimer_doublons"})["lignes_supprimees"] == attendus
    ok("doublons")

    # --- Valeurs manquantes : toutes les méthodes possibles, sur chaque colonne concernée
    for colonne in [c for c in df.columns if df[c].isna().any()]:
        serie = df[colonne]
        nb_vides = int(serie.isna().sum())
        remplies = serie.dropna().tolist()
        for methode in methodes_manquants_possibles(serie):
            etape = {"action": "valeurs_manquantes", "colonne": colonne, "methode": methode}
            if methode == "valeur":
                etape["valeur"] = "0" if est_numerique(serie) else "Inconnu"
            apres = appliquer_etape(df, etape)
            apercu = apercu_effet(df, etape)
            assert apres[colonne].isna().sum() == 0
            if methode == "supprimer":
                assert len(apres) == len(df) - nb_vides and apercu["lignes_supprimees"] == nb_vides
            else:
                attendu = {"moyenne": lambda: statistics.fmean(nombres(remplies)),
                           "mediane": lambda: statistics.median(nombres(remplies)),
                           # En cas d'égalité, la plus petite valeur (ou la 1re par ordre alphabétique)
                           "plus_frequente": lambda: min(v for v, n in Counter(remplies).items()
                                                         if n == max(Counter(remplies).values())),
                           "valeur": lambda: 0.0 if est_numerique(serie) else "Inconnu"}[methode]()
                valeurs_mises = apres.loc[serie.isna(), colonne]
                if isinstance(attendu, float):
                    assert np.allclose(valeurs_mises.astype(float), attendu), (colonne, methode)
                else:
                    assert (valeurs_mises == attendu).all(), (colonne, methode)
                assert apres.loc[serie.notna(), colonne].equals(serie.dropna())  # le reste est intact
                assert apercu["cellules_modifiees"] == nb_vides and apercu["lignes_supprimees"] == 0
            ok("manquants")
        # Pas de moyenne sur du texte : refus clair
        if not est_numerique(serie):
            try:
                appliquer_etape(df, {"action": "valeurs_manquantes", "colonne": colonne, "methode": "moyenne"})
                raise AssertionError("moyenne acceptée sur du texte")
            except ErreurPreparation:
                ok("manquants")

    # --- Harmoniser les textes
    for colonne in [c for c in df.columns if est_texte(df[c])]:
        for casse in ["plus_frequente", "minuscules", "majuscules", "titre"]:
            apres = appliquer_etape(df, {"action": "harmoniser_texte", "colonne": colonne, "casse": casse})
            assert variantes_texte(apres[colonne]) == [] and nb_espaces_superflus(apres[colonne]) == 0
            # Seuls les espaces et la casse ont changé
            avant_norm = df[colonne].dropna().astype(str).str.split().str.join(" ").str.lower()
            apres_norm = apres[colonne].dropna().astype(str).str.lower()
            assert (avant_norm.tolist() == apres_norm.tolist()), (colonne, casse)
            assert apres[colonne].isna().sum() == df[colonne].isna().sum()
            ok("textes")

    # --- Valeurs aberrantes
    for colonne in [c for c in df.columns if bornes_iqr(df[c]) is not None]:
        valeurs = nombres(df[colonne])
        q1, _, q3 = statistics.quantiles(valeurs, n=4, method="inclusive")
        bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        nb_aberrantes = sum(v < bas or v > haut for v in valeurs)

        apres = appliquer_etape(df, {"action": "valeurs_aberrantes", "colonne": colonne, "methode": "supprimer"})
        assert len(apres) == len(df) - nb_aberrantes, colonne
        apres = appliquer_etape(df, {"action": "valeurs_aberrantes", "colonne": colonne, "methode": "plafonner"})
        assert len(apres) == len(df)
        assert apres[colonne].min() >= bas - 1e-9 and apres[colonne].max() <= haut + 1e-9
        assert apercu_effet(df, {"action": "valeurs_aberrantes", "colonne": colonne,
                                 "methode": "plafonner"})["cellules_modifiees"] == nb_aberrantes
        if pd.api.types.is_integer_dtype(df[colonne]):
            assert pd.api.types.is_integer_dtype(apres[colonne]), f"{colonne} n'est plus entière"
        ok("aberrantes")

    # --- Changer le type : toutes les conversions proposées, sur chaque colonne
    for colonne in df.columns:
        for nouveau_type in types_possibles(df[colonne]):
            etape = {"action": "changer_type", "colonne": colonne, "nouveau_type": nouveau_type}
            apres = appliquer_etape(df, etape)
            apercu = apercu_effet(df, etape)
            nouveaux_vides = int(apres[colonne].isna().sum() - df[colonne].isna().sum())
            assert apercu["cellules_videes"] == nouveaux_vides
            if nouveau_type in ("nombre", "entier"):
                assert est_numerique(apres[colonne])
            elif nouveau_type == "date":
                assert pd.api.types.is_datetime64_any_dtype(apres[colonne])
            ok("types")

    # --- Renommer et supprimer une colonne
    premiere, seconde = df.columns[0], df.columns[1]
    apres = appliquer_etape(df, {"action": "renommer", "colonne": premiere, "nouveau_nom": "Nouveau nom"})
    assert "Nouveau nom" in apres.columns and premiere not in apres.columns
    assert apres["Nouveau nom"].equals(df[premiere])
    apercu = apercu_effet(df, {"action": "renommer", "colonne": premiere, "nouveau_nom": "Nouveau nom"})
    assert apercu["colonne_renommee"] and apercu["cellules_modifiees"] == 0
    for nom_invalide in ["", seconde]:
        try:
            appliquer_etape(df, {"action": "renommer", "colonne": premiere, "nouveau_nom": nom_invalide})
            raise AssertionError("nom invalide accepté")
        except ErreurPreparation:
            pass
    apres = appliquer_etape(df, {"action": "supprimer_colonne", "colonne": seconde})
    assert seconde not in apres.columns and apres.shape[1] == df.shape[1] - 1
    ok("colonnes")

    # --- Les données d'origine n'ont jamais été modifiées
    assert df.equals(copie_originale)
    ok("original intact")

    print(f"   ✔ {chemin.name}")


def verifier_historique_et_rejeu():
    print("4) Historique : rejouer, annuler, original intact")
    chemin = RACINE / "data" / "ventes.csv"
    original, _ = charger_fichier(chemin.name, chemin.read_bytes())
    copie = original.copy()

    etapes = [
        {"action": "supprimer_doublons"},
        {"action": "harmoniser_texte", "colonne": "Région", "casse": "plus_frequente"},
        {"action": "valeurs_manquantes", "colonne": "Région", "methode": "valeur", "valeur": "Inconnue"},
        {"action": "valeurs_manquantes", "colonne": "Prix unitaire (€)", "methode": "mediane"},
        {"action": "changer_type", "colonne": "Date", "nouveau_type": "date"},
        {"action": "renommer", "colonne": "Prix unitaire (€)", "nouveau_nom": "Prix"},
        {"action": "supprimer_colonne", "colonne": "Devise"},
    ]
    # Appliquer une par une == tout rejouer depuis l'original
    df = original
    etats = [df]
    for etape in etapes:
        df = appliquer_etape(df, etape)
        etats.append(df)
    assert rejouer(original, etapes).equals(df)
    # Annuler la dernière étape == rejouer toutes sauf la dernière
    for n in range(len(etapes)):
        assert rejouer(original, etapes[:n]).equals(etats[n])
    assert original.equals(copie)
    print(f"   ✔ {len(etapes)} étapes : rejeu identique, chaque annulation retrouve l'état précédent, original intact")

    # Une étape qui viserait une colonne disparue donne une erreur claire
    try:
        rejouer(original, etapes + [{"action": "renommer", "colonne": "Devise", "nouveau_nom": "X"}])
        raise AssertionError
    except ErreurPreparation as erreur:
        print(f"   ✔ étape sur une colonne supprimée : « {erreur} »")


def verifier_cas_limites_preparation():
    print("5) Cas limites de la préparation")
    df = pd.DataFrame({"Vide": [None, None, None], "Texte": ["a", None, "b"], "Nb": [1.0, 2.0, 3.0]})
    cas = [
        ({"action": "valeurs_manquantes", "colonne": "Vide", "methode": "plus_frequente"}, "colonne entièrement vide"),
        ({"action": "valeurs_manquantes", "colonne": "Vide", "methode": "supprimer"}, "supprimerait toutes les lignes"),
        ({"action": "valeurs_aberrantes", "colonne": "Texte", "methode": "plafonner"}, "IQR sur du texte"),
        ({"action": "valeurs_manquantes", "colonne": "Nb", "methode": "valeur", "valeur": "abc"}, "texte dans des nombres"),
        ({"action": "harmoniser_texte", "colonne": "Nb", "casse": "minuscules"}, "harmoniser des nombres"),
        ({"action": "changer_type", "colonne": "Nb", "nouveau_type": "date"}, "nombre vers date"),
        ({"action": "supprimer_colonne", "colonne": "Inconnue"}, "colonne inexistante"),
    ]
    for etape, description in cas:
        try:
            appliquer_etape(df, etape)
            raise AssertionError(description)
        except ErreurPreparation as erreur:
            print(f"   ✔ {description} : « {erreur} »")
    try:
        appliquer_etape(pd.DataFrame({"a": [1]}), {"action": "supprimer_colonne", "colonne": "a"})
        raise AssertionError
    except ErreurPreparation as erreur:
        print(f"   ✔ dernière colonne : « {erreur} »")

    # Dataset sans problème : les actions sans effet sont signalées comme telles
    propre = pd.DataFrame({"a": [1, 2, 3]})
    assert effet_nul(apercu_effet(propre, {"action": "supprimer_doublons"}))
    print("   ✔ dataset propre : « supprimer les doublons » est signalé sans effet")


def verifier_export():
    print("6) Téléchargement CSV et Excel")
    for chemin in FICHIERS:
        df, _ = charger_fichier(chemin.name, chemin.read_bytes())
        df = appliquer_etape(df, {"action": "supprimer_doublons"})
        relu_csv, infos = charger_fichier("export.csv", vers_csv(df))
        relu_xlsx, _ = charger_fichier("export.xlsx", vers_excel(df))
        for relu in (relu_csv, relu_xlsx):
            assert relu.shape == df.shape and list(relu.columns) == list(df.columns)
            assert relu.isna().sum().sum() == df.isna().sum().sum()
            for colonne in df.columns:
                if est_numerique(df[colonne]):
                    assert np.allclose(relu[colonne], df[colonne], equal_nan=True), colonne
        print(f"   ✔ {chemin.name}: CSV ({infos['separateur']}, {infos['encodage']}) et Excel relus à l'identique")


# ---------------------------------------------------------------------------
# 7) Interface (simulation Streamlit)
# ---------------------------------------------------------------------------

def lancer_app(df: pd.DataFrame, nom: str = "test.csv") -> AppTest:
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60)
    app.session_state["donnees"] = df
    app.session_state["donnees_originales"] = df.copy()
    app.session_state["nom_fichier"] = nom
    app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
    app.session_state["historique"] = []
    return app.run()


def selectbox(app, libelle):
    return next(s for s in app.selectbox if s.label == libelle)


def bouton(app, libelle):
    return next(b for b in app.button if b.label == libelle)


def verifier_interface():
    print("7) Interface Streamlit")

    # Sans données : message + lien, pas de plantage
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    for page in ["vues/qualite.py", "vues/preparation.py"]:
        app.switch_page(page).run()
        assert not app.exception and app.info, page
    print("   ✔ pages Qualité et Préparation sans données : message clair")

    for chemin in FICHIERS:
        df, _ = charger_fichier(chemin.name, chemin.read_bytes())
        app = lancer_app(df, chemin.name)
        app.switch_page("vues/qualite.py").run()
        assert not app.exception, app.exception
        assert any("Score de qualité" == m.label for m in app.metric)

        # Chaque opération s'affiche sans erreur (avec son aperçu)
        app.switch_page("vues/preparation.py").run()
        for operation in selectbox(app, "Opération").options:
            selectbox(app, "Opération").select(operation).run()
            assert not app.exception, (chemin.name, operation, app.exception)
        print(f"   ✔ {chemin.name}: page Qualité + les 7 formulaires de Préparation s'affichent")

    # Scénario complet sur ventes.csv : appliquer, annuler, réinitialiser
    chemin = RACINE / "data" / "ventes.csv"
    original, _ = charger_fichier(chemin.name, chemin.read_bytes())
    app = lancer_app(original, "ventes.csv")
    app.switch_page("vues/preparation.py").run()

    selectbox(app, "Opération").select("Supprimer les doublons").run()
    bouton(app, "Appliquer").click().run()
    assert len(app.session_state["historique"]) == 1
    assert len(app.session_state["donnees"]) == len(original) - original.duplicated().sum()
    assert app.success and app.success[0].value.startswith("Appliqué : Suppression des lignes en double")

    selectbox(app, "Opération").select("Valeurs manquantes").run()
    # La médiane n'est proposée que pour une colonne de nombres
    assert "Remplacer par la médiane" not in app.radio[0].options  # 1re colonne : « Région » (texte)
    choix = selectbox(app, "Colonne")
    choix.select_index(next(i for i, o in enumerate(choix.options) if o.startswith("Prix unitaire"))).run()
    colonne = selectbox(app, "Colonne").value
    app.radio[0].set_value("mediane").run()
    bouton(app, "Appliquer").click().run()
    assert app.session_state["donnees"][colonne].isna().sum() == 0
    assert len(app.session_state["historique"]) == 2

    selectbox(app, "Opération").select("Renommer une colonne").run()
    app.text_input[0].set_value("Nouveau nom").run()
    bouton(app, "Appliquer").click().run()
    assert "Nouveau nom" in app.session_state["donnees"].columns

    # La page Qualité voit les données préparées (plus de doublons)
    app.switch_page("vues/qualite.py").run()
    assert not any(c.value and "Lignes en double" in c.value for c in app.markdown)
    app.switch_page("vues/preparation.py").run()

    bouton(app, "Annuler la dernière action").click().run()
    assert len(app.session_state["historique"]) == 2 and "Nouveau nom" not in app.session_state["donnees"].columns
    bouton(app, "Revenir aux données originales").click().run()
    assert app.session_state["historique"] == [] and app.session_state["donnees"].equals(original)
    assert app.session_state["donnees_originales"].equals(original)
    assert not app.exception
    print("   ✔ appliquer (doublons, médiane, renommer) → Qualité à jour → annuler → revenir à l'original")

    # Saisie invalide : message clair, bouton absent, rien n'est appliqué
    selectbox(app, "Opération").select("Renommer une colonne").run()
    app.text_input[0].set_value("").run()
    assert app.warning and not any(b.label == "Appliquer" for b in app.button)
    assert app.session_state["historique"] == []
    print("   ✔ saisie invalide (nom vide) : avertissement, rien n'est appliqué")


def verifier_gros_fichier():
    print("8) Fluidité sur 50 000 lignes")
    chemin = RACINE / "data" / "ventes.csv"
    ventes, _ = charger_fichier(chemin.name, chemin.read_bytes())
    gros = pd.concat([ventes] * (50_000 // len(ventes) + 1)).head(50_000).reset_index(drop=True)

    debut = time.perf_counter()
    calculer_score(gros, detecter_problemes(gros))
    resumer_colonnes(gros)
    print(f"   ✔ analyse qualité : {time.perf_counter() - debut:.2f} s")

    app = lancer_app(gros, "gros.csv")
    for page in ["vues/qualite.py", "vues/preparation.py"]:
        debut = time.perf_counter()
        app.switch_page(page).run()
        assert not app.exception, app.exception
        print(f"   ✔ page {page} affichée : {time.perf_counter() - debut:.2f} s")
    debut = time.perf_counter()
    bouton(app, "Appliquer").click().run()  # suppression des doublons, opération par défaut
    print(f"   ✔ appliquer une étape : {time.perf_counter() - debut:.2f} s")


if __name__ == "__main__":
    verifier_chiffres_qualite()
    verifier_cas_limites_qualite()
    print("3) Chaque opération de préparation, sur chaque fichier de data/")
    for fichier in FICHIERS:
        verifier_operations(fichier)
    print(f"   → vérifications par opération : {dict(compteur)}")
    verifier_historique_et_rejeu()
    verifier_cas_limites_preparation()
    verifier_export()
    verifier_interface()
    verifier_gros_fichier()
    print("\nToutes les vérifications de l'étape 2 sont passées ✅")
