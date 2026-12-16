"""
Vérifications des recettes de préparation (Phase 3, bloc D, partie 1).

Lancement (depuis la racine du projet) :  python tests/verifier_recettes.py

« Un autre fichier du même type » est fabriqué par le générateur des exemples
(scripts/generer_exemples.py) avec une autre graine : mêmes colonnes, même format
(séparateur, encodage, défauts), mais d'autres lignes et d'autres valeurs.
"""

import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd

from modules.chargement import charger_fichier
from modules.preparation import rejouer
from modules.recettes import (
    MAX_ETAPES, ErreurRecette, analyser_compatibilite, appliquer_recette, colonnes_necessaires, creer_recette,
    lire_recette, vers_json,
)
from verifier_etape3_4 import charger, lancer_app, widget

# Une recette par fichier, comme l'utilisateur la construirait dans la page Préparation
# (les noms de colonnes sont dans le TEST, pas dans l'application).
RECETTES = {
    "ventes.csv": [
        {"action": "changer_type", "colonne": "Date", "nouveau_type": "date"},
        {"action": "supprimer_doublons"},
        {"action": "harmoniser_texte", "colonne": "Région", "casse": "plus_frequente"},
        {"action": "valeurs_manquantes", "colonne": "Région", "methode": "plus_frequente"},
        {"action": "valeurs_manquantes", "colonne": "Canal", "methode": "valeur", "valeur": "Inconnu"},
        {"action": "valeurs_manquantes", "colonne": "Prix unitaire (€)", "methode": "mediane"},
        {"action": "renommer", "colonne": "Chiffre d'affaires (€)", "nouveau_nom": "CA (€)"},
        {"action": "valeurs_aberrantes", "colonne": "CA (€)", "methode": "plafonner"},
        {"action": "supprimer_colonne", "colonne": "Devise"},
    ],
    "etudiants.csv": [
        {"action": "supprimer_doublons"},
        {"action": "harmoniser_texte", "colonne": "Filière", "casse": "plus_frequente"},
        {"action": "valeurs_aberrantes", "colonne": "Âge", "methode": "supprimer"},
        {"action": "valeurs_manquantes", "colonne": "Note maths", "methode": "mediane"},
        {"action": "valeurs_manquantes", "colonne": "Heures d'étude / semaine", "methode": "moyenne"},
        {"action": "supprimer_colonne", "colonne": "ID étudiant"},
    ],
    "ingenierie.xlsx": [
        {"action": "changer_type", "colonne": "Pression (bar)", "nouveau_type": "nombre"},
        {"action": "supprimer_doublons"},
        {"action": "valeurs_manquantes", "colonne": "Température (°C)", "methode": "mediane"},
        {"action": "valeurs_aberrantes", "colonne": "Température (°C)", "methode": "plafonner"},
        {"action": "valeurs_manquantes", "colonne": "Vibration (mm/s)", "methode": "supprimer"},
    ],
}


def generateur():
    """Le script des exemples, importé comme un module."""
    spec = importlib.util.spec_from_file_location("generer_exemples", RACINE / "scripts" / "generer_exemples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def autre_fichier(fichier: str, graine: int) -> pd.DataFrame:
    """Un autre fichier du même type : autre graine, même format d'écriture, relu par charger_fichier."""
    module = generateur()
    module.aleatoire = np.random.default_rng(graine)
    tampon = BytesIO()
    if fichier == "ventes.csv":
        module.generer_ventes(220).to_csv(tampon, sep=";", decimal=",", index=False, encoding="cp1252")
    elif fichier == "etudiants.csv":
        module.generer_etudiants(180).to_csv(tampon, index=False, encoding="utf-8")
    else:
        module.generer_ingenierie(300).to_excel(tampon, index=False, sheet_name="Mesures")
    return charger_fichier(fichier, tampon.getvalue())[0]


# ---------------------------------------------------------------------------

def verifier_aller_retour():
    print("1) Sauvegarde JSON puis relecture : même recette, mêmes données")
    for fichier, etapes in RECETTES.items():
        df = charger(RACINE / "data" / fichier)
        texte = vers_json(creer_recette(etapes, list(df.columns), fichier, ""))
        recette = lire_recette(texte)
        assert recette["etapes"] == etapes and recette["fichier_source"] == fichier
        assert recette["nom"] == f"Préparation de {fichier}" and recette["colonnes_source"] == list(df.columns)
        resultat = appliquer_recette(recette, df)
        assert all(ok for _, _, ok, _ in resultat["bilan"])
        pd.testing.assert_frame_equal(resultat["donnees"], rejouer(df, etapes))
        print(f"   ✔ {fichier} : {len(etapes)} étapes, {len(texte)} caractères de JSON, résultat identique à "
              f"la préparation d'origine ({len(df)} → {len(resultat['donnees'])} lignes)")


def verifier_autre_fichier():
    print("2) Recette rejouée sur un autre fichier du même type (autre graine du générateur)")
    for fichier, etapes in RECETTES.items():
        source = charger(RACINE / "data" / fichier)
        recette = lire_recette(vers_json(creer_recette(etapes, list(source.columns), fichier)))
        nouveau = autre_fichier(fichier, graine=2025)
        assert list(nouveau.columns) == list(source.columns) and not nouveau.equals(source)

        compatibilite = analyser_compatibilite(recette, nouveau)
        assert compatibilite["meme_type"] and not compatibilite["absentes"]
        resultat = appliquer_recette(recette, nouveau)
        assert all(ok for _, _, ok, _ in resultat["bilan"]), resultat["bilan"]
        donnees = resultat["donnees"]

        # Chaque étape a bien agi sur le NOUVEAU fichier
        attendu = rejouer(nouveau, etapes)
        pd.testing.assert_frame_equal(donnees, attendu)
        assert not donnees.duplicated().any()
        verifications = []
        for etape in etapes:
            if etape["action"] == "valeurs_manquantes" and etape["methode"] == "mediane":
                colonne = etape["colonne"]
                # La médiane utilisée est celle du nouveau fichier (après les étapes précédentes), pas l'ancienne
                avant = rejouer(nouveau, etapes[:etapes.index(etape)])
                trous = avant[colonne].isna()
                mediane_nouvelle = avant[colonne].median()
                mediane_ancienne = rejouer(source, etapes[:etapes.index(etape)])[colonne].median()
                assert trous.any() and (donnees.loc[trous[trous].index.intersection(donnees.index), colonne]
                                        == mediane_nouvelle).all()
                assert mediane_nouvelle != mediane_ancienne
                verifications.append(f"cellules vides de « {colonne} » = médiane du nouveau fichier "
                                     f"({mediane_nouvelle:g}, et non {mediane_ancienne:g})")
            if etape["action"] == "supprimer_colonne":
                assert etape["colonne"] not in donnees.columns
            if etape["action"] == "renommer":
                assert etape["nouveau_nom"] in donnees.columns and etape["colonne"] not in donnees.columns
        print(f"   ✔ {fichier} : {len(nouveau)} nouvelles lignes → {len(donnees)} après {len(etapes)} étapes"
              + "".join(f"\n      · {v}" for v in verifications))


def verifier_colonnes_absentes():
    print("3) Colonnes absentes : signalées, étapes ignorées, aucun plantage")
    etapes = RECETTES["ventes.csv"]
    recette = lire_recette(vers_json(creer_recette(etapes, list(charger(RACINE / "data/ventes.csv").columns), "ventes.csv")))

    # Le renommage crée « CA (€) » : seule la colonne d'origine est exigée
    assert "CA (€)" not in colonnes_necessaires(etapes) and "Chiffre d'affaires (€)" in colonnes_necessaires(etapes)

    nouveau = autre_fichier("ventes.csv", 7).drop(columns=["Canal", "Chiffre d'affaires (€)"])
    compatibilite = analyser_compatibilite(recette, nouveau)
    assert compatibilite["absentes"] == ["Canal", "Chiffre d'affaires (€)"] and compatibilite["meme_type"]
    assert [n for n, _ in compatibilite["etapes_concernees"]] == [5, 7]
    resultat = appliquer_recette(recette, nouveau)
    ignorees = [(n, message) for n, _, ok, message in resultat["bilan"] if not ok]
    # L'étape 8 porte sur « CA (€) », qui n'existe pas puisque le renommage (étape 7) a été ignoré
    assert [n for n, _ in ignorees] == [5, 7, 8], ignorees
    assert all("n'existe pas" in m or "introuvable" in m.lower() or "absente" in m.lower() for _, m in ignorees), ignorees
    assert len(resultat["appliquees"]) == len(etapes) - 3
    print(f"   ✔ « Canal » et « Chiffre d'affaires (€) » supprimées du fichier : signalées avant de rejouer, "
          f"étapes 5, 7 et 8 ignorées, les {len(resultat['appliquees'])} autres appliquées")
    print(f"      · ex. « {ignorees[0][1]} »")

    # Fichier d'un autre type : prévenu, rien d'appliqué sauf les étapes sans colonne
    etudiants = charger(RACINE / "data" / "etudiants.csv")
    compatibilite = analyser_compatibilite(recette, etudiants)
    resultat = appliquer_recette(recette, etudiants)
    assert not compatibilite["meme_type"] and compatibilite["part_colonnes_source"] == 0
    assert [e["action"] for e in resultat["appliquees"]] == ["supprimer_doublons"]
    print("   ✔ recette des ventes sur etudiants.csv : « pas du même type » (0 % des colonnes), seule la "
          "suppression des doublons (sans colonne) s'applique")

    # Étape devenue impossible pour une autre raison (texte au lieu de nombres) : ignorée, pas de plantage
    bizarre = nouveau.assign(**{"Prix unitaire (€)": "gratuit"})
    resultat = appliquer_recette(recette, bizarre)
    message = next(m for n, _, ok, m in resultat["bilan"] if n == 6)
    assert message and not next(ok for n, _, ok, _ in resultat["bilan"] if n == 6)
    print(f"   ✔ colonne présente mais de mauvais type : étape ignorée (« {message[:90]}… »)")


def verifier_fichiers_invalides():
    print("4) Fichiers de recette invalides : message clair")
    bonne = json.loads(vers_json(creer_recette(RECETTES["etudiants.csv"], ["a"], "etudiants.csv")))
    cas = {
        "pas du JSON": (b"\x89PNG...", "JSON valide"),
        "configuration de dashboard": (json.dumps({"application": "PyBI Studio", "version": 1, "elements": []}),
                                       "pas une recette"),
        "autre application": (json.dumps({"etapes": []}), "pas une recette"),
        "version future": (json.dumps(bonne | {"version": 99}), "plus récente"),
        "aucune étape": (json.dumps(bonne | {"etapes": []}), "aucune étape"),
        "étape mal formée": (json.dumps(bonne | {"etapes": ["supprimer_doublons"]}), "mal formée"),
        "trop d'étapes": (json.dumps(bonne | {"etapes": [{"action": "supprimer_doublons"}] * (MAX_ETAPES + 1)}),
                          "trop d'étapes"),
    }
    for nom, (texte, attendu) in cas.items():
        try:
            lire_recette(texte)
        except ErreurRecette as erreur:
            assert attendu in str(erreur), (nom, str(erreur))
            continue
        raise AssertionError(nom)
    print(f"   ✔ {len(cas)} fichiers refusés avec un message clair")

    # Action inconnue ou paramètres bizarres (fichier modifié à la main) : étape ignorée, le reste s'applique
    df = charger(RACINE / "data" / "etudiants.csv")
    recette = lire_recette(json.dumps(bonne | {"etapes": [
        {"action": "supprimer_doublons"}, {"action": "formater_disque"},
        {"action": "valeurs_manquantes", "colonne": "Note maths", "methode": "magie"},
        {"action": "renommer", "colonne": "Sexe"}]}))
    assert analyser_compatibilite(recette, df)["actions_inconnues"] == [(2, "formater_disque")]
    resultat = appliquer_recette(recette, df)
    assert [ok for _, _, ok, _ in resultat["bilan"]] == [True, False, False, False]
    print("   ✔ action inconnue, méthode inventée, paramètre manquant : 3 étapes ignorées, la 1re appliquée")


def verifier_interface():
    print("5) Page Préparation (AppTest)")
    df = charger(RACINE / "data" / "etudiants.csv")
    app = lancer_app(df, "etudiants.csv")
    app.switch_page("vues/preparation.py").run()
    bouton = widget(app.get("download_button"), "Télécharger la recette (JSON)")
    assert bouton.proto.disabled  # pas d'étape : rien à sauvegarder
    widget(app.selectbox, "Opération").set_value("Supprimer les doublons").run()
    widget(app.button, "Appliquer").click().run()
    assert not app.exception
    assert not widget(app.get("download_button"), "Télécharger la recette (JSON)").proto.disabled
    assert any(t.label == "Nom de la recette" for t in app.text_input)

    # La recette construite à partir de l'historique rejoue exactement les données de la page
    recette = lire_recette(vers_json(creer_recette(app.session_state["historique"], list(df.columns), "etudiants.csv")))
    pd.testing.assert_frame_equal(appliquer_recette(recette, df)["donnees"], app.session_state["donnees"])
    print("   ✔ bouton désactivé sans étape, actif après « Appliquer » ; la recette redonne les données de la page")


if __name__ == "__main__":
    verifier_aller_retour()
    verifier_autre_fichier()
    verifier_colonnes_absentes()
    verifier_fichiers_invalides()
    verifier_interface()
    print("\nToutes les vérifications des recettes sont passées ✅")
