"""
Génère les 3 datasets d'exemple du dossier data/.

Lancement (depuis la racine du projet) :  python scripts/generer_exemples.py

Chaque fichier contient volontairement des défauts, pour tester les pages
Qualité et Préparation : valeurs manquantes, lignes en double, et selon le
fichier : textes incohérents, colonne constante, nombres écrits en texte,
valeurs aberrantes.
Les formats sont variés pour tester la détection automatique :
- ventes.csv      : point-virgule, virgule décimale, encodage Windows (cp1252)
- etudiants.csv   : virgule, encodage UTF-8
- ingenierie.xlsx : fichier Excel
"""

from pathlib import Path

import numpy as np
import pandas as pd


DOSSIER_DATA = Path(__file__).resolve().parent.parent / "data"
aleatoire = np.random.default_rng(42)  # graine fixe : mêmes données à chaque exécution


def ajouter_defauts(df: pd.DataFrame, colonnes_a_trouer: list[str], nb_trous: int, nb_doublons: int) -> pd.DataFrame:
    """Ajoute des cellules vides et des lignes dupliquées."""
    df = df.copy()
    for colonne in colonnes_a_trouer:
        lignes = aleatoire.choice(len(df), size=nb_trous, replace=False)
        df.loc[lignes, colonne] = np.nan
    doublons = df.sample(nb_doublons, random_state=1)
    return pd.concat([df, doublons]).sample(frac=1, random_state=2).reset_index(drop=True)


def abimer_textes(serie: pd.Series, nb: int) -> pd.Series:
    """Réécrit quelques valeurs avec des espaces en trop ou une autre casse."""
    serie = serie.copy()
    lignes = aleatoire.choice(len(serie), size=nb, replace=False)
    for numero, ligne in enumerate(lignes):
        valeur = serie.iloc[ligne]
        variantes = [valeur + " ", valeur.lower(), "  " + valeur.upper()]
        serie.iloc[ligne] = variantes[numero % len(variantes)]
    return serie


def generer_ventes(n: int = 300) -> pd.DataFrame:
    produits = {
        "Ordinateur portable": ("Informatique", 850), "Souris": ("Informatique", 25),
        "Écran 27 pouces": ("Informatique", 260), "Casque audio": ("Audio", 120),
        "Enceinte": ("Audio", 75), "Smartphone": ("Téléphonie", 540),
        "Chargeur": ("Téléphonie", 19), "Tablette": ("Informatique", 390),
    }
    noms = aleatoire.choice(list(produits), n)
    quantite = aleatoire.integers(1, 10, n)
    prix = np.array([produits[p][1] for p in noms]) * aleatoire.uniform(0.9, 1.1, n)
    remise = aleatoire.choice([0, 5, 10, 15], n, p=[0.5, 0.25, 0.15, 0.1])
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(aleatoire.integers(0, 365, n), unit="D")

    df = pd.DataFrame({
        "Date": dates.strftime("%d/%m/%Y"),
        "Produit": noms,
        "Catégorie": [produits[p][0] for p in noms],
        "Région": aleatoire.choice(["Île-de-France", "Auvergne-Rhône-Alpes", "Occitanie", "Bretagne", "Grand Est"], n),
        "Canal": aleatoire.choice(["Magasin", "En ligne"], n),
        "Quantité": quantite,
        "Prix unitaire (€)": prix.round(2),
        "Remise (%)": remise,
    })
    df["Chiffre d'affaires (€)"] = (df["Quantité"] * df["Prix unitaire (€)"] * (1 - df["Remise (%)"] / 100)).round(2)
    df["Région"] = abimer_textes(df["Région"], nb=12)   # ex. "bretagne", "Bretagne "
    df["Devise"] = "EUR"                                # colonne constante
    return ajouter_defauts(df, ["Région", "Prix unitaire (€)", "Canal"], nb_trous=8, nb_doublons=6)


def generer_etudiants(n: int = 250) -> pd.DataFrame:
    heures = aleatoire.normal(12, 5, n).clip(0, 35).round(1)
    presence = aleatoire.normal(85, 10, n).clip(40, 100).round(1)
    note_math = (6 + 0.35 * heures + 0.05 * presence + aleatoire.normal(0, 2.5, n)).clip(0, 20).round(1)
    note_info = (5 + 0.30 * heures + 0.07 * presence + aleatoire.normal(0, 2.5, n)).clip(0, 20).round(1)
    moyenne = ((note_math + note_info) / 2).round(2)

    df = pd.DataFrame({
        "ID étudiant": [f"E{i:04d}" for i in range(1, n + 1)],
        "Âge": aleatoire.integers(18, 27, n),
        "Sexe": aleatoire.choice(["F", "M"], n),
        "Filière": aleatoire.choice(["Informatique", "Mathématiques", "Physique", "Économie"], n),
        "Heures d'étude / semaine": heures,
        "Taux de présence (%)": presence,
        "Note maths": note_math,
        "Note informatique": note_info,
        "Moyenne": moyenne,
        "Admis": np.where(moyenne >= 10, "Oui", "Non"),
    })
    df.loc[[3, 40, 150], "Âge"] = [99, 120, 2]         # erreurs de saisie évidentes
    df["Filière"] = abimer_textes(df["Filière"], nb=8)
    return ajouter_defauts(df, ["Heures d'étude / semaine", "Note maths", "Filière"], nb_trous=7, nb_doublons=5)


def generer_ingenierie(n: int = 400) -> pd.DataFrame:
    types = aleatoire.choice(["Pompe", "Compresseur", "Turbine"], n)
    temperature = aleatoire.normal(70, 12, n).round(1)
    pression = aleatoire.normal(6, 1.5, n).clip(1).round(2)
    vibration = aleatoire.gamma(2, 1.5, n).round(2)
    vitesse = aleatoire.normal(1800, 300, n).round(0).astype(int)
    heures = aleatoire.integers(100, 20000, n)
    consommation = (0.8 * temperature + 4 * pression + 0.02 * vitesse + aleatoire.normal(0, 5, n)).round(1)

    # Une panne est plus probable quand la machine chauffe, vibre et vieillit.
    risque = 0.04 * (temperature - 70) + 0.5 * (vibration - 3) + heures / 10000 - 2
    panne = (aleatoire.random(n) < 1 / (1 + np.exp(-risque))).astype(int)

    df = pd.DataFrame({
        "Machine": [f"M-{i:03d}" for i in aleatoire.integers(1, 60, n)],
        "Type": types,
        "Date mesure": (pd.Timestamp("2024-06-01") + pd.to_timedelta(aleatoire.integers(0, 180 * 24, n), unit="h")),
        "Température (°C)": temperature,
        "Pression (bar)": pression,
        "Vibration (mm/s)": vibration,
        "Vitesse (tr/min)": vitesse,
        "Heures de fonctionnement": heures,
        "Consommation (kWh)": consommation,
        "Panne": panne,
    })
    df.loc[[10, 200], "Température (°C)"] = [250.0, -40.0]   # capteur défaillant
    df = ajouter_defauts(df, ["Température (°C)", "Vibration (mm/s)", "Pression (bar)"], nb_trous=10, nb_doublons=8)
    # Pression saisie « à la française » (6,25) : la colonne devient du texte dans Excel
    df["Pression (bar)"] = df["Pression (bar)"].map(lambda v: v if pd.isna(v) else str(v).replace(".", ","))
    return df


if __name__ == "__main__":
    DOSSIER_DATA.mkdir(exist_ok=True)
    generer_ventes().to_csv(DOSSIER_DATA / "ventes.csv", sep=";", decimal=",", index=False, encoding="cp1252")
    generer_etudiants().to_csv(DOSSIER_DATA / "etudiants.csv", index=False, encoding="utf-8")
    generer_ingenierie().to_excel(DOSSIER_DATA / "ingenierie.xlsx", index=False, sheet_name="Mesures")
    print("Datasets générés dans", DOSSIER_DATA)
