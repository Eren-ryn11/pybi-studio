"""
Filtres de données.

Ce module ne dépend PAS de Streamlit.

Un filtre est un simple dictionnaire (facile à sauvegarder en JSON) :
    {"colonne": "Région", "type": "categories", "valeurs": ["Bretagne", "Occitanie"]}
    {"colonne": "Âge",    "type": "plage",      "min": 18, "max": 25}
    {"colonne": "Date",   "type": "periode",    "debut": "2024-01-01", "fin": "2024-06-30"}

Le type de filtre dépend du rôle de la colonne :
catégorie -> liste de valeurs, nombre -> plage, date -> période.
Les cellules vides d'une colonne filtrée sont exclues.
"""

import pandas as pd

from modules.types_colonnes import role_colonne


# Type de filtre selon le rôle de la colonne.
TYPE_FILTRE_PAR_ROLE = {"categorie": "categories", "nombre": "plage", "date": "periode"}

# Au-delà, une liste de cases à cocher devient inutilisable (ex. une colonne d'identifiants).
MAX_VALEURS_FILTRE = 200


def type_filtre(serie: pd.Series) -> str:
    """Renvoie "categories", "plage" ou "periode"."""
    return TYPE_FILTRE_PAR_ROLE[role_colonne(serie)]


def valeurs_possibles(serie: pd.Series) -> list:
    """Valeurs distinctes d'une colonne catégorie, triées, en types Python simples (pour le JSON)."""
    valeurs = pd.Series(serie.dropna().unique())
    return sorted(valeurs.tolist(), key=str)


def appliquer_filtres(df: pd.DataFrame, filtres: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """
    Applique tous les filtres (ils se cumulent : ET logique).
    Renvoie (données filtrées, messages). Un filtre impossible à appliquer
    (colonne absente, type différent) est ignoré avec un message, sans planter.
    """
    messages = []
    garder = pd.Series(True, index=df.index)  # True = ligne conservée

    for filtre in filtres:
        colonne = filtre["colonne"]
        if colonne not in df.columns:
            messages.append(f"Filtre sur « {colonne} » ignoré : cette colonne n'existe pas dans les données.")
            continue
        serie = df[colonne]
        if type_filtre(serie) != filtre["type"]:
            messages.append(f"Filtre sur « {colonne} » ignoré : le type de la colonne a changé.")
            continue

        if filtre["type"] == "categories":
            garder &= serie.isin(filtre["valeurs"])
        elif filtre["type"] == "plage":
            garder &= serie.between(filtre["min"], filtre["max"])
        elif filtre["type"] == "periode":
            debut = pd.Timestamp(filtre["debut"])
            fin = pd.Timestamp(filtre["fin"]) + pd.Timedelta(days=1)  # la date de fin est incluse en entier
            garder &= (serie >= debut) & (serie < fin)

    return df[garder], messages


def decrire_filtre(filtre: dict) -> str:
    """Phrase lisible, ex. « Région : Bretagne, Occitanie »."""
    colonne = filtre["colonne"]
    if filtre["type"] == "categories":
        valeurs = [str(v) for v in filtre["valeurs"]]
        texte = ", ".join(valeurs[:5]) + (f" (+{len(valeurs) - 5})" if len(valeurs) > 5 else "")
        return f"{colonne} : {texte or 'aucune valeur'}"
    if filtre["type"] == "plage":
        return f"{colonne} : de {filtre['min']:g} à {filtre['max']:g}"
    return f"{colonne} : du {pd.Timestamp(filtre['debut']):%d/%m/%Y} au {pd.Timestamp(filtre['fin']):%d/%m/%Y}"
