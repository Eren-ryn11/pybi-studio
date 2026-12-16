"""
Indicateurs clés (KPI).

Ce module ne dépend PAS de Streamlit.

Un KPI est un simple dictionnaire :
    {"colonne": "Chiffre d'affaires (€)", "calcul": "somme", "libelle": "CA total"}
    {"colonne": None, "calcul": "nombre", "libelle": "Nombre de ventes"}   # compte les lignes
"""

import pandas as pd

from modules.qualite import format_nombre
from modules.types_colonnes import role_colonne


CALCULS = {
    "somme": "Somme",
    "moyenne": "Moyenne",
    "mediane": "Médiane",
    "min": "Minimum",
    "max": "Maximum",
    "nombre": "Nombre",
    "distinct": "Nombre de valeurs distinctes",
}


def calculs_possibles(df: pd.DataFrame, colonne: str | None) -> list[str]:
    """Calculs adaptés au type de la colonne (pas de somme sur du texte)."""
    if colonne is None:
        return ["nombre"]  # nombre de lignes
    role = role_colonne(df[colonne])
    if role == "nombre":
        return ["somme", "moyenne", "mediane", "min", "max", "nombre", "distinct"]
    if role == "date":
        return ["min", "max", "nombre", "distinct"]
    return ["nombre", "distinct"]


def libelle_par_defaut(kpi: dict) -> str:
    if kpi["colonne"] is None:
        return "Nombre de lignes"
    return f"{CALCULS[kpi['calcul']]} de {kpi['colonne']}"


def calculer_kpi(df: pd.DataFrame, kpi: dict) -> dict:
    """
    Renvoie {"valeur": nombre ou date, "texte": valeur formatée, "texte_court": ex. "64,74 M",
             "message": None ou explication}.
    En cas de problème (colonne absente, aucune donnée), valeur = None et un message clair.
    """
    colonne, calcul = kpi["colonne"], kpi["calcul"]

    if colonne is not None and colonne not in df.columns:
        return resultat_impossible(f"La colonne « {colonne} » n'existe pas dans les données.")
    if df.empty:
        return resultat_impossible("Aucune ligne ne correspond aux filtres.")
    if colonne is not None and calcul not in calculs_possibles(df, colonne):
        return resultat_impossible(f"Le calcul « {CALCULS.get(calcul, calcul)} » n'est pas possible sur « {colonne} ».")

    if colonne is None:
        valeur = len(df)  # nombre de lignes
    elif calcul == "nombre":
        valeur = int(df[colonne].count())  # cellules remplies
    elif calcul == "distinct":
        valeur = int(df[colonne].nunique())
    elif df[colonne].dropna().empty:
        return resultat_impossible(f"La colonne « {colonne} » est vide après filtrage.")
    else:
        serie = df[colonne]
        valeur = {"somme": serie.sum, "moyenne": serie.mean, "mediane": serie.median,
                  "min": serie.min, "max": serie.max}[calcul]()

    return {"valeur": valeur, "texte": formater_valeur(valeur), "texte_court": formater_court(valeur), "message": None}


def resultat_impossible(message: str) -> dict:
    """Résultat d'un KPI qui ne peut pas être calculé."""
    return {"valeur": None, "texte": "—", "texte_court": "—", "message": message}


def formater_court(valeur) -> str:
    """Forme courte pour les petites cartes : 64735550 -> "64,74 M", 15300 -> "15,3 k"."""
    if isinstance(valeur, pd.Timestamp):
        return formater_valeur(valeur)
    # (à partir de, on divise par, suffixe) : en dessous de 10 000, le nombre est affiché en entier
    for seuil, diviseur, suffixe in [(1e9, 1e9, " Md"), (1e6, 1e6, " M"), (1e4, 1e3, " k")]:
        if abs(valeur) >= seuil:
            return format_nombre(round(valeur / diviseur, 2)) + suffixe
    return formater_valeur(valeur)


def formater_valeur(valeur) -> str:
    """Format lisible : 1234567.891 -> "1 234 567,89", une date -> "15/03/2024"."""
    if isinstance(valeur, pd.Timestamp):
        return f"{valeur:%d/%m/%Y}"
    return format_nombre(round(float(valeur), 2))
