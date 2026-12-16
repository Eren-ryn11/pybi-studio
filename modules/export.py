"""
Export des données vers des fichiers à télécharger (CSV et Excel).

Ce module ne dépend PAS de Streamlit : il renvoie le contenu du fichier
sous forme d'octets, que l'interface propose ensuite au téléchargement.
"""

import io

import pandas as pd


def vers_csv(df: pd.DataFrame) -> bytes:
    """
    CSV au format français, qui s'ouvre directement dans Excel :
    séparateur point-virgule, virgule décimale, encodage UTF-8 avec BOM
    (le BOM indique à Excel que le fichier est en UTF-8 : les accents s'affichent bien).
    """
    return df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def vers_excel(df: pd.DataFrame) -> bytes:
    """Fichier Excel (.xlsx) avec une seule feuille « Données »."""
    tampon = io.BytesIO()  # un « fichier » en mémoire
    df.to_excel(tampon, index=False, sheet_name="Données")
    return tampon.getvalue()
