"""
Recettes de préparation : la liste d'étapes (dictionnaires) sauvegardée en JSON,
puis rejouée sur un autre fichier du même type (ex. les ventes du mois suivant).

Ce module ne dépend PAS de Streamlit. Il réutilise modules/preparation.py :
une recette n'est rien d'autre que l'historique de la page Préparation, avec quelques
informations autour pour la reconnaître et vérifier qu'elle convient au nouveau fichier.

Format du fichier :
    {"application": "PyBI Studio", "type": "recette", "version": 1,
     "nom": "...", "creee_le": "08/12/2026 à 10:30", "fichier_source": "ventes.csv",
     "colonnes_source": ["Date", "Produit", ...],
     "etapes": [{"action": "supprimer_doublons"}, {"action": "valeurs_manquantes", ...}]}

Une étape garde la MÉTHODE, pas le résultat : « remplacer par la médiane » recalcule
la médiane du nouveau fichier.
"""

import json
from datetime import datetime

import pandas as pd

from modules.preparation import ACTIONS, decrire_etape_sure, rejouer_tolerant

VERSION_RECETTE = 1
MAX_ETAPES = 500
SEUIL_MEME_TYPE = 0.5   # moins de 50 % des colonnes d'origine retrouvées : fichier probablement différent


class ErreurRecette(Exception):
    """Fichier de recette illisible : le message est destiné à l'utilisateur."""


def creer_recette(etapes: list[dict], colonnes_source: list[str], fichier_source: str, nom: str = "") -> dict:
    return {
        "application": "PyBI Studio",
        "type": "recette",
        "version": VERSION_RECETTE,
        "nom": nom.strip() or f"Préparation de {fichier_source}",
        "creee_le": f"{datetime.now():%d/%m/%Y à %H:%M}",
        "fichier_source": fichier_source,
        "colonnes_source": [str(c) for c in colonnes_source],
        "etapes": etapes,
    }


def vers_json(recette: dict) -> str:
    # default=str : une valeur de remplacement qui serait une date devient du texte
    return json.dumps(recette, ensure_ascii=False, indent=2, default=str)


def lire_recette(texte: str | bytes) -> dict:
    """Lit et vérifie un fichier de recette. Lève ErreurRecette s'il n'est pas utilisable."""
    try:
        recette = json.loads(texte)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ErreurRecette("Ce fichier n'est pas un JSON valide.")
    if not isinstance(recette, dict) or recette.get("application") != "PyBI Studio" or recette.get("type") != "recette":
        raise ErreurRecette("Ce fichier n'est pas une recette PyBI Studio (une configuration de dashboard, peut-être ?).")
    if not isinstance(recette.get("version"), int) or recette["version"] > VERSION_RECETTE:
        raise ErreurRecette("Cette recette vient d'une version plus récente de PyBI Studio.")
    etapes = recette.get("etapes")
    if not isinstance(etapes, list) or not etapes:
        raise ErreurRecette("Cette recette ne contient aucune étape.")
    if len(etapes) > MAX_ETAPES:
        raise ErreurRecette(f"Cette recette contient trop d'étapes ({len(etapes)}, maximum {MAX_ETAPES}).")
    if not all(isinstance(e, dict) and isinstance(e.get("action"), str) for e in etapes):
        raise ErreurRecette("Une étape est mal formée : le fichier a peut-être été modifié à la main.")
    colonnes = recette.get("colonnes_source")
    return {
        "nom": str(recette.get("nom") or "Recette sans nom"),
        "creee_le": str(recette.get("creee_le") or "date inconnue"),
        "fichier_source": str(recette.get("fichier_source") or "inconnu"),
        "colonnes_source": [str(c) for c in colonnes] if isinstance(colonnes, list) else [],
        "etapes": etapes,
    }


def colonnes_necessaires(etapes: list[dict]) -> list[str]:
    """
    Les colonnes que le nouveau fichier doit contenir, dans l'ordre où la recette les utilise.
    Une colonne créée par un renommage plus tôt dans la recette n'est pas exigée :
    après {"renommer": "Prix" -> "Prix (€)"}, les étapes sur « Prix (€) » n'en ont besoin que de « Prix ».
    """
    necessaires, creees = [], set()
    for etape in etapes:
        colonne = etape.get("colonne")
        if isinstance(colonne, str) and colonne not in creees and colonne not in necessaires:
            necessaires.append(colonne)
        if etape.get("action") == "renommer" and isinstance(etape.get("nouveau_nom"), str):
            creees.add(etape["nouveau_nom"].strip())
    return necessaires


def analyser_compatibilite(recette: dict, df: pd.DataFrame) -> dict:
    """
    Avant de rejouer : ce qui manque dans le nouveau fichier, sans rien modifier.
    Renvoie {"absentes", "etapes_concernees", "actions_inconnues", "part_colonnes_source", "meme_type"}.
    """
    absentes = [c for c in colonnes_necessaires(recette["etapes"]) if c not in df.columns]
    concernees = [(numero, decrire_etape_sure(etape))
                  for numero, etape in enumerate(recette["etapes"], start=1) if etape.get("colonne") in absentes]
    inconnues = [(numero, etape["action"]) for numero, etape in enumerate(recette["etapes"], start=1)
                 if etape["action"] not in ACTIONS]
    source = recette["colonnes_source"]
    part = sum(c in df.columns for c in source) / len(source) if source else 1.0
    return {"absentes": absentes, "etapes_concernees": concernees, "actions_inconnues": inconnues,
            "part_colonnes_source": part, "meme_type": part >= SEUIL_MEME_TYPE}


def appliquer_recette(recette: dict, df_original: pd.DataFrame) -> dict:
    """
    Rejoue la recette sur les données ORIGINALES du nouveau fichier, avec preparation.rejouer_tolerant :
    une étape impossible (colonne absente, action inconnue...) est ignorée au lieu de tout arrêter.
    Renvoie {"donnees", "appliquees" (étapes), "bilan": [(numéro, description, appliquée ?, message)]}.
    """
    donnees, appliquees, messages = rejouer_tolerant(df_original, recette["etapes"])
    bilan, restants = [], iter(messages)
    for numero, etape in enumerate(recette["etapes"], start=1):
        ok = any(etape is faite for faite in appliquees)  # « is » : la même étape, pas une étape identique
        bilan.append((numero, decrire_etape_sure(etape), ok, "" if ok else next(restants)))
    return {"donnees": donnees, "appliquees": appliquees, "bilan": bilan}
