"""
Simulation « Et si ? » : on modifie les valeurs d'un cas et on regarde la prédiction bouger.

Ce module ne dépend PAS de Streamlit. Il réutilise le modèle entraîné (modules/ml.py) :
toutes les prédictions passent par ml.predire, exactement comme « Prédire un fichier ».

Vocabulaire :
- cas de départ : un cas « typique » (médiane de chaque nombre, valeur la plus fréquente
  de chaque catégorie), le même que dans le formulaire « Prédire un cas » ;
- valeur suivie : ce qu'on regarde bouger. En régression, la prédiction elle-même ;
  en classification, la probabilité (en %) d'une catégorie choisie (ex. « Oui »).
"""

import math

import numpy as np
import pandas as pd

from modules.ml import NOM_SCORE, champs_formulaire, juger, modele_par_cle, predire


NB_POINTS = 50          # nombre de valeurs testées pour la courbe d'effet d'une variable
MAX_CATEGORIES = 30     # au-delà, seules les catégories les plus fréquentes sont testées


def champs_simulation(df: pd.DataFrame, resultats: dict) -> list[dict]:
    """
    Un champ par colonne explicative (comme le formulaire « Prédire un cas »), avec en plus
    le pas du curseur. La valeur de départ est arrondie à ce pas (sinon le curseur la déplacerait
    et le cas de départ semblerait « modifié » sans que l'utilisateur ait touché à rien).
    """
    champs = champs_formulaire(df, resultats["roles"])
    for champ in champs:
        if champ["role"] == "nombre":
            pas = pas_curseur(champ["min"], champ["max"], champ["entier"])
            # Bornes alignées sur le pas : chaque cran du curseur tombe sur une valeur « ronde »
            champ.update(pas=pas, min=arrondir(math.floor(champ["min"] / pas) * pas, pas),
                         max=arrondir(math.ceil(champ["max"] / pas) * pas, pas),
                         defaut=arrondir(champ["defaut"], pas))
        elif champ["role"] == "date":
            dates = pd.to_datetime(df[champ["colonne"]], errors="coerce", dayfirst=True, format="mixed").dropna()
            champ.update(min=dates.min().normalize(), max=dates.max().normalize(),
                         defaut=pd.Timestamp(champ["defaut"]).normalize())  # le curseur choisit un jour
    return champs


def cas_de_depart(champs: list[dict]) -> dict:
    """Le cas typique : {colonne: valeur} pour chaque colonne explicative."""
    return {champ["colonne"]: champ["defaut"] for champ in champs}


def arrondir(valeur: float, pas: float) -> float:
    decimales = max(0, -math.floor(math.log10(pas)))
    return round(round(valeur / pas) * pas, decimales)


def pas_curseur(mini: float, maxi: float, entier: bool) -> float:
    """
    Pas du curseur : 1 pour des entiers, sinon une puissance de 10 qui donne environ
    100 crans (ex. de 0 à 15 -> pas de 0,1).
    """
    if entier:
        return 1
    if maxi <= mini:
        return 1.0
    return 10 ** math.floor(math.log10((maxi - mini) / 100))


def classe_suivie_par_defaut(resultats: dict) -> str:
    """
    La catégorie dont on suit la probabilité : la dernière par ordre alphabétique.
    Pour « 0 / 1 » ou « Non / Oui », c'est « 1 » ou « Oui », le cas qui intéresse en général.
    """
    return resultats["classes"][-1]


def nom_valeur_suivie(resultats: dict, classe: str | None) -> str:
    if resultats["tache"] == "classification":
        return f"Probabilité « {classe} » (%)"
    return f"« {resultats['cible']} » prédit"


def predire_cas(resultats: dict, cle_modele: str, lignes: list[dict], classe: str | None) -> pd.DataFrame:
    """
    Prédit plusieurs cas d'un coup. Renvoie un tableau à 2 colonnes :
    « prediction » (catégorie ou nombre) et « valeur » (la valeur suivie).
    """
    sortie = predire(resultats, cle_modele, pd.DataFrame(lignes))
    tableau = pd.DataFrame({"prediction": sortie[f"Prédiction ({resultats['cible']})"]})
    if resultats["tache"] == "classification":
        tableau["valeur"] = sortie[f"Probabilité « {classe} » (%)"].astype(float)
    else:
        tableau["valeur"] = tableau["prediction"].astype(float)
    return tableau.reset_index(drop=True)


def comparer(resultats: dict, cle_modele: str, depart: dict, actuel: dict, classe: str | None) -> dict:
    """Prédiction du cas de départ et du cas modifié, et l'écart entre les deux."""
    deux = predire_cas(resultats, cle_modele, [depart, actuel], classe)
    return {
        "prediction_depart": deux.loc[0, "prediction"],
        "prediction": deux.loc[1, "prediction"],
        "valeur_depart": float(deux.loc[0, "valeur"]),
        "valeur": float(deux.loc[1, "valeur"]),
        "ecart": float(deux.loc[1, "valeur"] - deux.loc[0, "valeur"]),
    }


def modifications(depart: dict, actuel: dict) -> list[tuple[str, object, object]]:
    """Les colonnes modifiées : liste de (colonne, valeur de départ, nouvelle valeur)."""
    changees = []
    for colonne, avant in depart.items():
        apres = actuel[colonne]
        egales = math.isclose(avant, apres) if isinstance(avant, (int, float)) else avant == apres
        if not egales:
            changees.append((colonne, avant, apres))
    return changees


def grille_valeurs(df: pd.DataFrame, colonne: str, role: str) -> list:
    """Les valeurs testées pour une colonne : toute sa plage observée dans les données."""
    serie = df[colonne].dropna()
    if role == "nombre":
        valeurs = pd.to_numeric(serie, errors="coerce").dropna()
        grille = np.linspace(valeurs.min(), valeurs.max(), NB_POINTS)
        if (valeurs % 1 == 0).all():  # entiers : pas de « 2,5 enfants »
            grille = np.unique(np.round(grille))
        return [float(v) for v in grille]
    if role == "date":
        dates = pd.to_datetime(serie, errors="coerce", dayfirst=True, format="mixed").dropna()
        return list(pd.date_range(dates.min(), dates.max(), periods=NB_POINTS))
    return serie.astype(str).value_counts().index[:MAX_CATEGORIES].tolist()


def effet_variable(resultats: dict, cle_modele: str, df: pd.DataFrame, actuel: dict, colonne: str,
                   classe: str | None) -> pd.DataFrame:
    """
    Effet d'UNE variable : on garde le cas actuel et on ne fait varier que « colonne »
    sur toute sa plage. Renvoie un tableau « valeur testée » / « prediction » / « valeur ».
    """
    grille = grille_valeurs(df, colonne, resultats["roles"][colonne])
    lignes = [actuel | {colonne: v} for v in grille]
    effet = predire_cas(resultats, cle_modele, lignes, classe)
    effet.insert(0, "valeur testée", grille)
    return effet


def fiabilite(resultats: dict, cle_modele: str) -> dict:
    """Verdict (fiable / moyen / peu fiable) du modèle UTILISÉ pour simuler, pas seulement du meilleur."""
    nom_score = NOM_SCORE[resultats["tache"]]
    modele = modele_par_cle(resultats, cle_modele)
    reference = resultats["modeles"][0]  # la référence naïve est toujours le premier modèle
    return juger(resultats["tache"], nom_score, modele["nom"], modele["metriques"][nom_score],
                 reference["metriques"][nom_score])
