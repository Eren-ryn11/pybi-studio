"""
Examen de la qualité des données (lecture seule : rien n'est modifié).

Ce module ne dépend PAS de Streamlit. Il répond à trois questions :
- quels sont les problèmes du dataset ? (detecter_problemes)
- quelle est sa note de qualité sur 100 ? (calculer_score)
- que contient chaque colonne ? (resumer_colonnes, statistiques_numeriques)
"""

import pandas as pd

from modules.types_colonnes import detecter_type


# Au-delà de ces pourcentages de valeurs manquantes, le problème est jugé plus grave.
SEUIL_MANQUANTS_MOYEN = 5
SEUIL_MANQUANTS_ELEVE = 30

# Ordre d'affichage des problèmes : les plus graves d'abord.
ORDRE_GRAVITE = {"Élevée": 0, "Moyenne": 1, "Faible": 2}

# Problèmes de « contenu » : ils comptent dans la note de cohérence.
# (Les valeurs manquantes et les doublons ont leur propre note.)
PROBLEMES_DE_COHERENCE = {"Colonne vide", "Colonne constante", "Nombres écrits en texte",
                          "Dates écrites en texte", "Valeurs aberrantes", "Textes incohérents"}


# ---------------------------------------------------------------------------
# Petites fonctions de base
# ---------------------------------------------------------------------------

def est_numerique(serie: pd.Series) -> bool:
    """Vrai pour une colonne de nombres (les booléens sont exclus)."""
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def est_texte(serie: pd.Series) -> bool:
    """Vrai pour une colonne de texte."""
    return pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie)


def bornes_iqr(serie: pd.Series) -> tuple[float, float] | None:
    """
    Méthode IQR : renvoie (borne basse, borne haute).
    Une valeur en dehors de ces bornes est considérée comme aberrante.

        Q1 = valeur sous laquelle se trouvent 25 % des données
        Q3 = valeur sous laquelle se trouvent 75 % des données
        IQR = Q3 - Q1   (l'étendue de la « moitié centrale » des données)
        bornes = [Q1 - 1,5 × IQR ; Q3 + 1,5 × IQR]

    Renvoie None si la méthode ne s'applique pas (pas un nombre,
    trop peu de valeurs, ou IQR nul car les valeurs centrales sont identiques).
    """
    if not est_numerique(serie):
        return None
    valeurs = serie.dropna()
    if len(valeurs) < 4:
        return None
    q1 = valeurs.quantile(0.25)
    q3 = valeurs.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return None
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def masque_aberrantes(serie: pd.Series) -> pd.Series:
    """Renvoie True pour chaque valeur aberrante (False pour les cellules vides)."""
    bornes = bornes_iqr(serie)
    if bornes is None:
        return pd.Series(False, index=serie.index)
    bas, haut = bornes
    return (serie < bas) | (serie > haut)


def nettoyer_texte(serie: pd.Series) -> pd.Series:
    """Enlève les espaces au début/à la fin et remplace les espaces multiples par un seul."""
    return serie.str.strip().str.replace(r"\s+", " ", regex=True)


def variantes_texte(serie: pd.Series) -> list[list[str]]:
    """
    Trouve les valeurs écrites de plusieurs façons, ex. ["Oran", "oran ", "ORAN"].
    Deux valeurs sont des variantes si elles deviennent identiques une fois
    les espaces nettoyés et tout mis en minuscules.
    """
    if not est_texte(serie):
        return []
    valeurs = serie.dropna().astype(str)
    if valeurs.empty:
        return []
    cle = nettoyer_texte(valeurs).str.lower()
    groupes = valeurs.groupby(cle).unique()
    return [list(groupe) for groupe in groupes if len(groupe) > 1]


def nb_espaces_superflus(serie: pd.Series) -> int:
    """Nombre de valeurs texte qui contiennent des espaces en trop."""
    if not est_texte(serie):
        return 0
    valeurs = serie.dropna().astype(str)
    return int((valeurs != nettoyer_texte(valeurs)).sum())


def format_nombre(valeur: float) -> str:
    """Affiche un nombre de façon lisible : 1234.5 -> "1 234,5"."""
    return f"{valeur:,.2f}".replace(",", " ").replace(".", ",").rstrip("0").rstrip(",")


# ---------------------------------------------------------------------------
# Détection des problèmes
# ---------------------------------------------------------------------------

def nouveau_probleme(colonne, type_probleme, gravite, explication, action) -> dict:
    """Un problème = un petit dictionnaire, facile à afficher (et à donner plus tard à l'assistant IA)."""
    return {
        "colonne": colonne,          # None si le problème concerne tout le dataset
        "type": type_probleme,
        "gravite": gravite,          # "Élevée", "Moyenne" ou "Faible"
        "explication": explication,
        "action": action,
    }


def problemes_colonne(df: pd.DataFrame, colonne: str) -> list[dict]:
    """Liste les problèmes d'une seule colonne."""
    serie = df[colonne]
    problemes = []
    nb_manquants = int(serie.isna().sum())
    pct_manquants = 100 * nb_manquants / max(len(serie), 1)

    # 1) Colonne entièrement vide : inutile d'aller plus loin
    if nb_manquants == len(serie):
        problemes.append(nouveau_probleme(
            colonne, "Colonne vide", "Élevée",
            "Cette colonne ne contient aucune valeur.",
            "Supprimer la colonne (Préparation → Supprimer une colonne).",
        ))
        return problemes

    # 2) Colonne constante : une seule valeur différente
    if serie.nunique(dropna=True) == 1:
        valeur = serie.dropna().iloc[0]
        problemes.append(nouveau_probleme(
            colonne, "Colonne constante", "Faible",
            f"Toutes les valeurs sont identiques (« {valeur} ») : la colonne n'apporte "
            "aucune information pour comparer ou prédire.",
            "Supprimer la colonne si elle n'est pas utile (Préparation → Supprimer une colonne).",
        ))

    # 3) Valeurs manquantes
    if nb_manquants > 0:
        if pct_manquants >= SEUIL_MANQUANTS_ELEVE:
            gravite = "Élevée"
        elif pct_manquants >= SEUIL_MANQUANTS_MOYEN:
            gravite = "Moyenne"
        else:
            gravite = "Faible"

        if pct_manquants >= 50:
            action = "Plus de la moitié des valeurs manquent : envisager de supprimer la colonne."
        elif est_numerique(serie):
            action = ("Remplacer par la médiane (peu sensible aux valeurs extrêmes) "
                      "ou supprimer les lignes concernées (Préparation → Valeurs manquantes).")
        else:
            action = ("Remplacer par la valeur la plus fréquente ou par une valeur comme « Inconnu » "
                      "(Préparation → Valeurs manquantes).")
        problemes.append(nouveau_probleme(
            colonne, "Valeurs manquantes", gravite,
            f"{nb_manquants} cellule(s) vide(s), soit {format_nombre(round(pct_manquants, 1))} % de la colonne. "
            "Les calculs (moyennes, graphiques, Machine Learning) les ignorent ou échouent.",
            action,
        ))

    # 4) Nombres ou dates enregistrés comme du texte
    type_detecte = detecter_type(serie)
    if est_texte(serie) and type_detecte == "Nombre (écrit en texte)":
        exemple = serie.dropna().iloc[0]
        problemes.append(nouveau_probleme(
            colonne, "Nombres écrits en texte", "Moyenne",
            f"Les valeurs sont des nombres mais enregistrées comme du texte (ex. « {exemple} ») : "
            "impossible de calculer une moyenne ou de les placer sur un axe numérique.",
            "Convertir en nombre (Préparation → Changer le type → Nombre décimal).",
        ))
    if est_texte(serie) and type_detecte == "Date":
        exemple = serie.dropna().iloc[0]
        problemes.append(nouveau_probleme(
            colonne, "Dates écrites en texte", "Moyenne",
            f"Les dates sont enregistrées comme du texte (ex. « {exemple} ») : "
            "impossible de les trier dans l'ordre chronologique ou de regrouper par mois.",
            "Convertir en date (Préparation → Changer le type → Date).",
        ))

    # 5) Valeurs aberrantes (méthode IQR)
    nb_aberrantes = int(masque_aberrantes(serie).sum())
    if nb_aberrantes > 0:
        bas, haut = bornes_iqr(serie)
        pct = 100 * nb_aberrantes / (len(serie) - nb_manquants)
        problemes.append(nouveau_probleme(
            colonne, "Valeurs aberrantes", "Moyenne" if pct >= 5 else "Faible",
            f"{nb_aberrantes} valeur(s) très éloignée(s) des autres, en dehors de l'intervalle "
            f"[{format_nombre(bas)} ; {format_nombre(haut)}] "
            f"(min. observé : {format_nombre(serie.min())}, max. : {format_nombre(serie.max())}). "
            "Il peut s'agir d'une erreur de saisie ou d'un cas réel exceptionnel.",
            "Vérifier ces valeurs, puis les plafonner (garde la ligne) ou supprimer les lignes "
            "(Préparation → Valeurs aberrantes).",
        ))

    # 6) Textes incohérents (espaces en trop, majuscules différentes)
    variantes = variantes_texte(serie)
    nb_espaces = nb_espaces_superflus(serie)
    if variantes or nb_espaces:
        if variantes:
            exemple = ", ".join(f"« {v} »" for v in variantes[0][:4])
            detail = (f"{len(variantes)} valeur(s) écrite(s) de plusieurs façons, ex. {exemple}. "
                      "Elles seront comptées comme des catégories différentes.")
        else:
            detail = f"{nb_espaces} valeur(s) contiennent des espaces en trop."
        problemes.append(nouveau_probleme(
            colonne, "Textes incohérents", "Moyenne", detail,
            "Harmoniser les textes (Préparation → Harmoniser les textes).",
        ))

    return problemes


def detecter_problemes(df: pd.DataFrame) -> list[dict]:
    """Liste tous les problèmes du dataset, des plus graves aux moins graves."""
    problemes = []

    nb_doublons = int(df.duplicated().sum())
    if nb_doublons > 0:
        problemes.append(nouveau_probleme(
            None, "Lignes en double", "Élevée" if nb_doublons / len(df) >= 0.05 else "Moyenne",
            f"{nb_doublons} ligne(s) sont des copies exactes d'une autre ligne. "
            "Elles comptent plusieurs fois la même information et faussent les totaux et les moyennes.",
            "Supprimer les doublons (Préparation → Supprimer les doublons).",
        ))

    for colonne in df.columns:
        problemes.extend(problemes_colonne(df, colonne))

    return sorted(problemes, key=lambda p: ORDRE_GRAVITE[p["gravite"]])


# ---------------------------------------------------------------------------
# Score de qualité
# ---------------------------------------------------------------------------

def calculer_score(df: pd.DataFrame, problemes: list[dict]) -> dict:
    """
    Score sur 100 = moyenne de trois notes sur 100 :
    - Complétude : % de cellules remplies
    - Unicité    : % de lignes qui ne sont pas des doublons
    - Cohérence  : % de colonnes sans anomalie de contenu
                   (aberrantes, textes incohérents, constante, vide, mauvais type)
    """
    nb_cellules = df.shape[0] * df.shape[1]
    nb_vides = int(df.isna().sum().sum())
    nb_doublons = int(df.duplicated().sum())
    colonnes_anomalie = {p["colonne"] for p in problemes if p["type"] in PROBLEMES_DE_COHERENCE}

    completude = 100 * (1 - nb_vides / max(nb_cellules, 1))
    unicite = 100 * (1 - nb_doublons / max(len(df), 1))
    coherence = 100 * (1 - len(colonnes_anomalie) / max(df.shape[1], 1))

    return {
        "score": round((completude + unicite + coherence) / 3),
        "completude": completude,
        "unicite": unicite,
        "coherence": coherence,
        # détails, pour afficher la formule avec les vrais chiffres
        "nb_cellules": nb_cellules,
        "nb_vides": nb_vides,
        "nb_lignes": len(df),
        "nb_doublons": nb_doublons,
        "nb_colonnes": df.shape[1],
        "nb_colonnes_anomalie": len(colonnes_anomalie),
    }


# ---------------------------------------------------------------------------
# Description des colonnes
# ---------------------------------------------------------------------------

def resumer_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par colonne : type, manquants, valeurs uniques, valeur la plus fréquente, aberrantes."""
    lignes = []
    for colonne in df.columns:
        serie = df[colonne]
        non_vides = serie.dropna()
        lignes.append({
            "Colonne": colonne,
            "Type détecté": detecter_type(serie),
            "Manquants": int(serie.isna().sum()),
            "% manquants": 100 * serie.isna().mean() if len(serie) else 0.0,
            "Valeurs uniques": int(serie.nunique()),
            "Plus fréquente": str(non_vides.mode().iloc[0]) if not non_vides.empty else "",
            "Aberrantes": int(masque_aberrantes(serie).sum()),
        })
    return pd.DataFrame(lignes)


def statistiques_numeriques(df: pd.DataFrame) -> pd.DataFrame:
    """Statistiques des colonnes de nombres : min, max, moyenne, médiane, écart-type."""
    lignes = []
    for colonne in df.columns:
        serie = df[colonne]
        if not est_numerique(serie) or serie.dropna().empty:
            continue
        lignes.append({
            "Colonne": colonne,
            "Minimum": serie.min(),
            "Maximum": serie.max(),
            "Moyenne": serie.mean(),
            "Médiane": serie.median(),
            "Écart-type": serie.std(),
        })
    return pd.DataFrame(lignes)
