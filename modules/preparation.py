"""
Préparation (nettoyage) des données.

Ce module ne dépend PAS de Streamlit.

Principe : chaque action est décrite par un simple dictionnaire, appelé « étape ».
    {"action": "supprimer_doublons"}
    {"action": "valeurs_manquantes", "colonne": "Âge", "methode": "mediane"}
    {"action": "renommer", "colonne": "Prix", "nouveau_nom": "Prix (€)"}

Une préparation complète = une liste d'étapes. Pour obtenir les données
préparées, on part des données ORIGINALES et on rejoue les étapes une par une
(fonction rejouer). Les données originales ne sont donc jamais modifiées,
et la liste d'étapes pourra être sauvegardée puis rejouée sur un autre fichier.

Toutes les fonctions renvoient un NOUVEAU tableau : elles ne modifient jamais
celui qu'elles reçoivent. Elles conservent l'index d'origine des lignes,
ce qui permet de comparer « avant / après » ligne par ligne.
"""

import math

import pandas as pd

from modules.qualite import bornes_iqr, est_numerique, est_texte, masque_aberrantes, nettoyer_texte


class ErreurPreparation(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


# Noms lisibles des choix proposés à l'utilisateur.
METHODES_MANQUANTS = {
    "supprimer": "Supprimer les lignes concernées",
    "moyenne": "Remplacer par la moyenne",
    "mediane": "Remplacer par la médiane",
    "plus_frequente": "Remplacer par la valeur la plus fréquente",
    "valeur": "Remplacer par une valeur saisie",
}
CASSES = {
    "plus_frequente": "Garder l'écriture la plus fréquente",
    "minuscules": "tout en minuscules",
    "majuscules": "TOUT EN MAJUSCULES",
    "titre": "Majuscule En Début De Mot",
}
METHODES_ABERRANTES = {
    "garder": "Garder (ne rien changer)",
    "plafonner": "Plafonner aux bornes (garde les lignes)",
    "supprimer": "Supprimer les lignes concernées",
}
TYPES = {
    "nombre": "Nombre décimal",
    "entier": "Nombre entier",
    "texte": "Texte",
    "date": "Date",
}


# ---------------------------------------------------------------------------
# Options proposées selon le type de colonne
# ---------------------------------------------------------------------------

def methodes_manquants_possibles(serie: pd.Series) -> list[str]:
    """Pas de moyenne ni de médiane sur du texte."""
    if est_numerique(serie):
        return ["supprimer", "moyenne", "mediane", "plus_frequente", "valeur"]
    return ["supprimer", "plus_frequente", "valeur"]


def types_possibles(serie: pd.Series) -> list[str]:
    """Types vers lesquels on peut convertir une colonne (sauf son type actuel)."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return ["texte"]
    if est_numerique(serie):
        if pd.api.types.is_integer_dtype(serie):
            return ["nombre", "texte"]
        return ["entier", "texte"]
    # Colonne de texte (ou mélangée) : on peut tenter toutes les conversions
    return ["nombre", "entier", "date"]


# ---------------------------------------------------------------------------
# Les actions (une fonction par action)
# ---------------------------------------------------------------------------

def verifier_colonne(df: pd.DataFrame, colonne: str):
    """Erreur claire si la colonne n'existe pas (ex. renommée ou supprimée avant)."""
    if colonne not in df.columns:
        raise ErreurPreparation(f"La colonne « {colonne} » n'existe pas (ou plus) dans les données.")


def supprimer_doublons(df: pd.DataFrame) -> pd.DataFrame:
    """Garde la première ligne de chaque groupe de lignes identiques."""
    return df.drop_duplicates()


def traiter_manquants(df: pd.DataFrame, colonne: str, methode: str, valeur=None) -> pd.DataFrame:
    """Supprime ou remplace les cellules vides d'une colonne."""
    verifier_colonne(df, colonne)
    serie = df[colonne]
    if methode not in methodes_manquants_possibles(serie):
        raise ErreurPreparation(f"La méthode « {METHODES_MANQUANTS.get(methode, methode)} » "
                                f"n'est pas possible sur la colonne « {colonne} ».")

    if methode == "supprimer":
        return df.dropna(subset=[colonne])

    if serie.dropna().empty:
        raise ErreurPreparation(f"La colonne « {colonne} » est entièrement vide : "
                                "impossible de calculer une valeur de remplacement.")

    if methode == "moyenne":
        remplacement = serie.mean()
    elif methode == "mediane":
        remplacement = serie.median()
    elif methode == "plus_frequente":
        remplacement = serie.mode().iloc[0]
    else:  # "valeur"
        remplacement = convertir_saisie(serie, valeur)

    resultat = df.copy()
    resultat[colonne] = serie.fillna(remplacement)
    return resultat


def convertir_saisie(serie: pd.Series, valeur) -> object:
    """Convertit la valeur tapée par l'utilisateur dans le type de la colonne."""
    if valeur is None or str(valeur).strip() == "":
        raise ErreurPreparation("Saisissez une valeur de remplacement.")
    texte = str(valeur).strip()

    if est_numerique(serie):
        try:
            return float(texte.replace(",", "."))
        except ValueError:
            raise ErreurPreparation(f"La colonne contient des nombres : « {texte} » n'est pas un nombre.")
    if pd.api.types.is_datetime64_any_dtype(serie):
        date = pd.to_datetime(texte, errors="coerce", dayfirst=True)
        if pd.isna(date):
            raise ErreurPreparation(f"« {texte} » n'est pas une date valide (ex. 15/03/2024).")
        return date
    return texte


def harmoniser_texte(df: pd.DataFrame, colonne: str, casse: str = "plus_frequente") -> pd.DataFrame:
    """
    Nettoie les espaces en trop, puis unifie l'écriture :
    - "plus_frequente" : chaque groupe de variantes ("Oran", "oran ", "ORAN")
      prend l'écriture la plus fréquente du groupe,
    - ou bien minuscules / majuscules / majuscule en début de mot.
    """
    verifier_colonne(df, colonne)
    if not est_texte(df[colonne]):
        raise ErreurPreparation(f"La colonne « {colonne} » ne contient pas de texte.")

    # On ne travaille que sur les cellules remplies, converties en texte.
    valeurs = df[colonne].dropna().astype(str)
    propres = nettoyer_texte(valeurs)

    if casse == "minuscules":
        propres = propres.str.lower()
    elif casse == "majuscules":
        propres = propres.str.upper()
    elif casse == "titre":
        propres = propres.str.title()
    else:  # "plus_frequente"
        cle = propres.str.lower()
        # Pour chaque clé (ex. "oran"), l'écriture la plus fréquente (ex. "Oran")
        ecriture_preferee = propres.groupby(cle).agg(lambda groupe: groupe.value_counts().index[0])
        propres = cle.map(ecriture_preferee)

    resultat = df.copy()
    resultat.loc[propres.index, colonne] = propres
    return resultat


def traiter_aberrantes(df: pd.DataFrame, colonne: str, methode: str) -> pd.DataFrame:
    """Garde, plafonne ou supprime les valeurs aberrantes (méthode IQR)."""
    verifier_colonne(df, colonne)
    bornes = bornes_iqr(df[colonne])
    if bornes is None:
        raise ErreurPreparation(f"La méthode IQR ne s'applique pas à la colonne « {colonne} ».")

    if methode == "garder":
        return df.copy()
    if methode == "supprimer":
        return df[~masque_aberrantes(df[colonne])]
    if methode == "plafonner":
        bas, haut = bornes
        # Colonne d'entiers (ex. un âge) : bornes arrondies vers l'intérieur pour rester entier
        if pd.api.types.is_integer_dtype(df[colonne]):
            bas, haut = math.ceil(bas), math.floor(haut)
        resultat = df.copy()
        resultat[colonne] = df[colonne].clip(lower=bas, upper=haut)
        return resultat
    raise ErreurPreparation(f"Méthode inconnue : {methode}")


def changer_type(df: pd.DataFrame, colonne: str, nouveau_type: str) -> pd.DataFrame:
    """
    Convertit une colonne. Les valeurs impossibles à convertir deviennent
    des cellules vides (l'aperçu les compte avant d'appliquer).
    """
    verifier_colonne(df, colonne)
    serie = df[colonne]

    if nouveau_type in ("nombre", "entier"):
        if not est_numerique(serie):
            # "1 200,5" -> "1200.5" pour que Python le comprenne
            serie = serie.astype(str).str.replace(" ", "", regex=False).str.replace(",", ".", regex=False)
        serie = pd.to_numeric(serie, errors="coerce")
        if nouveau_type == "entier":
            serie = serie.round().astype("Int64")  # "Int64" accepte les cellules vides
    elif nouveau_type == "texte":
        serie = serie.astype(str)
    elif nouveau_type == "date":
        if est_numerique(serie):
            raise ErreurPreparation("Une colonne de nombres ne peut pas être convertie en date.")
        serie = pd.to_datetime(serie, errors="coerce", format="mixed", dayfirst=True)
    else:
        raise ErreurPreparation(f"Type inconnu : {nouveau_type}")

    resultat = df.copy()
    resultat[colonne] = serie
    return resultat


def renommer(df: pd.DataFrame, colonne: str, nouveau_nom: str) -> pd.DataFrame:
    """Change le nom d'une colonne."""
    verifier_colonne(df, colonne)
    nouveau_nom = str(nouveau_nom).strip()
    if not nouveau_nom:
        raise ErreurPreparation("Le nouveau nom ne peut pas être vide.")
    if nouveau_nom != colonne and nouveau_nom in df.columns:
        raise ErreurPreparation(f"Une colonne s'appelle déjà « {nouveau_nom} ».")
    return df.rename(columns={colonne: nouveau_nom})


def supprimer_colonne(df: pd.DataFrame, colonne: str) -> pd.DataFrame:
    """Supprime une colonne (il doit en rester au moins une)."""
    verifier_colonne(df, colonne)
    if df.shape[1] == 1:
        raise ErreurPreparation("Impossible de supprimer la dernière colonne du dataset.")
    return df.drop(columns=[colonne])


# Correspondance : nom de l'action dans l'étape -> fonction qui l'exécute.
ACTIONS = {
    "supprimer_doublons": supprimer_doublons,
    "valeurs_manquantes": traiter_manquants,
    "harmoniser_texte": harmoniser_texte,
    "valeurs_aberrantes": traiter_aberrantes,
    "changer_type": changer_type,
    "renommer": renommer,
    "supprimer_colonne": supprimer_colonne,
}


# ---------------------------------------------------------------------------
# Appliquer, rejouer, décrire
# ---------------------------------------------------------------------------

def appliquer_etape(df: pd.DataFrame, etape: dict) -> pd.DataFrame:
    """
    Exécute UNE étape et renvoie le nouveau tableau.
    Exemple : {"action": "renommer", "colonne": "A", "nouveau_nom": "B"}
              appelle renommer(df, colonne="A", nouveau_nom="B").
    """
    if etape.get("action") not in ACTIONS:
        raise ErreurPreparation(f"Action inconnue : {etape.get('action')}")
    fonction = ACTIONS[etape["action"]]
    parametres = {cle: valeur for cle, valeur in etape.items() if cle != "action"}
    resultat = fonction(df, **parametres)

    if resultat.empty:
        raise ErreurPreparation("Cette action supprimerait toutes les lignes : elle n'est pas appliquée.")
    return resultat


def rejouer(df_original: pd.DataFrame, etapes: list[dict]) -> pd.DataFrame:
    """Repart des données originales et applique toutes les étapes dans l'ordre."""
    df = df_original.copy()
    for etape in etapes:
        df = appliquer_etape(df, etape)
    return df


def rejouer_tolerant(df_original: pd.DataFrame, etapes: list[dict]) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """
    Comme rejouer, mais une étape impossible (ex. colonne absente d'un autre dataset)
    est ignorée au lieu de tout arrêter.
    Renvoie (données, étapes réellement appliquées, messages sur les étapes ignorées).
    """
    df = df_original.copy()
    appliquees, messages = [], []
    for etape in etapes:
        try:
            df = appliquer_etape(df, etape)
            appliquees.append(etape)
        except (ErreurPreparation, KeyError, TypeError) as erreur:
            messages.append(f"Étape ignorée ({decrire_etape_sure(etape)}) : {erreur}")
    return df, appliquees, messages


def decrire_etape_sure(etape: dict) -> str:
    """decrire_etape, sans planter sur une étape mal formée (fichier modifié à la main)."""
    try:
        return decrire_etape(etape)
    except (KeyError, TypeError):
        return str(etape)


def decrire_etape(etape: dict) -> str:
    """Phrase lisible pour l'historique."""
    action = etape["action"]
    colonne = etape.get("colonne")
    if action == "supprimer_doublons":
        return "Suppression des lignes en double"
    if action == "valeurs_manquantes":
        texte = f"« {colonne} » : valeurs manquantes → {METHODES_MANQUANTS[etape['methode']].lower()}"
        if etape["methode"] == "valeur":
            texte += f" (« {etape['valeur']} »)"
        return texte
    if action == "harmoniser_texte":
        return f"« {colonne} » : textes harmonisés ({CASSES[etape['casse']].lower()})"
    if action == "valeurs_aberrantes":
        return f"« {colonne} » : valeurs aberrantes → {METHODES_ABERRANTES[etape['methode']].lower()}"
    if action == "changer_type":
        return f"« {colonne} » converti en {TYPES[etape['nouveau_type']].lower()}"
    if action == "renommer":
        return f"« {colonne} » renommé en « {etape['nouveau_nom']} »"
    if action == "supprimer_colonne":
        return f"Colonne « {colonne} » supprimée"
    return str(etape)


# ---------------------------------------------------------------------------
# Aperçu de l'effet d'une étape (avant de l'appliquer)
# ---------------------------------------------------------------------------

def compter_cellules_modifiees(avant: pd.Series, apres: pd.Series) -> pd.Series:
    """
    Renvoie True pour chaque cellule dont la valeur a changé.
    Deux nombres sont comparés comme des nombres (1 et 1.0 sont égaux).
    Sinon on compare les textes affichés, ce qui permet de comparer des types
    différents (ex. "6,2" en texte et 6.2 en nombre). Deux cellules vides sont égales.
    """
    les_deux_vides = avant.isna() & apres.isna()
    if est_numerique(avant) and est_numerique(apres):
        differentes = (avant != apres).fillna(True)
    else:
        differentes = avant.astype(str) != apres.astype(str)
    return ~les_deux_vides & differentes


def en_texte(serie: pd.Series) -> pd.Series:
    """Valeurs en texte pour l'affichage, avec « (vide) » pour les cellules vides."""
    return serie.map(lambda valeur: "(vide)" if pd.isna(valeur) else str(valeur))


def apercu_effet(df: pd.DataFrame, etape: dict) -> dict:
    """
    Calcule ce que changerait l'étape, SANS modifier df.
    Renvoie un dictionnaire avec les nombres de lignes supprimées,
    de cellules modifiées, de cellules vidées, et quelques exemples.
    """
    apres = appliquer_etape(df, etape)

    # Les lignes restantes gardent leur index d'origine : on peut comparer ligne par ligne.
    lignes_communes = apres.index
    avant = df.loc[lignes_communes]

    # Une colonne renommée garde son contenu : on la compare sous son nouveau nom.
    if etape["action"] == "renommer":
        avant = avant.rename(columns={etape["colonne"]: etape["nouveau_nom"]})

    cellules_modifiees = 0
    cellules_videes = 0
    exemples = pd.DataFrame()
    for colonne in apres.columns:
        if colonne not in avant.columns:
            continue
        modifiees = compter_cellules_modifiees(avant[colonne], apres[colonne])
        cellules_modifiees += int(modifiees.sum())
        cellules_videes += int((apres[colonne].isna() & avant[colonne].notna()).sum())
        if colonne == etape.get("colonne") and modifiees.any():
            exemples = pd.DataFrame({
                "Avant": en_texte(avant.loc[modifiees, colonne]),
                "Après": en_texte(apres.loc[modifiees, colonne]),
            }).head(8)

    colonnes_supprimees = [c for c in avant.columns if c not in apres.columns]
    return {
        "lignes_avant": len(df),
        "lignes_apres": len(apres),
        "lignes_supprimees": len(df) - len(apres),
        "cellules_modifiees": cellules_modifiees,
        "cellules_videes": cellules_videes,
        "colonnes_supprimees": colonnes_supprimees,
        "colonne_renommee": etape["action"] == "renommer" and etape["nouveau_nom"] != etape["colonne"],
        "exemples": exemples,
    }


def effet_nul(apercu: dict) -> bool:
    """Vrai si l'étape ne changerait rien."""
    return (apercu["lignes_supprimees"] == 0 and apercu["cellules_modifiees"] == 0
            and not apercu["colonnes_supprimees"] and not apercu["colonne_renommee"])
