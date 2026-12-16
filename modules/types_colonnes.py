"""
Détection du type de chaque colonne, en termes compréhensibles
(« Nombre entier », « Date », « Catégorie »...) plutôt que les types
techniques de pandas (int64, object...).

Aucun nom de colonne n'est codé en dur : tout est déduit des valeurs.
"""

import warnings

import pandas as pd


# Une colonne texte est une « Catégorie » si elle a peu de valeurs différentes.
MAX_VALEURS_CATEGORIE = 20
# Proportion de valeurs qui doivent « ressembler » à un type pour l'adopter.
SEUIL_RESSEMBLANCE = 0.9
# Nombre de valeurs examinées pour les tests (plus rapide sur les gros fichiers).
TAILLE_ECHANTILLON = 500

VALEURS_BOOLEENNES = {"oui", "non", "vrai", "faux", "true", "false", "yes", "no"}

# Forme d'une date : 3 groupes de chiffres séparés par - / ou . (ex. 15/03/2024)
MOTIF_DATE = r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"


def ressemble_a_une_date(texte: pd.Series) -> bool:
    """Vrai si la plupart des valeurs texte ressemblent à des dates."""
    if texte.str.match(MOTIF_DATE).mean() < SEUIL_RESSEMBLANCE:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas avertit quand le format varie
        dates = pd.to_datetime(texte, errors="coerce", format="mixed", dayfirst=True)
    return dates.notna().mean() >= SEUIL_RESSEMBLANCE


def ressemble_a_un_nombre(texte: pd.Series) -> bool:
    """Vrai si la plupart des valeurs texte sont des nombres (ex. "12,5" ou "1 200")."""
    nettoye = texte.str.replace(" ", "", regex=False).str.replace(",", ".", regex=False)
    nombres = pd.to_numeric(nettoye, errors="coerce")
    return nombres.notna().mean() >= SEUIL_RESSEMBLANCE


def detecter_type(serie: pd.Series) -> str:
    """Renvoie le type « humain » d'une colonne."""
    valeurs = serie.dropna()
    if valeurs.empty:
        return "Vide"

    # 1) Types déjà reconnus par pandas à la lecture
    if pd.api.types.is_bool_dtype(serie):
        return "Booléen (Oui/Non)"
    if pd.api.types.is_datetime64_any_dtype(serie):
        return "Date"
    if pd.api.types.is_numeric_dtype(serie):
        if (valeurs % 1 == 0).all():
            return "Nombre entier"
        return "Nombre décimal"

    # 2) Colonne de texte : on regarde ce que contiennent réellement les valeurs
    texte = valeurs.astype(str).str.strip().head(TAILLE_ECHANTILLON)

    if texte.str.lower().isin(VALEURS_BOOLEENNES).all():
        return "Booléen (Oui/Non)"
    if ressemble_a_une_date(texte):
        return "Date"
    if ressemble_a_un_nombre(texte):
        return "Nombre (écrit en texte)"
    if valeurs.nunique() <= MAX_VALEURS_CATEGORIE:
        return "Catégorie"
    return "Texte"


def decrire_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit un tableau récapitulatif : une ligne par colonne du dataset,
    avec son type détecté, ses valeurs manquantes et un exemple de valeur.
    """
    lignes = []
    for nom in df.columns:
        serie = df[nom]
        non_vides = serie.dropna()
        lignes.append({
            "Colonne": nom,
            "Type détecté": detecter_type(serie),
            "Type pandas": str(serie.dtype),
            "Valeurs manquantes": int(serie.isna().sum()),
            "Valeurs uniques": int(serie.nunique()),
            "Exemple": str(non_vides.iloc[0]) if not non_vides.empty else "",
        })
    return pd.DataFrame(lignes)


def role_colonne(serie: pd.Series) -> str:
    """
    Rôle d'une colonne pour les graphiques, filtres et KPI :
    - "date"      : vraie colonne de dates (une date écrite en texte doit d'abord
                    être convertie dans la page Préparation),
    - "nombre"    : nombres (on peut calculer une somme, une moyenne...),
    - "categorie" : tout le reste (texte, oui/non...).
    """
    if pd.api.types.is_datetime64_any_dtype(serie):
        return "date"
    if pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
        return "nombre"
    return "categorie"
