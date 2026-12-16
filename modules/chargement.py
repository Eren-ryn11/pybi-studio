"""
Chargement des fichiers de données (CSV, Excel et JSON).

Ce module ne dépend PAS de Streamlit : il reçoit le contenu brut d'un
fichier (des octets) et renvoie un tableau pandas (DataFrame).
On peut donc le tester ou le réutiliser sans lancer l'interface.
"""

import io
from pathlib import Path

import pandas as pd

from modules.json_import import ErreurJSON, lire_json


# Encodages essayés dans l'ordre. "latin-1" accepte n'importe quel octet,
# il sert donc de dernier recours.
ENCODAGES_A_ESSAYER = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]

# Séparateurs de colonnes les plus courants dans les fichiers CSV.
SEPARATEURS_POSSIBLES = [",", ";", "\t", "|"]

EXTENSIONS_CSV = (".csv", ".txt")
EXTENSIONS_EXCEL = (".xlsx",)
EXTENSIONS_JSON = (".json", ".jsonl")
EXTENSIONS_ACCEPTEES = EXTENSIONS_CSV + EXTENSIONS_EXCEL + EXTENSIONS_JSON

# Noms lisibles des séparateurs (pour les afficher à l'utilisateur).
NOMS_SEPARATEURS = {",": "virgule", ";": "point-virgule", "\t": "tabulation", "|": "barre verticale"}


class ErreurChargement(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


# ---------------------------------------------------------------------------
# Détection automatique
# ---------------------------------------------------------------------------

def detecter_encodage(contenu: bytes) -> str:
    """Renvoie le premier encodage capable de lire le fichier sans erreur."""
    for encodage in ENCODAGES_A_ESSAYER:
        try:
            contenu.decode(encodage)
            return encodage
        except UnicodeDecodeError:
            continue  # cet encodage ne convient pas, on essaie le suivant
    return "latin-1"


def detecter_separateur(texte: str) -> str:
    """
    Devine le séparateur en regardant la première ligne (les en-têtes).
    On choisit le séparateur qui y apparaît le plus souvent.
    """
    lignes = texte.splitlines()
    premiere_ligne = lignes[0] if lignes else ""

    comptes = {sep: premiere_ligne.count(sep) for sep in SEPARATEURS_POSSIBLES}
    meilleur = max(comptes, key=comptes.get)

    # Aucun séparateur trouvé : le fichier n'a qu'une colonne, on garde la virgule.
    if comptes[meilleur] == 0:
        return ","
    return meilleur


# ---------------------------------------------------------------------------
# Lecture des fichiers
# ---------------------------------------------------------------------------

def lire_csv(contenu: bytes) -> tuple[pd.DataFrame, dict]:
    """Lit un CSV en détectant l'encodage et le séparateur."""
    encodage = detecter_encodage(contenu)
    texte = contenu.decode(encodage)
    separateur = detecter_separateur(texte)

    # Convention française : avec le point-virgule, les décimales utilisent
    # souvent la virgule (ex. 12,5). On l'indique à pandas.
    decimale = "," if separateur == ";" else "."

    try:
        df = pd.read_csv(io.StringIO(texte), sep=separateur, decimal=decimale)
    except pd.errors.EmptyDataError:
        raise ErreurChargement("Le fichier ne contient aucune donnée.")
    except pd.errors.ParserError as erreur:
        raise ErreurChargement(
            "Certaines lignes n'ont pas le même nombre de colonnes que l'en-tête. "
            f"Vérifiez le fichier (détail : {str(erreur).strip()})."
        )

    infos = {
        "format": "CSV",
        "encodage": encodage,
        "separateur": NOMS_SEPARATEURS.get(separateur, separateur),
    }
    return df, infos


def lister_feuilles(contenu: bytes) -> list[str]:
    """Renvoie la liste des feuilles d'un classeur Excel."""
    try:
        return pd.ExcelFile(io.BytesIO(contenu)).sheet_names
    except Exception:
        raise ErreurChargement(
            "Ce fichier Excel est illisible ou endommagé. "
            "Essayez de l'ouvrir puis de le réenregistrer au format .xlsx."
        )


def lire_excel(contenu: bytes, feuille: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Lit une feuille d'un fichier Excel (.xlsx). Par défaut : la première."""
    feuilles = lister_feuilles(contenu)
    if not feuilles:
        raise ErreurChargement("Le classeur Excel ne contient aucune feuille.")
    if feuille is None:
        feuille = feuilles[0]

    try:
        df = pd.read_excel(io.BytesIO(contenu), sheet_name=feuille)
    except Exception as erreur:
        raise ErreurChargement(f"Impossible de lire la feuille « {feuille} » ({erreur}).")

    infos = {"format": "Excel", "feuille": feuille}
    return df, infos


def charger_fichier(nom_fichier: str, contenu: bytes, feuille: str | None = None,
                    options_json: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Point d'entrée principal : charge n'importe quel fichier accepté.

    Renvoie (df, infos) où infos contient les détails de lecture
    (encodage, séparateur, feuille, chemin JSON...) et une liste d'avertissements.
    options_json : chemin, profondeur et traitement des listes (voir modules/json_import.py).
    Lève ErreurChargement avec un message clair en cas de problème.
    """
    extension = Path(nom_fichier).suffix.lower()

    if extension == ".xls":
        raise ErreurChargement(
            "L'ancien format Excel .xls n'est pas pris en charge. "
            "Ouvrez le fichier dans Excel et enregistrez-le en .xlsx."
        )
    if extension not in EXTENSIONS_ACCEPTEES:
        raise ErreurChargement(
            f"Format « {extension or 'inconnu'} » non pris en charge. "
            f"Formats acceptés : {', '.join(EXTENSIONS_ACCEPTEES)}."
        )
    if not contenu or not contenu.strip():
        raise ErreurChargement("Le fichier est vide.")

    if extension in EXTENSIONS_EXCEL:
        df, infos = lire_excel(contenu, feuille)
    elif extension in EXTENSIONS_JSON:
        try:
            df, infos = lire_json(contenu, nom_fichier, options_json)
        except ErreurJSON as erreur:
            raise ErreurChargement(str(erreur))
    else:
        df, infos = lire_csv(contenu)

    if df.shape[1] == 0 or df.shape[0] == 0:
        raise ErreurChargement("Le fichier a été lu mais ne contient aucune ligne de données.")

    # Noms de colonnes : toujours du texte, sans espaces au début ou à la fin.
    df.columns = [str(nom).strip() for nom in df.columns]

    # Avertissements : le fichier est lu, mais quelque chose semble suspect.
    infos["avertissements"] = []
    if df.shape[1] == 1:
        infos["avertissements"].append(
            "Une seule colonne a été trouvée. Si votre fichier en contient plusieurs, "
            "le séparateur n'a peut-être pas été reconnu."
        )
    if any(nom.startswith("Unnamed") for nom in df.columns):
        infos["avertissements"].append(
            "Certaines colonnes n'ont pas de nom (« Unnamed »). "
            "La première ligne du fichier ne contient peut-être pas les en-têtes."
        )

    return df, infos


def lister_exemples(dossier: str | Path) -> list[Path]:
    """Renvoie les fichiers d'exemple (CSV / Excel / JSON) présents dans un dossier."""
    dossier = Path(dossier)
    if not dossier.exists():
        return []
    # CSV et Excel d'abord (l'exemple proposé par défaut ne change pas), puis les JSON
    fichiers = [f for f in dossier.iterdir() if f.suffix.lower() in EXTENSIONS_ACCEPTEES]
    return sorted(fichiers, key=lambda f: (f.suffix.lower() in EXTENSIONS_JSON, f.name))
