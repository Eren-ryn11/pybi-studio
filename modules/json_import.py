"""
Import des fichiers JSON et JSON Lines (.json, .jsonl).

Ce module ne dépend PAS de Streamlit. Il est appelé par modules/chargement.py (même chaîne que CSV / Excel).

Étapes :
1. decoder        : octets -> texte (utf-8, utf-8-sig, cp1252) ; taille limitée
2. lire_objet     : texte -> objet Python avec le module json (jamais eval / exec), ou une ligne par objet (JSON Lines)
3. chemins_candidats : où se trouvent les enregistrements ? (liste d'objets, dictionnaire de listes,
                    dictionnaire de dictionnaires), à la racine ou plus bas (« data », « data.clients »...)
4. vers_dataframe : les enregistrements du chemin choisi -> tableau, avec les objets imbriqués aplatis
                    en colonnes « adresse.ville » (pandas.json_normalize) et les listes rendues lisibles
"""

import json

import pandas as pd

MAX_OCTETS = 50 * 1024 * 1024    # 50 Mo : au-delà, le navigateur et pandas deviennent trop lents
MAX_PROFONDEUR = 30              # imbrication maximale acceptée (protège contre les fichiers piégés)
PROFONDEUR_RECHERCHE = 4         # profondeur à laquelle on cherche la liste d'enregistrements
ENCODAGES_JSON = ["utf-8-sig", "utf-8", "cp1252"]
SEPARATEUR = "."                 # « adresse » + « ville » -> « adresse.ville »

# Que faire d'une liste dans une cellule (ex. "tags": ["a", "b"])
LISTES = {"garder": "Garder lisible (« a, b, c »)", "compter": "Compter les éléments",
          "deplier": "Déplier en lignes (une ligne par élément)"}

FORMES = {"liste": "liste d'objets", "colonnes": "dictionnaire de listes de même longueur",
          "dictionnaires": "dictionnaire de dictionnaires", "valeurs": "liste de valeurs simples"}


class ErreurJSON(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


# ---------------------------------------------------------------------------
# 1) et 2) Lecture
# ---------------------------------------------------------------------------

def decoder(contenu: bytes) -> tuple[str, str]:
    """Renvoie (texte, encodage). utf-8-sig retire la marque BOM qu'ajoute parfois Windows."""
    if len(contenu) > MAX_OCTETS:
        raise ErreurJSON(f"Fichier trop volumineux ({len(contenu) / 1e6:.0f} Mo, maximum {MAX_OCTETS // 1024 // 1024} Mo).")
    if contenu.startswith(b"\xef\xbb\xbf"):   # marque BOM : de l'UTF-8 enregistré par certains logiciels Windows
        return contenu.decode("utf-8-sig"), "utf-8-sig"
    for encodage in ENCODAGES_JSON[1:]:
        try:
            return contenu.decode(encodage), encodage
        except UnicodeDecodeError:
            continue
    raise ErreurJSON("Encodage non reconnu : le fichier n'est ni en UTF-8 ni en Windows-1252 (cp1252).")


def lire_objet(texte: str, jsonl: bool) -> tuple[object, bool]:
    """
    Renvoie (objet, est_jsonl). Un .json qui contient en fait un objet par ligne est reconnu
    automatiquement comme du JSON Lines. Les erreurs indiquent la ligne et la colonne.
    """
    if not texte.strip():
        raise ErreurJSON("Le fichier est vide.")
    if not jsonl:
        try:
            return json.loads(texte), False
        except json.JSONDecodeError as erreur:
            # « Extra data » sur la 2e ligne : c'est sans doute du JSON Lines
            if erreur.msg != "Extra data":
                raise ErreurJSON(f"JSON invalide à la ligne {erreur.lineno}, colonne {erreur.colno} : "
                                 f"{traduire(erreur.msg)}.")
    lignes = []
    for numero, ligne in enumerate(texte.splitlines(), start=1):
        if not ligne.strip():
            continue
        try:
            lignes.append(json.loads(ligne))
        except json.JSONDecodeError as erreur:
            raise ErreurJSON(f"JSON Lines invalide à la ligne {numero}, colonne {erreur.colno} : "
                             f"{traduire(erreur.msg)}.")
    return lignes, True


def traduire(message: str) -> str:
    """Les messages du module json, en français."""
    return {"Expecting value": "une valeur est attendue",
            "Expecting ',' delimiter": "une virgule est attendue",
            "Expecting ':' delimiter": "deux-points (:) attendus",
            "Expecting property name enclosed in double quotes": "un nom entre guillemets doubles est attendu",
            "Unterminated string starting at": "texte non terminé (guillemet manquant)",
            "Extra data": "données en trop après la fin du JSON",
            "Invalid control character at": "caractère invisible interdit dans un texte"}.get(message, message)


def profondeur(objet) -> int:
    """Imbrication maximale (calculée sans récursion : un fichier très imbriqué ne peut pas faire planter Python)."""
    maximum, a_voir = 0, [(objet, 1)]
    while a_voir:
        valeur, niveau = a_voir.pop()
        if isinstance(valeur, (dict, list)):
            maximum = max(maximum, niveau)
            if niveau > MAX_PROFONDEUR:
                return niveau
            enfants = valeur.values() if isinstance(valeur, dict) else valeur
            a_voir.extend((enfant, niveau + 1) for enfant in enfants)
    return maximum


# ---------------------------------------------------------------------------
# 3) Où sont les enregistrements ?
# ---------------------------------------------------------------------------

def forme(valeur) -> tuple[str, int] | None:
    """(forme, nombre d'enregistrements) si cette valeur ressemble à une table, sinon None."""
    if isinstance(valeur, list) and valeur:
        nb_objets = sum(isinstance(v, dict) for v in valeur)
        if nb_objets >= len(valeur) / 2:
            return "liste", len(valeur)
        if all(not isinstance(v, (dict, list)) for v in valeur):
            return "valeurs", len(valeur)
        return None
    if isinstance(valeur, dict) and len(valeur) >= 2:
        valeurs = list(valeur.values())
        if all(isinstance(v, list) for v in valeurs) and len({len(v) for v in valeurs}) == 1 and valeurs[0]:
            return "colonnes", len(valeurs[0])
        if all(isinstance(v, dict) for v in valeurs):
            return "dictionnaires", len(valeurs)
    return None


def chemins_candidats(objet) -> list[dict]:
    """
    Toutes les tables plausibles, de la plus plausible à la moins plausible :
    d'abord les listes d'objets, puis celles qui ont le plus d'enregistrements, puis les moins profondes.
    chemin = clés séparées par des points (« » = la racine).
    """
    candidats, a_voir = [], [("", objet, 0)]
    while a_voir:
        chemin, valeur, niveau = a_voir.pop(0)
        trouve = forme(valeur)
        if trouve and trouve[0] == "valeurs" and niveau > 0:
            trouve = None   # une liste de valeurs simples plus bas est un attribut (ex. des tags), pas une table
        if trouve:
            candidats.append({"chemin": chemin, "forme": trouve[0], "nb": trouve[1], "niveau": niveau})
        # On cherche aussi plus bas, dans les objets (pas dans les tables déjà trouvées : leurs lignes)
        if isinstance(valeur, dict) and niveau < PROFONDEUR_RECHERCHE and (not trouve or trouve[0] == "dictionnaires"):
            for cle, enfant in valeur.items():
                if isinstance(enfant, (dict, list)):
                    a_voir.append((f"{chemin}.{cle}" if chemin else str(cle), enfant, niveau + 1))
    ordre = {"liste": 0, "colonnes": 1, "dictionnaires": 2, "valeurs": 3}
    # Un dictionnaire de dictionnaires dont un enfant est lui-même une table est probablement une enveloppe
    candidats = [c for c in candidats if not (c["forme"] == "dictionnaires"
                                              and any(d["chemin"].startswith(c["chemin"] + ".") or
                                                      (c["chemin"] == "" and d["chemin"]) for d in candidats
                                                      if d["forme"] in ("liste", "colonnes")))]
    candidats.sort(key=lambda c: (ordre[c["forme"]], -c["nb"], c["niveau"]))
    return candidats


def extraire(objet, chemin: str):
    """La valeur au bout du chemin « data.clients »."""
    valeur = objet
    for cle in [c for c in chemin.split(".") if c] if chemin else []:
        valeur = valeur[cle]
    return valeur


def enregistrements(valeur) -> list[dict]:
    """La table, sous forme d'une liste de dictionnaires (une ligne par dictionnaire)."""
    trouve = forme(valeur)
    if trouve is None:
        raise ErreurJSON("Aucun enregistrement trouvé à cet endroit du fichier (il faut une liste d'objets, "
                         "un dictionnaire de listes ou un dictionnaire de dictionnaires).")
    if trouve[0] == "liste":
        return [v if isinstance(v, dict) else {"valeur": v} for v in valeur]
    if trouve[0] == "valeurs":
        return [{"valeur": v} for v in valeur]
    if trouve[0] == "colonnes":
        cles = list(valeur)
        return [{cle: valeur[cle][i] for cle in cles} for i in range(trouve[1])]
    return [{"cle": str(cle), **contenu} for cle, contenu in valeur.items()]   # dictionnaire de dictionnaires


# ---------------------------------------------------------------------------
# 4) Aplatir
# ---------------------------------------------------------------------------

def niveaux_objets(objet, chemin: str) -> int:
    """
    Combien de niveaux d'objets imbriqués les enregistrements contiennent (0 = aucun objet dans les cellules).
    C'est la profondeur maximale d'aplatissement utile.
    """
    maximum, a_voir = 0, [(ligne, 0) for ligne in enregistrements(extraire(objet, chemin))]
    while a_voir:
        valeur, niveau = a_voir.pop()
        maximum = max(maximum, niveau)
        if isinstance(valeur, dict):
            a_voir.extend((enfant, niveau + 1) for enfant in valeur.values() if isinstance(enfant, dict))
    return maximum


def texte_lisible(valeur) -> str:
    """Une liste ou un objet restés dans une cellule, écrits lisiblement : « a, b, c » ou du JSON compact."""
    if isinstance(valeur, list) and all(not isinstance(v, (dict, list)) for v in valeur):
        return ", ".join("" if v is None else str(v) for v in valeur)
    return json.dumps(valeur, ensure_ascii=False, separators=(", ", ": "))


def colonnes_listes(df: pd.DataFrame) -> list[str]:
    """Les colonnes dont au moins une cellule contient une liste."""
    return [c for c in df.columns if df[c].map(lambda v: isinstance(v, list)).any()]


def colonnes_avec_listes(objet, chemin: str, profondeur_max: int | None = None) -> list[str]:
    """Les colonnes qui contiendront des listes (pour proposer « garder / compter / déplier »)."""
    return colonnes_listes(pd.json_normalize(enregistrements(extraire(objet, chemin)), sep=SEPARATEUR,
                                             max_level=profondeur_max))


def vers_dataframe(objet, chemin: str, profondeur_max: int | None = None, listes: str = "garder",
                   a_deplier: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """
    Renvoie (tableau, messages).
    profondeur_max : combien de niveaux d'objets imbriqués deviennent des colonnes (None = tous).
    listes : « garder », « compter » ou « deplier » ; a_deplier = la colonne de listes à déplier
    (une seule : déplier plusieurs colonnes multiplierait les lignes).
    """
    lignes = enregistrements(extraire(objet, chemin))
    df = pd.json_normalize(lignes, sep=SEPARATEUR, max_level=profondeur_max)
    messages = []
    avec_listes = colonnes_listes(df)
    if listes == "deplier" and avec_listes:
        cible = a_deplier if a_deplier in avec_listes else avec_listes[0]
        avant = len(df)
        df = df.explode(cible, ignore_index=True)
        # Éléments qui sont des objets : on les aplatit aussi (« commandes.montant »)
        if df[cible].map(lambda v: isinstance(v, dict)).any():
            details = pd.json_normalize([v if isinstance(v, dict) else {} for v in df[cible]], sep=SEPARATEUR,
                                        max_level=profondeur_max)
            details.columns = [f"{cible}{SEPARATEUR}{c}" for c in details.columns]
            df = pd.concat([df.drop(columns=cible), details], axis=1)
        messages.append(f"« {cible} » dépliée : {avant} enregistrement(s) → {len(df)} ligne(s).")
    for colonne in colonnes_listes(df):
        if listes == "compter":
            df[colonne] = df[colonne].map(lambda v: len(v) if isinstance(v, list) else (pd.NA if v is None else 1))
            df = df.rename(columns={colonne: f"{colonne} (nombre)"})
        else:
            df[colonne] = df[colonne].map(lambda v: texte_lisible(v) if isinstance(v, list) else v)
    # Objets restés entiers (au-delà de la profondeur choisie) : du JSON lisible
    for colonne in df.columns:
        if df[colonne].map(lambda v: isinstance(v, dict)).any():
            df[colonne] = df[colonne].map(lambda v: texte_lisible(v) if isinstance(v, dict) else v)
    # Types mélangés (ex. 12, "douze", 15) : la colonne devient du texte, exactement comme pandas lirait un CSV
    for colonne in df.columns:
        types = {type(v).__name__ for v in df[colonne] if v is not None and not (isinstance(v, float) and pd.isna(v))}
        if "str" in types and len(types) > 1:
            df[colonne] = df[colonne].map(lambda v: v if v is None or isinstance(v, str) or pd.isna(v) else str(v))
            messages.append(f"« {colonne} » mélange textes et nombres : elle est gardée en texte.")
    df = df.infer_objects()   # colonnes d'objets qui ne contiennent que des nombres -> vrais nombres
    return df.reset_index(drop=True), messages


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def analyser(contenu: bytes, nom_fichier: str) -> dict:
    """
    Lit le fichier et décrit sa structure, SANS construire le tableau (aperçu avant chargement).
    Renvoie {"objet", "encodage", "jsonl", "profondeur", "candidats"}.
    """
    texte, encodage = decoder(contenu)
    objet, jsonl = lire_objet(texte, nom_fichier.lower().endswith(".jsonl"))
    niveau = profondeur(objet)
    if niveau > MAX_PROFONDEUR:
        raise ErreurJSON(f"Fichier trop imbriqué (plus de {MAX_PROFONDEUR} niveaux) : il ne ressemble pas à une table.")
    candidats = chemins_candidats(objet)
    if not candidats and isinstance(objet, dict) and objet and all(isinstance(v, list) for v in objet.values()):
        longueurs = ", ".join(f"{cle} : {len(v)}" for cle, v in objet.items())
        raise ErreurJSON(f"Les listes n'ont pas toutes la même longueur ({longueurs}) : impossible d'en faire "
                         "des colonnes d'un même tableau.")
    if not candidats:
        raise ErreurJSON("Aucun enregistrement trouvé : le fichier ne contient ni liste d'objets, ni dictionnaire de "
                         "listes, ni dictionnaire de dictionnaires.")
    return {"objet": objet, "encodage": encodage, "jsonl": jsonl, "profondeur": niveau, "candidats": candidats}


def lire_json(contenu: bytes, nom_fichier: str, options: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Lit un .json / .jsonl. options : {"chemin", "profondeur", "listes", "a_deplier"} (sinon : choix automatiques).
    Renvoie (df, infos) comme lire_csv.
    """
    options = options or {}
    structure = analyser(contenu, nom_fichier)
    chemins = [c["chemin"] for c in structure["candidats"]]
    chemin = options.get("chemin") if options.get("chemin") in chemins else chemins[0]
    df, messages = vers_dataframe(structure["objet"], chemin, options.get("profondeur"),
                                  options.get("listes", "garder"), options.get("a_deplier"))
    if df.empty or df.shape[1] == 0:
        raise ErreurJSON("Aucun enregistrement à cet endroit du fichier.")
    candidat = next(c for c in structure["candidats"] if c["chemin"] == chemin)
    infos = {"format": "JSON Lines" if structure["jsonl"] else "JSON", "encodage": structure["encodage"],
             "chemin": chemin or "(racine)", "forme": FORMES[candidat["forme"]], "nb_enregistrements": candidat["nb"],
             "colonnes_aplaties": [c for c in df.columns if SEPARATEUR in str(c)], "messages": messages,
             "autres_chemins": [c or "(racine)" for c in chemins if c != chemin]}
    return df, infos
