"""
Comparateur de deux datasets (A = référence, B = celui qu'on compare à A).

Ce module ne dépend PAS de Streamlit. Tout est calculé par pandas ; chaque partie
renvoie ses chiffres et des phrases simples écrites par des règles.

Les colonnes sont associées par leur nom. Si un nom diffère seulement par les majuscules,
les accents ou les espaces (« région » / « Région »), les deux colonnes sont rapprochées.
Deux fichiers sans aucune colonne commune restent comparables : seules la taille et
la structure le sont alors.
"""

import pandas as pd

from modules.guide.plan import normaliser
from modules.qualite import format_nombre
from modules.types_colonnes import detecter_type, role_colonne

SEUIL_MANQUANTS = 1           # variation des cellules vides (en points) à partir de laquelle on la signale


def nb(valeur, decimales: int = 1) -> str:
    return format_nombre(round(float(valeur), decimales))


def signe(valeur, decimales: int = 1) -> str:
    """« +12,5 » / « -3 » / « 0 »."""
    return ("+" if round(valeur, decimales) > 0 else "") + nb(valeur, decimales)


def pct(partie, total) -> float:
    return 100 * partie / total if total else 0.0


# ---------------------------------------------------------------------------
# 1) Structure : colonnes et types
# ---------------------------------------------------------------------------

def type_lisible(serie: pd.Series) -> str:
    """Le type affiché par la page Données, en distinguant une date écrite en texte d'une vraie date."""
    genre = detecter_type(serie)
    if genre == "Date" and role_colonne(serie) != "date":
        return "Date (écrite en texte)"
    return genre


def associer_colonnes(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """
    Renvoie {"communes": [(colonne A, colonne B)], "rapprochees": [(A, B)], "supprimees": [...], "ajoutees": [...]}.
    D'abord les noms identiques, puis les noms identiques une fois normalisés (majuscules, accents, espaces).
    """
    restantes_b = [c for c in b.columns if c not in a.columns]
    communes = [(c, c) for c in a.columns if c in b.columns]
    rapprochees, supprimees = [], []
    for colonne in [c for c in a.columns if c not in b.columns]:
        jumelle = next((c for c in restantes_b if normaliser(str(c)).strip() == normaliser(str(colonne)).strip()), None)
        if jumelle is None:
            supprimees.append(colonne)
        else:
            rapprochees.append((colonne, jumelle))
            restantes_b.remove(jumelle)
    return {"communes": communes + rapprochees, "rapprochees": rapprochees,
            "supprimees": supprimees, "ajoutees": restantes_b}


def comparer_structure(a: pd.DataFrame, b: pd.DataFrame, colonnes: dict) -> dict:
    types = []
    for col_a, col_b in colonnes["communes"]:
        type_a, type_b = type_lisible(a[col_a]), type_lisible(b[col_b])
        if type_a != type_b:
            types.append({"colonne": col_b, "avant": type_a, "apres": type_b})

    phrases = []
    if colonnes["ajoutees"]:
        phrases.append(f"{len(colonnes['ajoutees'])} colonne(s) ajoutée(s) : "
                       + ", ".join(f"« {c} »" for c in colonnes["ajoutees"]) + ".")
    if colonnes["supprimees"]:
        phrases.append(f"{len(colonnes['supprimees'])} colonne(s) supprimée(s) : "
                       + ", ".join(f"« {c} »" for c in colonnes["supprimees"]) + ".")
    for col_a, col_b in colonnes["rapprochees"]:
        phrases.append(f"« {col_a} » s'appelle maintenant « {col_b} » (même nom, écrit autrement) : "
                       "les deux sont comparées.")
    for t in types:
        phrases.append(f"« {t['colonne']} » change de type : {t['avant'].lower()} → {t['apres'].lower()}.")
    if not colonnes["communes"]:
        phrases.insert(0, "Aucune colonne en commun : les deux fichiers ne décrivent pas les mêmes informations. "
                       "Seules leur taille et leur structure sont comparées.")
    elif not phrases:
        phrases.append(f"Mêmes {len(colonnes['communes'])} colonnes, avec les mêmes types.")
    # Tableau de toutes les colonnes, avec leur statut et leur type de chaque côté
    lignes = [{"Colonne": cb, "Statut": "renommée" if ca != cb else "commune", "Type A": type_lisible(a[ca]),
               "Type B": type_lisible(b[cb])} for ca, cb in colonnes["communes"]]
    lignes += [{"Colonne": c, "Statut": "supprimée", "Type A": type_lisible(a[c]), "Type B": "—"}
               for c in colonnes["supprimees"]]
    lignes += [{"Colonne": c, "Statut": "ajoutée", "Type A": "—", "Type B": type_lisible(b[c])}
               for c in colonnes["ajoutees"]]
    return {"types": types, "phrases": phrases, "tableau": pd.DataFrame(lignes, columns=["Colonne", "Statut", "Type A", "Type B"])}


# ---------------------------------------------------------------------------
# 2) Lignes
# ---------------------------------------------------------------------------

def texte_comparable(serie: pd.Series) -> pd.Series:
    """
    Chaque valeur écrite de la même façon des deux côtés : un nombre devient un décimal
    (1 et 1.0 sont égaux), une cellule vide devient « ∅ ».
    """
    if role_colonne(serie) == "nombre":
        return serie.map(lambda v: "∅" if pd.isna(v) else repr(float(v)))
    return serie.map(lambda v: "∅" if pd.isna(v) else str(v))


def comparer_lignes(a: pd.DataFrame, b: pd.DataFrame, colonnes: dict, types_changes: list[dict]) -> dict:
    """
    Nombre de lignes, doublons, et lignes retrouvées à l'identique.
    Les lignes sont comparées sur les colonnes communes dont le type n'a pas changé
    (une date devenue « vraie date » s'écrit autrement : toutes les lignes sembleraient modifiées).
    """
    resultat = {"a": len(a), "b": len(b), "ecart": len(b) - len(a),
                "variation_pct": pct(len(b) - len(a), len(a)) if len(a) else None,
                "doublons_a": int(a.duplicated().sum()), "doublons_b": int(b.duplicated().sum()),
                "identiques": None}
    phrases = [f"B compte {len(b)} lignes contre {len(a)} dans A"
               + (f" ({signe(resultat['ecart'], 0)}, soit {signe(resultat['variation_pct'])} %)." if len(a) and len(b) != len(a)
                  else " (même nombre)." if len(b) == len(a) else ".")]
    if resultat["doublons_a"] != resultat["doublons_b"]:
        phrases.append(f"Lignes en double : {resultat['doublons_a']} dans A, {resultat['doublons_b']} dans B.")

    changees = {t["colonne"] for t in types_changes}
    utilisees = [(ca, cb) for ca, cb in colonnes["communes"] if cb not in changees]
    if utilisees and len(a) and len(b):
        cles_a = pd.DataFrame({ca: texte_comparable(a[ca]) for ca, _ in utilisees}).apply(tuple, axis=1)
        cles_b = pd.DataFrame({ca: texte_comparable(b[cb]) for ca, cb in utilisees}).apply(tuple, axis=1)
        dans_a, dans_b = set(cles_a), set(cles_b)
        retrouvees = int(cles_b.isin(dans_a).sum())
        resultat["identiques"] = {"colonnes": [cb for _, cb in utilisees], "retrouvees": retrouvees,
                                  "nouvelles": len(b) - retrouvees, "disparues": int((~cles_a.isin(dans_b)).sum())}
        n = resultat["identiques"]
        if n["nouvelles"] == 0 and n["disparues"] == 0:
            phrases.append(f"Toutes les lignes sont identiques sur les {len(utilisees)} colonne(s) comparée(s).")
        else:
            phrases.append(f"{retrouvees} ligne(s) de B existent à l'identique dans A ; {n['nouvelles']} sont nouvelles "
                           f"ou modifiées, et {n['disparues']} ligne(s) de A n'apparaissent plus dans B "
                           f"(comparaison sur {len(utilisees)} colonne(s) communes).")
    resultat["phrases"] = phrases
    return resultat


# ---------------------------------------------------------------------------
# 3) Valeurs manquantes (colonnes communes)
# ---------------------------------------------------------------------------

def comparer_manquants(a: pd.DataFrame, b: pd.DataFrame, colonnes: dict) -> dict:
    lignes = []
    for col_a, col_b in colonnes["communes"]:
        lignes.append({"Colonne": col_b, "Vides A": int(a[col_a].isna().sum()), "Vides B": int(b[col_b].isna().sum()),
                       "% A": pct(a[col_a].isna().sum(), len(a)), "% B": pct(b[col_b].isna().sum(), len(b))})
    tableau = pd.DataFrame(lignes, columns=["Colonne", "Vides A", "Vides B", "% A", "% B"])
    tableau["Écart (points)"] = tableau["% B"] - tableau["% A"]

    total_a, total_b = int(a.isna().sum().sum()), int(b.isna().sum().sum())
    phrases = [f"Cellules vides : {total_a} dans A ({nb(pct(total_a, a.size))} %), {total_b} dans B "
               f"({nb(pct(total_b, b.size))} %)."]
    notables = tableau[tableau["Écart (points)"].abs() >= SEUIL_MANQUANTS].sort_values(
        "Écart (points)", key=abs, ascending=False)
    if a.empty or b.empty:  # un fichier sans ligne n'a pas de « trous » à comparer
        notables = notables.head(0)
    for _, ligne in notables.head(4).iterrows():
        sens = "plus de" if ligne["Écart (points)"] > 0 else "moins de"
        phrases.append(f"« {ligne['Colonne']} » : {nb(ligne['% A'])} % → {nb(ligne['% B'])} % de cellules vides "
                       f"({sens} trous).")
    return {"tableau": tableau, "total_a": total_a, "total_b": total_b, "phrases": phrases}


# ---------------------------------------------------------------------------
# Comparaison complète
# ---------------------------------------------------------------------------

def comparer(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    colonnes = associer_colonnes(a, b)
    structure = comparer_structure(a, b, colonnes)
    lignes = comparer_lignes(a, b, colonnes, structure["types"])
    manquants = comparer_manquants(a, b, colonnes)

    identiques = (list(a.columns) == list(b.columns) and len(a) == len(b) and not structure["types"]
                  and lignes["identiques"] is not None and lignes["identiques"]["nouvelles"] == 0
                  and lignes["identiques"]["disparues"] == 0)
    if identiques:
        en_bref = ["Les deux fichiers sont identiques : mêmes colonnes, mêmes types, mêmes lignes."]
    else:
        # En bref : la structure, la taille, puis le changement le plus marquant de chaque partie
        en_bref = structure["phrases"][:3] + lignes["phrases"][:1]
        en_bref += manquants["phrases"][1:2]
    return {"colonnes": colonnes, "structure": structure, "lignes": lignes, "manquants": manquants,
            "identiques": identiques, "en_bref": en_bref}
