"""
Conversation du guide : couleurs et découpage par étapes.

Ce module ne dépend PAS de Streamlit (le CSS est fabriqué par vues/guide.py à partir de PALETTE_GUIDE).

Chaque message est un dictionnaire :
    {"role": "guide" | "utilisateur", "texte": "...",
     "genre": "guide" | "utilisateur" | "explication" | "recap",   # -> sa couleur
     "etape": "preparation"}                                         # étape du plan à laquelle il appartient
"""

import html
import re

# La palette du guide, définie UNE seule fois (messages, noms d'éléments, flèche, bulle, trait).
# Couleurs vives et claires : toutes restent lisibles sur le fond sombre de l'application.
PALETTE_GUIDE = {
    "guide": "#FFFFFF",        # texte du guide : blanc
    "utilisateur": "#FF2D95",  # messages de l'utilisateur : rose néon
    "element": "#00E5FF",      # boutons, listes, éléments à sélectionner : bleu néon (et la flèche)
    "explication": "#5CFF9D",  # réponses aux questions et explications : vert
    "recap": "#FF5C6C",        # récapitulatifs : rouge
    "trait": "#FFFFFF",        # trait qui sépare deux étapes
}

GENRES = ("guide", "utilisateur", "explication", "recap")

# Titres des parties qui ne sont pas des étapes du plan
DEBUT, FIN = "debut", "fin"
TITRES_SPECIAUX = {DEBUT: "Objectif et plan", FIN: "Fin de l'analyse"}


# ---------------------------------------------------------------------------
# Couleurs
# ---------------------------------------------------------------------------

def mettre_en_forme(texte: str, noms_elements: set[str]) -> str:
    """
    Prépare un message pour l'affichage (markdown, avec un peu de HTML) :
    - les caractères HTML sont neutralisés (un nom de colonne comme « <b> » s'affiche tel quel) ;
    - un élément de l'interface cité en gras (**Appliquer**) ou entre guillemets (« Valeurs manquantes »)
      reçoit la classe CSS « pybi-element » (bleu néon).
    """
    texte = html.escape(texte, quote=False)

    def gras(correspondance):
        nom = correspondance.group(1)
        if html.unescape(nom) in noms_elements:
            return f'<strong class="pybi-element">{nom}</strong>'
        return correspondance.group(0)

    def guillemets(correspondance):
        nom = correspondance.group(1)
        if html.unescape(nom) in noms_elements:
            return f'« <span class="pybi-element">{nom}</span> »'
        return correspondance.group(0)

    texte = re.sub(r"\*\*(.+?)\*\*", gras, texte)
    return re.sub(r"« (.+?) »", guillemets, texte)


def noms_elements(elements_interface, options: list[dict], colonnes, exemples) -> set[str]:
    """Tout ce qui se clique ou se sélectionne : libellés des pages, choix des listes, colonnes, fichiers."""
    noms = set(elements_interface) | set(map(str, colonnes)) | set(exemples)
    for textes in options:
        noms |= set(map(str, textes.values()))
    return noms


# ---------------------------------------------------------------------------
# Découpage par étapes
# ---------------------------------------------------------------------------

def decouper_par_etapes(messages: list[dict], plan: list[dict]) -> list[dict]:
    """
    Regroupe les messages qui se suivent et appartiennent à la même étape.
    Renvoie [{"etape": clé, "titre": "...", "messages": [...], "passee": bool}] ;
    « passee » : l'étape est finie (faite ou sautée), on peut y revenir en cliquant sur son trait de fin.
    """
    statuts = {e["cle"]: e["statut"] for e in plan}
    titres = {e["cle"]: e["titre"] for e in plan} | TITRES_SPECIAUX
    parties = []
    for message in messages:
        cle = message.get("etape") or DEBUT
        if not parties or parties[-1]["etape"] != cle:
            parties.append({"etape": cle, "titre": titres.get(cle, cle), "messages": [],
                            "passee": statuts.get(cle) in ("fait", "sautee")})
        parties[-1]["messages"].append(message)
    return parties
