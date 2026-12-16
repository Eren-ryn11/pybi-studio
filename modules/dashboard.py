"""
Dashboard : disposition, sauvegarde / rechargement (JSON) et export HTML.

Ce module ne dépend PAS de Streamlit.

Un dashboard est un dictionnaire :
    {
      "elements": [                       # KPI et graphiques, dans l'ordre d'affichage
        {"id": "a1b2c3", "genre": "kpi", "titre": "CA total", "largeur": "1/4",
         "definition": {"colonne": "...", "calcul": "somme", "libelle": "CA total"},
         "filtres": []},                  # filtres propres à l'élément (venus de Visualisation)
        {"id": "d4e5f6", "genre": "graphique", "titre": "CA par région", "largeur": "1/2",
         "definition": {"type": "barres", "x": "Région", ...}, "filtres": [...]},
      ],
      "filtres": [...],                   # filtres globaux, appliqués à tout le dashboard
      "titre": "Mon dashboard",
    }
"""

import html
import json
import uuid
from datetime import datetime

import pandas as pd
from plotly.offline import get_plotlyjs

from modules.filtres import appliquer_filtres, decrire_filtre
from modules.graphiques import colonnes_utilisees, creer_figure
from modules.kpi import calculer_kpi
from modules.theme import FOND, FOND_SECONDAIRE, ROSE_NEON, TEXTE, TEXTE_DISCRET


VERSION_SAUVEGARDE = 1

# Largeur d'un élément, en douzièmes de la largeur de la page (grille de 12 colonnes).
LARGEURS = {"1/4": 3, "1/3": 4, "1/2": 6, "2/3": 8, "Pleine": 12}
LARGEUR_PAR_DEFAUT = {"kpi": "1/4", "graphique": "1/2"}


class ErreurDashboard(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


def dashboard_vide() -> dict:
    return {"elements": [], "filtres": [], "titre": ""}


# ---------------------------------------------------------------------------
# Éléments : créer, déplacer, supprimer
# ---------------------------------------------------------------------------

def nouvel_element(genre: str, titre: str, definition: dict, filtres: list[dict] | None = None) -> dict:
    """Crée un élément (genre = "kpi" ou "graphique") avec un identifiant unique."""
    return {
        "id": uuid.uuid4().hex[:8],
        "genre": genre,
        "titre": titre,
        "largeur": LARGEUR_PAR_DEFAUT[genre],
        "definition": definition,
        "filtres": filtres or [],
    }


def deplacer(elements: list[dict], identifiant: str, sens: int) -> list[dict]:
    """
    Échange l'élément avec son voisin de même genre (sens = -1 : avant, +1 : après).
    Les KPI restent ainsi entre eux en haut, et les graphiques en dessous.
    """
    elements = list(elements)
    position = next(i for i, e in enumerate(elements) if e["id"] == identifiant)
    genre = elements[position]["genre"]
    voisin = position + sens
    while 0 <= voisin < len(elements) and elements[voisin]["genre"] != genre:
        voisin += sens
    if 0 <= voisin < len(elements):
        elements[position], elements[voisin] = elements[voisin], elements[position]
    return elements


def supprimer(elements: list[dict], identifiant: str) -> list[dict]:
    return [e for e in elements if e["id"] != identifiant]


def elements_ordonnes(dashboard: dict) -> tuple[list[dict], list[dict]]:
    """Renvoie (KPI, graphiques) : les KPI sont toujours affichés en haut."""
    kpis = [e for e in dashboard["elements"] if e["genre"] == "kpi"]
    graphiques = [e for e in dashboard["elements"] if e["genre"] == "graphique"]
    return kpis, graphiques


def ranger_en_lignes(elements: list[dict]) -> list[list[dict]]:
    """
    Range les éléments en lignes de 12 douzièmes maximum.
    Ex. largeurs 1/2, 1/2, 1/3 -> [[1/2, 1/2], [1/3]]
    """
    lignes, ligne, total = [], [], 0
    for element in elements:
        largeur = LARGEURS[element["largeur"]]
        if total + largeur > 12:
            lignes.append(ligne)
            ligne, total = [], 0
        ligne.append(element)
        total += largeur
    if ligne:
        lignes.append(ligne)
    return lignes


# ---------------------------------------------------------------------------
# Calcul du contenu d'un élément
# ---------------------------------------------------------------------------

def colonnes_absentes(element: dict, df: pd.DataFrame) -> list[str]:
    """Colonnes utilisées par l'élément mais absentes des données."""
    if element["genre"] == "kpi":
        utilisees = [element["definition"]["colonne"]] if element["definition"]["colonne"] else []
    else:
        utilisees = colonnes_utilisees(element["definition"])
    utilisees += [f["colonne"] for f in element.get("filtres", [])]
    return [c for c in dict.fromkeys(utilisees) if c not in df.columns]


def calculer_element(element: dict, df: pd.DataFrame, hauteur: int = 380) -> dict:
    """
    Calcule ce qu'il faut afficher pour un élément, à partir des données
    (déjà filtrées par les filtres globaux) :
    - KPI       : {"kpi": résultat de calculer_kpi, "messages": [...]}
    - graphique : {"figure": figure ou None, "messages": [...]}
    """
    donnees, messages = appliquer_filtres(df, element.get("filtres", []))
    if element["genre"] == "kpi":
        resultat = calculer_kpi(donnees, element["definition"])
        if resultat["message"]:
            messages.append(resultat["message"])
        return {"kpi": resultat, "messages": messages}

    definition = {**element["definition"], "titre": element["titre"]}
    figure, messages_graphique = creer_figure(donnees, definition, hauteur=hauteur)
    return {"figure": figure, "messages": messages + messages_graphique}


# ---------------------------------------------------------------------------
# Sauvegarde et rechargement (JSON)
# ---------------------------------------------------------------------------

def construire_sauvegarde(dashboard: dict, etapes_preparation: list[dict], nom_fichier: str) -> dict:
    """Tout ce qu'il faut pour recréer le travail : préparation, filtres, KPI, graphiques."""
    return {
        "application": "PyBI Studio",
        "version": VERSION_SAUVEGARDE,
        "date": datetime.now().isoformat(timespec="seconds"),
        "fichier_source": nom_fichier,
        "etapes_preparation": etapes_preparation,
        "titre": dashboard.get("titre", ""),
        "filtres": dashboard["filtres"],
        "elements": dashboard["elements"],
    }


def vers_json(sauvegarde: dict) -> str:
    """Texte JSON lisible. Les nombres numpy et les dates sont convertis en types simples."""
    def convertir(objet):
        if hasattr(objet, "item"):          # nombre numpy -> nombre Python
            return objet.item()
        if hasattr(objet, "isoformat"):     # date -> "2024-03-15T00:00:00"
            return objet.isoformat()
        return str(objet)
    return json.dumps(sauvegarde, ensure_ascii=False, indent=2, default=convertir)


def lire_sauvegarde(texte: str | bytes) -> dict:
    """Lit et vérifie un fichier de configuration. Lève ErreurDashboard s'il est invalide."""
    try:
        sauvegarde = json.loads(texte)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ErreurDashboard("Ce fichier n'est pas un JSON valide.")

    if not isinstance(sauvegarde, dict) or sauvegarde.get("application") != "PyBI Studio":
        raise ErreurDashboard("Ce fichier n'est pas une configuration PyBI Studio.")
    if sauvegarde.get("version", 0) > VERSION_SAUVEGARDE:
        raise ErreurDashboard("Cette configuration vient d'une version plus récente de PyBI Studio.")

    elements = sauvegarde.get("elements", [])
    for element in elements:
        if (not isinstance(element, dict) or element.get("genre") not in LARGEUR_PAR_DEFAUT
                or not isinstance(element.get("definition"), dict)):
            raise ErreurDashboard("Un élément du dashboard est mal formé : le fichier a peut-être été modifié à la main.")
        element.setdefault("id", uuid.uuid4().hex[:8])
        element.setdefault("titre", "")
        element.setdefault("filtres", [])
        if element.get("largeur") not in LARGEURS:
            element["largeur"] = LARGEUR_PAR_DEFAUT[element["genre"]]

    return {
        "etapes_preparation": sauvegarde.get("etapes_preparation", []),
        "filtres": sauvegarde.get("filtres", []),
        "elements": elements,
        "titre": sauvegarde.get("titre", ""),
        "fichier_source": sauvegarde.get("fichier_source", "inconnu"),
    }


def verifier_compatibilite(sauvegarde: dict, df: pd.DataFrame) -> list[str]:
    """Liste, en clair, les éléments et filtres qui utilisent des colonnes absentes de df."""
    messages = []
    for element in sauvegarde["elements"]:
        absentes = colonnes_absentes(element, df)
        if absentes:
            messages.append(f"« {element['titre']} » : colonne(s) absente(s) "
                            + ", ".join(f"« {c} »" for c in absentes) + ".")
    for filtre in sauvegarde["filtres"]:
        if filtre["colonne"] not in df.columns:
            messages.append(f"Filtre global sur « {filtre['colonne']} » : colonne absente, il sera ignoré.")
    return messages


# ---------------------------------------------------------------------------
# Export HTML autonome
# ---------------------------------------------------------------------------

def exporter_html(dashboard: dict, df: pd.DataFrame, titre: str = "Dashboard PyBI Studio") -> str:
    """
    Page HTML complète et autonome : la bibliothèque Plotly (JavaScript) est incluse
    dans le fichier. Il s'ouvre dans n'importe quel navigateur, sans Python ni Internet,
    et les graphiques restent interactifs (survol, zoom).
    """
    donnees, messages_filtres = appliquer_filtres(df, dashboard["filtres"])
    kpis, graphiques = elements_ordonnes(dashboard)

    blocs = {"kpi": [], "graphique": []}
    for element in kpis + graphiques:
        resultat = calculer_element(element, donnees)
        span = LARGEURS[element["largeur"]]
        messages = "".join(f'<p class="message">{html.escape(m)}</p>' for m in resultat["messages"])
        if element["genre"] == "kpi":
            contenu = (f'<div class="kpi-titre">{html.escape(element["titre"])}</div>'
                       f'<div class="kpi-valeur">{html.escape(resultat["kpi"]["texte"])}</div>{messages}')
        elif resultat["figure"] is not None:
            contenu = resultat["figure"].to_html(full_html=False, include_plotlyjs=False,
                                                 config={"displaylogo": False, "responsive": True}) + messages
        else:
            contenu = f'<div class="kpi-titre">{html.escape(element["titre"])}</div>{messages}'
        blocs[element["genre"]].append(f'<section class="carte" style="grid-column: span {span}">{contenu}</section>')

    filtres_texte = " · ".join(html.escape(decrire_filtre(f)) for f in dashboard["filtres"]) or "aucun"
    avertissements = "".join(f'<p class="message">{html.escape(m)}</p>' for m in messages_filtres)

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(titre)}</title>
<script>{get_plotlyjs()}</script>
<style>
  body {{ background: {FOND}; color: {TEXTE}; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         margin: 0; padding: 24px; }}
  h1 {{ color: {ROSE_NEON}; text-shadow: 0 0 12px rgba(255, 45, 149, 0.55); margin: 0 0 4px; }}
  .infos {{ color: {TEXTE_DISCRET}; font-size: 0.9rem; margin-bottom: 20px; }}
  .grille {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; margin-bottom: 16px; }}
  .carte {{ background: {FOND_SECONDAIRE}; border-radius: 12px; padding: 14px; min-width: 0;
            border: 1px solid rgba(255, 45, 149, 0.2); }}
  .kpi-titre {{ color: {TEXTE_DISCRET}; font-size: 0.9rem; }}
  .kpi-valeur {{ color: {ROSE_NEON}; font-size: 2rem; font-weight: 700; margin-top: 6px; }}
  .message {{ color: #FFB86B; font-size: 0.85rem; margin: 6px 0 0; }}
  /* Sur un écran étroit (téléphone), chaque élément prend toute la largeur */
  @media (max-width: 800px) {{ .carte {{ grid-column: span 12 !important; }} }}
</style>
</head>
<body>
  <h1>{html.escape(titre)}</h1>
  <div class="infos">{len(donnees)} ligne(s) · filtres : {filtres_texte} ·
    exporté le {datetime.now():%d/%m/%Y à %H:%M}</div>
  {avertissements}
  <main>
    <div class="grille">{"".join(blocs["kpi"])}</div>
    <div class="grille">{"".join(blocs["graphique"])}</div>
  </main>
</body>
</html>"""
