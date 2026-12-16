"""
Couleurs de PyBI Studio (les mêmes que dans .streamlit/config.toml).

Centralisées ici pour que l'interface (vues/) et les graphiques (modules/)
utilisent exactement les mêmes valeurs.
"""

import re

ROSE_NEON = "#FF2D95"
FOND = "#0B0B10"
FOND_SECONDAIRE = "#17171F"
TEXTE = "#F5F5F7"
TEXTE_DISCRET = "#9A9AA8"

# ---------------------------------------------------------------------------
# Thème clair : le noir devient blanc, et chaque couleur néon devient sa version « normale »
# ---------------------------------------------------------------------------

COULEURS_CLAIRES = {
    "#FF2D95": "#D81B72",  # rose néon -> rose normal
    "#00E5FF": "#0097A7",  # bleu néon -> bleu canard
    "#B388FF": "#7E57C2", "#FFD166": "#C99700", "#06D6A0": "#00897B", "#FF8A5B": "#E0662F",
    "#4D96FF": "#1E63C8", "#F15BB5": "#C2185B", "#5CFF9D": "#2E9E5B", "#FF5C6C": "#D32F3F",
    "#FF6FB5": "#E0588F", "#FFA8D3": "#E89BBE", "#FF4DA6": "#D6408A",
    "#0B0B10": "#FFFFFF",  # fond noir -> blanc
    "#17171F": "#F2F2F5",  # fond secondaire -> gris très clair
    "#F5F5F7": "#1A1A22",  # texte clair -> texte foncé
    "#9A9AA8": "#6B6B78",
    "rgba(255,255,255,0.08)": "rgba(0,0,0,0.08)",   # grille des graphiques
    "rgba(255, 45, 149,": "rgba(216, 27, 114,",     # rose translucide du CSS
    "plotly_dark": "plotly_white",
}


def en_clair(texte: str, extra: dict | None = None) -> str:
    """Remplace dans un texte (CSS, JSON d'un graphique) chaque couleur du thème sombre par sa version claire."""
    # Une seule passe : une couleur déjà remplacée n'est jamais remplacée une seconde fois
    table = {cle.upper(): valeur for cle, valeur in {**COULEURS_CLAIRES, **(extra or {})}.items()}
    motif = re.compile("|".join(re.escape(cle) for cle in table), flags=re.IGNORECASE)
    return motif.sub(lambda m: table[m.group(0).upper()], texte)


def figure_claire(figure):
    """Copie d'un graphique Plotly aux couleurs du thème clair."""
    import plotly.io as pio
    return pio.from_json(en_clair(figure.to_json()))
