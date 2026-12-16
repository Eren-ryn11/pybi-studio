"""
Dessin des graphiques de la Data Story, à partir de leur description (un dictionnaire).

Quatre types, décrits dans points.py :
- "barres"      : {"etiquettes", "valeurs", "textes", "titre_x", "maximum" (facultatif)}  barres horizontales
- "histogramme" : {"bords", "effectifs", "titre_x", "verticales": [[x, libellé], ...]}
- "lignes"      : {"etiquettes", "valeurs", "tendance", "titre_y"}
- "nuage"       : {"x", "y", "titre_x", "titre_y"}

Deux moteurs de dessin, pour la même description :
- Plotly     : graphiques interactifs, pour l'écran et l'export HTML ;
- Matplotlib : images PNG, pour le PDF et le PowerPoint (pur Python, sans navigateur).
"""

from io import BytesIO

import plotly.graph_objects as go
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from modules.graphiques import appliquer_theme
from modules.qualite import format_nombre
from modules.theme import FOND, FOND_SECONDAIRE, ROSE_NEON, TEXTE, TEXTE_DISCRET

CYAN = "#00E5FF"   # seconde couleur (tendance, bornes), comme dans le reste de l'application


# ---------------------------------------------------------------------------
# Plotly (écran, HTML)
# ---------------------------------------------------------------------------

def figure_plotly(graphique: dict, hauteur: int = 360) -> go.Figure:
    genre = graphique["type"]
    figure = go.Figure()
    if genre == "barres":
        # Plotly dessine la première barre en bas : on inverse pour avoir la plus grande en haut
        figure.add_bar(x=graphique["valeurs"][::-1], y=graphique["etiquettes"][::-1], orientation="h",
                       text=graphique["textes"][::-1], textposition="outside", marker_color=ROSE_NEON,
                       cliponaxis=False)
        figure.update_xaxes(title=graphique["titre_x"], range=[0, graphique.get("maximum")] if "maximum" in graphique else None)
        hauteur = max(hauteur, 60 + 34 * len(graphique["valeurs"])) if len(graphique["valeurs"]) > 8 else hauteur
    elif genre == "histogramme":
        bords = graphique["bords"]
        centres = [(a + b) / 2 for a, b in zip(bords[:-1], bords[1:])]
        figure.add_bar(x=centres, y=graphique["effectifs"], width=[b - a for a, b in zip(bords[:-1], bords[1:])],
                       marker_color=ROSE_NEON, marker_line=dict(color=FOND, width=1),
                       hovertemplate="Vers %{x:.4g} : %{y} ligne(s)<extra></extra>")
        for x, libelle in graphique["verticales"]:
            figure.add_vline(x=x, line=dict(color=CYAN, dash="dash"), annotation_text=libelle,
                             annotation_font_color=CYAN)
        figure.update_xaxes(title=graphique["titre_x"])
        figure.update_yaxes(title="Nombre de lignes")
    elif genre == "lignes":
        figure.add_scatter(x=graphique["etiquettes"], y=graphique["valeurs"], mode="lines+markers", name="Valeur",
                           line=dict(color=ROSE_NEON, width=3))
        figure.add_scatter(x=graphique["etiquettes"], y=graphique["tendance"], mode="lines", name="Tendance",
                           line=dict(color=CYAN, dash="dash"))
        figure.update_yaxes(title=graphique["titre_y"])
        figure.update_layout(legend=dict(orientation="h", y=1.12))
    elif genre == "nuage":
        figure.add_scatter(x=graphique["x"], y=graphique["y"], mode="markers", opacity=0.6,
                           marker=dict(color=ROSE_NEON, size=7))
        figure.update_xaxes(title=graphique["titre_x"])
        figure.update_yaxes(title=graphique["titre_y"])
    figure.update_layout(height=hauteur, showlegend=genre == "lignes")
    figure = appliquer_theme(figure)
    figure.update_layout(margin=dict(l=10, r=40, t=30, b=10))
    return figure


# ---------------------------------------------------------------------------
# Matplotlib (PDF, PowerPoint)
# ---------------------------------------------------------------------------

def image_png(graphique: dict, largeur: float = 8, hauteur: float = 4.2) -> bytes:
    """Le graphique en image PNG (taille en pouces), aux couleurs sombres de l'application."""
    # Figure() plutôt que pyplot : pas d'état global, sans risque quand Streamlit utilise plusieurs fils
    figure = Figure(figsize=(largeur, hauteur), facecolor=FOND)
    axe = figure.add_subplot()
    axe.set_facecolor(FOND_SECONDAIRE)
    genre = graphique["type"]

    if genre == "barres":
        positions = range(len(graphique["valeurs"]))
        barres = axe.barh(positions, graphique["valeurs"], color=ROSE_NEON)
        axe.set_yticks(list(positions), graphique["etiquettes"])
        axe.invert_yaxis()  # la plus grande barre en haut
        axe.bar_label(barres, graphique["textes"], padding=4, color=TEXTE, fontsize=9)
        axe.set_xlabel(graphique["titre_x"])
        plus_grande = max(graphique["valeurs"]) if graphique["valeurs"] else 1
        axe.set_xlim(0, graphique.get("maximum", plus_grande) * 1.18 or 1)  # place pour les étiquettes
    elif genre == "histogramme":
        bords = graphique["bords"]
        axe.bar(bords[:-1], graphique["effectifs"], width=[b - a for a, b in zip(bords[:-1], bords[1:])],
                align="edge", color=ROSE_NEON, edgecolor=FOND)
        for x, libelle in graphique["verticales"]:
            axe.axvline(x, color=CYAN, linestyle="--")
            axe.text(x, axe.get_ylim()[1] * 0.95, f" {libelle}", color=CYAN, fontsize=9, va="top")
        axe.set_xlabel(graphique["titre_x"])
        axe.set_ylabel("Nombre de lignes")
    elif genre == "lignes":
        positions = range(len(graphique["valeurs"]))
        axe.plot(positions, graphique["valeurs"], color=ROSE_NEON, linewidth=2.5, marker="o", label="Valeur")
        axe.plot(positions, graphique["tendance"], color=CYAN, linestyle="--", label="Tendance")
        pas = max(1, len(graphique["etiquettes"]) // 8)  # au plus 8 étiquettes, sinon elles se chevauchent
        axe.set_xticks(list(positions)[::pas], graphique["etiquettes"][::pas], rotation=30, ha="right")
        axe.set_ylabel(graphique["titre_y"])
        axe.legend(facecolor=FOND_SECONDAIRE, edgecolor=FOND_SECONDAIRE, labelcolor=TEXTE)
    elif genre == "nuage":
        axe.scatter(graphique["x"], graphique["y"], color=ROSE_NEON, alpha=0.6, s=14)
        axe.set_xlabel(graphique["titre_x"])
        axe.set_ylabel(graphique["titre_y"])

    # Nombres des axes à la française (« 50 000 », « 2,5 ») ; pas pour les étiquettes de texte
    a_la_francaise = FuncFormatter(lambda valeur, _: format_nombre(valeur))
    if genre != "lignes":
        axe.xaxis.set_major_formatter(a_la_francaise)
    if genre != "barres":
        axe.yaxis.set_major_formatter(a_la_francaise)

    # Texte clair et grille discrète, comme les graphiques Plotly
    for cote in axe.spines.values():
        cote.set_color(TEXTE_DISCRET)
    axe.tick_params(colors=TEXTE_DISCRET)
    axe.xaxis.label.set_color(TEXTE)
    axe.yaxis.label.set_color(TEXTE)
    axe.grid(color=TEXTE_DISCRET, alpha=0.15)
    axe.set_axisbelow(True)
    figure.tight_layout()

    tampon = BytesIO()
    figure.savefig(tampon, format="png", dpi=150, facecolor=FOND)
    return tampon.getvalue()
