"""
Exports de la Data Story, au style sombre et rose de l'application.

- HTML autonome : Plotly (graphiques interactifs), la bibliothèque JavaScript est incluse dans le fichier
                  (comme l'export du Dashboard) : il s'ouvre sans Python ni Internet.
- PDF           : fpdf2, avec la police DejaVu fournie par Matplotlib (accents, « », €, ²...).
- PowerPoint    : python-pptx, une diapositive par point clé.

PDF et PowerPoint utilisent les images PNG dessinées par Matplotlib (figures.image_png).
"""

import html
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib
from fpdf import FPDF
from plotly.offline import get_plotlyjs
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from modules.story.figures import figure_plotly, image_png
from modules.theme import FOND, FOND_SECONDAIRE, ROSE_NEON, TEXTE, TEXTE_DISCRET

POLICES = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def methode(rapport: dict) -> str:
    """Comment le rapport a été fait (affiché à la fin de chaque export)."""
    texte = ("Tous les chiffres sont calculés par pandas sur les données préparées ; les phrases sont écrites "
             "par des règles Python à partir de ces chiffres.")
    if any(b.get("reformule") for b in [rapport["apercu"]] + rapport["points"]):
        texte += (" Certaines phrases ont été reformulées par l'IA Groq ; leurs chiffres ont été vérifiés "
                  "automatiquement (aucun chiffre nouveau accepté).")
    return texte


def date_du_jour() -> str:
    return f"{datetime.now():%d/%m/%Y à %H:%M}"


# ---------------------------------------------------------------------------
# HTML autonome
# ---------------------------------------------------------------------------

def exporter_html(rapport: dict) -> str:
    sections = []
    for point in rapport["points"]:
        figure = figure_plotly(point["graphique"]).to_html(full_html=False, include_plotlyjs=False,
                                                           config={"displaylogo": False, "responsive": True})
        badge = '<span class="badge">reformulé par l\'IA</span>' if point.get("reformule") else ""
        sections.append(f'<section class="carte"><h2>{html.escape(point["titre"])}</h2>'
                        f'<p>{html.escape(point["phrase"])} {badge}</p>{figure}</section>')
    en_bref = "".join(f"<li>{html.escape(phrase)}</li>" for phrase in rapport["en_bref"])

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(rapport["titre"])}</title>
<script>{get_plotlyjs()}</script>
<style>
  body {{ background: {FOND}; color: {TEXTE}; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         margin: 0 auto; padding: 24px; max-width: 1000px; line-height: 1.55; }}
  h1 {{ color: {ROSE_NEON}; text-shadow: 0 0 12px rgba(255, 45, 149, 0.55); margin: 0 0 4px; }}
  h2 {{ color: {ROSE_NEON}; font-size: 1.25rem; margin: 0 0 8px; }}
  .infos, .methode {{ color: {TEXTE_DISCRET}; font-size: 0.9rem; }}
  .carte {{ background: {FOND_SECONDAIRE}; border-radius: 12px; padding: 18px; margin: 16px 0;
            border: 1px solid rgba(255, 45, 149, 0.25); }}
  .bref {{ border-left: 4px solid {ROSE_NEON}; }}
  .badge {{ color: {TEXTE_DISCRET}; font-size: 0.75rem; border: 1px solid {TEXTE_DISCRET}; border-radius: 8px;
            padding: 1px 6px; white-space: nowrap; }}
</style>
</head>
<body>
  <h1>{html.escape(rapport["titre"])}</h1>
  <div class="infos">Rapport généré par PyBI Studio le {date_du_jour()}</div>
  <section class="carte bref"><h2>En bref</h2><ul>{en_bref}</ul>
    <p>{html.escape(rapport["apercu"]["phrase"])}</p></section>
  {"".join(sections)}
  <p class="methode">{html.escape(methode(rapport))}</p>
</body>
</html>"""


# ---------------------------------------------------------------------------
# PDF (fpdf2)
# ---------------------------------------------------------------------------

def rgb(couleur: str) -> tuple[int, int, int]:
    """« #FF2D95 » -> (255, 45, 149)."""
    return tuple(int(couleur[i:i + 2], 16) for i in (1, 3, 5))


class PDFSombre(FPDF):
    """Page A4 au fond sombre, avec un pied de page."""

    def header(self):  # appelé automatiquement au début de chaque page
        self.set_fill_color(*rgb(FOND))
        self.rect(0, 0, self.w, self.h, "F")

    def footer(self):  # appelé automatiquement à la fin de chaque page
        self.set_y(-12)
        self.set_font("DejaVu", size=8)
        self.set_text_color(*rgb(TEXTE_DISCRET))
        self.cell(0, 8, f"PyBI Studio — page {self.page_no()}", align="C")


def exporter_pdf(rapport: dict) -> bytes:
    pdf = PDFSombre(format="A4")
    pdf.add_font("DejaVu", "", str(POLICES / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(POLICES / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    def titre(texte, taille=15):
        pdf.set_font("DejaVu", "B", taille)
        pdf.set_text_color(*rgb(ROSE_NEON))
        pdf.multi_cell(0, taille * 0.5, texte)
        pdf.ln(2)

    def paragraphe(texte, couleur=TEXTE, taille=10.5, fond=None):
        pdf.set_font("DejaVu", size=taille)
        pdf.set_text_color(*rgb(couleur))
        if fond:
            pdf.set_fill_color(*rgb(fond))
        pdf.multi_cell(0, 5.5, texte, fill=bool(fond), padding=3 if fond else 0)
        pdf.ln(2)

    titre(rapport["titre"], 22)
    paragraphe(f"Rapport généré par PyBI Studio le {date_du_jour()}", TEXTE_DISCRET, 9)
    titre("En bref", 14)
    paragraphe("\n".join(f"•  {phrase}" for phrase in rapport["en_bref"]), fond=FOND_SECONDAIRE)
    paragraphe(rapport["apercu"]["phrase"])

    largeur = pdf.w - 30                    # largeur utile (mm)
    hauteur_image = largeur * 4.2 / 8       # mêmes proportions que l'image (8 × 4,2 pouces)
    for point in rapport["points"]:
        if pdf.get_y() + 30 + hauteur_image > pdf.h - 18:  # titre + phrase + image tiennent-ils ?
            pdf.add_page()
        pdf.ln(3)
        titre(point["titre"])
        paragraphe(point["phrase"] + ("  (reformulé par l'IA)" if point.get("reformule") else ""))
        pdf.image(BytesIO(image_png(point["graphique"])), w=largeur)
        pdf.ln(4)
    paragraphe(methode(rapport), TEXTE_DISCRET, 8.5)
    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# PowerPoint (python-pptx)
# ---------------------------------------------------------------------------

def couleur_pptx(couleur: str) -> RGBColor:
    return RGBColor.from_string(couleur.lstrip("#"))


def nouvelle_diapo(presentation):
    """Diapositive vide (disposition n° 6) au fond sombre."""
    diapo = presentation.slides.add_slide(presentation.slide_layouts[6])
    diapo.background.fill.solid()
    diapo.background.fill.fore_color.rgb = couleur_pptx(FOND)
    return diapo


def zone_texte(diapo, x, y, largeur, hauteur, lignes, taille, couleur=TEXTE, gras=False):
    """Zone de texte (positions en pouces). lignes : une chaîne ou une liste de paragraphes."""
    cadre = diapo.shapes.add_textbox(Inches(x), Inches(y), Inches(largeur), Inches(hauteur)).text_frame
    cadre.word_wrap = True
    for numero, ligne in enumerate([lignes] if isinstance(lignes, str) else lignes):
        paragraphe = cadre.paragraphs[0] if numero == 0 else cadre.add_paragraph()
        paragraphe.space_after = Pt(10)
        morceau = paragraphe.add_run()
        morceau.text = ligne
        morceau.font.size, morceau.font.bold = Pt(taille), gras
        morceau.font.name = "Arial"  # police présente partout (Windows, Mac, LibreOffice)
        morceau.font.color.rgb = couleur_pptx(couleur)


def taille_adaptee(texte: str) -> int:
    """Plus le texte est long, plus la police est petite (pour qu'il reste dans sa zone)."""
    return 18 if len(texte) <= 300 else 15 if len(texte) <= 550 else 12


def exporter_pptx(rapport: dict) -> bytes:
    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(13.333), Inches(7.5)  # format 16:9

    diapo = nouvelle_diapo(presentation)
    zone_texte(diapo, 0.8, 2.2, 11.7, 1.6, rapport["titre"], 40, ROSE_NEON, gras=True)
    zone_texte(diapo, 0.8, 3.9, 11.7, 2.4, rapport["apercu"]["phrase"], taille_adaptee(rapport["apercu"]["phrase"]))
    zone_texte(diapo, 0.8, 6.6, 11.7, 0.5, f"PyBI Studio — {date_du_jour()}", 12, TEXTE_DISCRET)

    diapo = nouvelle_diapo(presentation)
    zone_texte(diapo, 0.6, 0.4, 12, 0.9, "En bref", 32, ROSE_NEON, gras=True)
    zone_texte(diapo, 0.8, 1.5, 11.7, 5.5, [f"•  {phrase}" for phrase in rapport["en_bref"]], 20)

    for point in rapport["points"]:
        diapo = nouvelle_diapo(presentation)
        zone_texte(diapo, 0.6, 0.35, 12, 0.9, point["titre"], 28, ROSE_NEON, gras=True)
        zone_texte(diapo, 0.6, 1.45, 4.4, 5.4, point["phrase"], taille_adaptee(point["phrase"]))
        diapo.shapes.add_picture(BytesIO(image_png(point["graphique"])), Inches(5.3), Inches(1.5), width=Inches(7.6))
        if point.get("reformule"):
            zone_texte(diapo, 0.6, 6.9, 4.4, 0.4, "Phrase reformulée par l'IA, chiffres vérifiés", 10, TEXTE_DISCRET)

    diapo = nouvelle_diapo(presentation)
    zone_texte(diapo, 0.6, 0.4, 12, 0.9, "Comment ce rapport est fait", 28, ROSE_NEON, gras=True)
    zone_texte(diapo, 0.8, 1.6, 11.7, 4, methode(rapport), 20)

    tampon = BytesIO()
    presentation.save(tampon)
    return tampon.getvalue()
