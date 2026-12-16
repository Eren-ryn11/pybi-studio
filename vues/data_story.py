"""
Page « Data Story » : un rapport lisible, généré automatiquement à partir des données préparées.

- Les points clés (chiffres + phrase + graphique) viennent de modules/story/points.py : pandas et des règles.
- Si l'IA Groq est configurée, elle peut reformuler les phrases ; chaque phrase reformulée est vérifiée
  (aucun chiffre nouveau). Sans IA, la page fonctionne exactement pareil.
- Trois exports : HTML autonome, PDF et PowerPoint.
"""

import re
from pathlib import Path

import streamlit as st

from modules.story import exports, reformulation
from modules.story.figures import figure_plotly
from modules.story.points import analyser
from vues import commun, guide


# L'analyse ne change que si les données changent : on la garde en mémoire
@st.cache_data(show_spinner="Analyse des données…")
def rapport_en_cache(df, nom):
    return analyser(df, nom)


def sans_markdown(texte: str) -> str:
    """Un nom de colonne comme « Prix ($) » ou « note_1 » ne doit pas être lu comme du Markdown."""
    return re.sub(r"([\\`*_\[\]$~<>|])", r"\\\1", texte)


def section_ia(rapport: dict) -> dict:
    """Reformulation facultative ; renvoie le rapport à afficher (reformulé ou non)."""
    llm = guide.obtenir_llm()
    if llm is None:
        st.caption(":material/rule: Textes écrits par des règles Python (mode sans IA). Pour proposer une "
                   "reformulation, collez une clé Groq dans le volet « Assistant IA » de la barre latérale.")
        return rapport

    cle = f"story_ia_{st.session_state.get(commun.CLE_VERSION, 0)}"  # une reformulation par version des données
    with st.container(border=True):
        st.markdown("**Reformulation par l'IA (facultative)**")
        st.caption("Seuls les titres et les phrases du rapport, avec leurs chiffres déjà calculés, sont envoyés à "
                   "l'IA Groq, jamais les lignes du fichier. Une phrase qui contiendrait un chiffre nouveau, "
                   "un nombre en lettres ou un calcul est refusée : la phrase d'origine est gardée.")
        if st.button("Reformuler avec l'IA", icon=":material/auto_awesome:"):
            with st.spinner("L'IA reformule…"):
                st.session_state[cle] = reformulation.reformuler(rapport, llm)
        resultat = st.session_state.get(cle)
        if resultat is None:
            return rapport
        if resultat["erreur"]:
            st.warning(resultat["erreur"] + " Le rapport reste celui des règles.", icon=":material/cloud_off:")
        for refus in resultat["refus"]:
            st.caption(f":material/block: {sans_markdown(refus)}")
        if not resultat["phrases"]:
            return rapport
        utiliser = st.toggle(f"Utiliser les {len(resultat['phrases'])} phrase(s) reformulée(s)", value=True,
                             key=f"{cle}_actif")
    return reformulation.appliquer(rapport, resultat["phrases"]) if utiliser else rapport


def boutons_export(rapport: dict):
    """Les fichiers ne sont fabriqués qu'au clic (fonctions passées à download_button)."""
    base = "data_story_" + Path(rapport["nom"]).stem
    with st.container(horizontal=True):
        st.download_button("Rapport HTML", lambda: exports.exporter_html(rapport), f"{base}.html", mime="text/html",
                           on_click="ignore", icon=":material/html:")
        st.download_button("Rapport PDF", lambda: exports.exporter_pdf(rapport), f"{base}.pdf",
                           mime="application/pdf", on_click="ignore", icon=":material/picture_as_pdf:")
        st.download_button("Présentation PowerPoint", lambda: exports.exporter_pptx(rapport), f"{base}.pptx",
                           mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                           on_click="ignore", icon=":material/slideshow:")


def afficher_point(point: dict):
    with st.container(border=True):
        st.subheader(point["titre"])
        st.markdown(sans_markdown(point["phrase"]))
        if point.get("reformule"):
            st.caption(":material/auto_awesome: Phrase reformulée par l'IA, chiffres vérifiés.")
        # alt : la phrase courte du point, lue par les lecteurs d'écran à la place du graphique
        commun.plotly_chart(figure_plotly(point["graphique"]), config={"displayModeBar": False},
                        alt=point["resume"], key=f"story_{point['cle']}")


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Data Story")
commun.exiger_donnees()
df = commun.obtenir_donnees()
st.caption("Un rapport lisible, généré automatiquement à partir des données préparées : chaque point clé est "
           "calculé par pandas, puis expliqué par une phrase simple et un graphique.")

rapport = section_ia(rapport_en_cache(df, st.session_state.get(commun.CLE_NOM_FICHIER) or "données"))
boutons_export(rapport)

with st.container(border=True):
    st.subheader("En bref")
    st.markdown("\n".join(f"- {sans_markdown(phrase)}" for phrase in rapport["en_bref"]))
    st.markdown(sans_markdown(rapport["apercu"]["phrase"]))

for point in rapport["points"]:
    afficher_point(point)

st.caption(exports.methode(rapport))
