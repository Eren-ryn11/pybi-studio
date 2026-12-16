"""
PyBI Studio — point d'entrée de l'application.

Lancement :  streamlit run app.py

Ce fichier ne fait que cinq choses :
1. configurer la page et le style,
2. déclarer les pages et leurs sections (menu natif st.navigation),
3. afficher le logo et la carte du dataset dans la barre latérale,
4. afficher le panneau du guide (ou de l'autopilote) dans une colonne à droite,
5. lancer la page choisie.

Chaque page est un fichier du dossier vues/ : quand on clique sur une page,
Streamlit exécute ce fichier. Les données restent dans st.session_state,
qui est partagé par toutes les pages.
"""

from pathlib import Path

import streamlit as st

from vues import assistant_ia, autopilote, commun, guide


# Dossier du projet (pour trouver les images quel que soit le dossier de lancement).
RACINE = Path(__file__).resolve().parent

# Doit être la toute première commande Streamlit.
st.set_page_config(page_title="PyBI Studio", page_icon=str(RACINE / "assets/icone.svg"), layout="wide")
commun.appliquer_style()

# Logo en haut de la barre latérale (icon_image : version réduite quand la barre est repliée).
# Thème clair : logo au texte foncé
st.logo(str(RACINE / ("assets/logo_clair.svg" if commun.mode_clair() else "assets/logo.svg")), size="large",
        icon_image=str(RACINE / "assets/icone.svg"))

# Menu : chaque section regroupe ses pages.
# Les icônes viennent de Material Symbols (https://fonts.google.com/icons).
PAGES = {
    "Données": [
        st.Page("vues/donnees.py", title="Données", icon=":material/database:", default=True),
        st.Page("vues/qualite.py", title="Qualité", icon=":material/fact_check:"),
        st.Page("vues/preparation.py", title="Préparation", icon=":material/tune:"),
    ],
    "Analyse": [
        st.Page("vues/visualisation.py", title="Visualisation", icon=":material/bar_chart:"),
        st.Page("vues/dashboard.py", title="Dashboard", icon=":material/dashboard:"),
        st.Page("vues/data_story.py", title="Data Story", icon=":material/auto_stories:"),
        st.Page("vues/comparateur.py", title="Comparateur", icon=":material/compare_arrows:"),
    ],
    "Intelligence": [
        st.Page("vues/machine_learning.py", title="Machine Learning", icon=":material/model_training:"),
        st.Page("vues/quiz.py", title="Quiz", icon=":material/quiz:"),
    ],
}
page_choisie = st.navigation(PAGES)
autopilote.ouvrir_page_demandee()  # après « Annuler tout » : retour à la page d'avant l'autopilote

# Le journal note la page ouverte (le guide s'en sert pour suivre l'avancement du plan).
commun.signaler_page(page_choisie.title)
# Les pages redéclarent à chaque exécution la valeur de leurs widgets utiles au guide (« Montre-moi »).
commun.oublier_widgets()

with st.sidebar:
    afficher_guide = st.toggle("Afficher le guide", value=True, key="guide_visible")
    if autopilote.en_lecture():
        # Pendant une lecture, pas d'interrupteur : « Adopter », « Annuler tout » ou « Reprendre la main »
        # décident de ce que deviennent les résultats de l'autopilote
        st.caption(":material/smart_toy: **Autopilote en cours** : utilise le lecteur en bas de l'écran.")
        mode_autopilote = True
    else:
        mode_autopilote = st.toggle("Mode Autopilote", key=autopilote.CLE_MODE,
                                    help="L'application fait toute l'analyse elle-même, étape par étape.")
    assistant_ia.afficher_volet()   # clé Groq facultative, gardée en mémoire de la session seulement

if mode_autopilote or autopilote.en_lecture():
    # Même disposition que le guide ; le panneau est dessiné AVANT la page : il charge l'état de l'étape affichée
    zone_page, zone_autopilote = st.columns([2.2, 1], gap="medium")
    with zone_autopilote:
        autopilote.afficher_panneau()
    # La barre de lecture (fixée en bas de l'écran) est dessinée AVANT la page : certaines pages
    # s'arrêtent avec st.stop() quand elles n'ont rien à montrer, et le lecteur disparaîtrait
    autopilote.afficher_lecteur()
    with zone_page:
        page_choisie.run()
elif afficher_guide:
    # Page à gauche, guide à droite. Le guide est dessiné AVANT la page :
    # ainsi ses boutons peuvent régler la page (ex. widgets du Machine Learning) avant qu'elle s'affiche.
    zone_page, zone_guide = st.columns([2.2, 1], gap="medium")
    with zone_guide:
        guide.afficher_panneau()
    with zone_page:
        page_choisie.run()
    guide.relancer_si_nouveaux_evenements()
else:
    page_choisie.run()

# Carte du dataset chargé, sous le menu.
# Dessinée APRÈS la page : si la page vient de charger un fichier,
# la carte affiche déjà le nouveau dataset.
with st.sidebar:
    commun.afficher_carte_dataset()
