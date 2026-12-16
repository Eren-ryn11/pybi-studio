"""
Volet « Assistant IA (optionnel) » de la barre latérale (ce n'est pas une page).

L'utilisateur (par exemple le professeur) colle SA clé Groq gratuite pour activer l'IA, sans toucher à un fichier.
Sécurité :
- la clé reste UNIQUEMENT dans st.session_state[CLE_SESSION] (mémoire de la session) : elle n'est jamais écrite
  sur disque, ni dans le journal, ni dans les instantanés de l'autopilote, ni dans un export ;
- elle n'est jamais réaffichée : le champ est masqué et vidé dès que la clé est testée ;
- elle n'est envoyée qu'à l'API Groq (HTTPS), avec un délai maximal (modules/guide/llm_groq.py).
"""

import os

import streamlit as st

from modules.guide.llm_groq import SOURCES, ErreurLLM, choisir_cle, tester_cle

CLE_SESSION = "assistant_ia_cle"        # la clé validée (mémoire de la session seulement)
CLE_SAISIE = "assistant_ia_saisie"      # le champ masqué (vidé après chaque test)
CLE_MESSAGE = "assistant_ia_message"    # le résultat du dernier test : (réussi ?, texte) — jamais la clé
CLE_GUIDE = "guide"                     # l'état du guide (vues/guide.py)

ETAPES = ("1. Ouvrez [console.groq.com/keys](https://console.groq.com/keys) et connectez-vous (gratuit).\n"
          "2. Cliquez sur **Create API Key**, donnez-lui un nom.\n"
          "3. Copiez la clé et collez-la ci-dessous.")


def cle_active() -> tuple[str | None, str, str | None]:
    """(clé, modèle, source) : 1) clé collée ici, 2) secrets.toml, 3) variable d'environnement, sinon (None, …)."""
    return choisir_cle(st.session_state.get(CLE_SESSION), st.secrets, os.environ)


def reactiver_guide():
    """Une nouvelle clé : le guide peut de nouveau essayer l'IA (il s'était peut-être mis en mode sans IA)."""
    guide = st.session_state.get(CLE_GUIDE)
    if guide is not None:
        guide["ia_active"], guide["erreur_ia"] = True, None


def tester_et_activer():
    """Bouton « Tester et activer » (callback) : UN appel minimal à Groq, puis la clé est gardée en mémoire ou non."""
    saisie = st.session_state.get(CLE_SAISIE, "")
    st.session_state[CLE_SAISIE] = ""    # le champ est vidé : la clé n'est plus visible, même masquée
    try:
        tester_cle(saisie)
    except ErreurLLM as erreur:
        st.session_state[CLE_MESSAGE] = (False, str(erreur))   # le message ne contient jamais la clé
        return
    st.session_state[CLE_SESSION] = saisie.strip()
    st.session_state[CLE_MESSAGE] = (True, "Clé valide, assistant activé.")
    reactiver_guide()


def effacer_cle():
    st.session_state.pop(CLE_SESSION, None)
    st.session_state[CLE_SAISIE] = ""
    st.session_state[CLE_MESSAGE] = (True, "Clé effacée : mode sans IA.")


def afficher_volet():
    """Le volet de la barre latérale : explication, étapes, champ masqué, test, état, effacement."""
    cle, _, source = cle_active()
    with st.expander("Assistant IA (optionnel)", icon=":material/key:"):
        st.caption("L'application fonctionne sans IA. Pour activer l'assistant, collez une clé Groq gratuite.")
        st.markdown(ETAPES)
        st.text_input("Clé Groq", type="password", key=CLE_SAISIE, placeholder="gsk_…",
                      help="Masquée. Envoyée seulement à Groq, pour vérifier puis utiliser l'assistant.")
        st.button("Tester et activer", icon=":material/verified:", on_click=tester_et_activer, width="stretch",
                  key="assistant_ia_tester")
        if CLE_MESSAGE in st.session_state:
            reussi, texte = st.session_state[CLE_MESSAGE]
            (st.success if reussi else st.error)(texte, icon=":material/check_circle:" if reussi else ":material/error:")
        if source == "session":
            st.button("Effacer la clé", icon=":material/delete:", on_click=effacer_cle, width="stretch",
                      key="assistant_ia_effacer")
        st.caption("La clé reste en mémoire pendant votre session et disparaît quand vous fermez ou rechargez "
                   "la page. Elle n'est jamais enregistrée.")
    # Indicateur d'état, visible même volet fermé
    if cle:
        st.caption(f":green[:material/cloud_done:] **Assistant IA actif** ({SOURCES[source]})")
    else:
        st.caption(":material/cloud_off: **Mode sans IA**")
