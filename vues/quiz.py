"""
Page « Quiz » : des questions générées à partir des données chargées, corrigées tout de suite.

- Questions, bonnes réponses et explications viennent de modules/quiz.py (pandas et scikit-learn).
- Si l'IA Groq est configurée, elle peut seulement reformuler les énoncés et les explications ;
  chaque texte reformulé est vérifié par Python (mêmes chiffres, mêmes noms). Sans IA, tout fonctionne.
- « Montre-moi comment trouver la réponse » ouvre la bonne page avec les flèches du guide.
"""

import random

import streamlit as st

from modules import quiz
from modules.graphiques import creer_figure, definition_par_defaut
from modules.guide import evenements, guidage, mode_scripte
from modules.guide.actions import ErreurAction, valider_action
from modules.guide.plan import ETAPES, PAGES, instructions_action
from vues import commun, guide

CLE_QUIZ = "quiz"

st.title("Quiz")
commun.exiger_donnees()
df = commun.obtenir_donnees()
st.markdown("Teste ta lecture de **tes propres données** : chaque bonne réponse est calculée par pandas "
            "ou scikit-learn, jamais par une IA.")


# ---------------------------------------------------------------------------
# « Montre-moi comment trouver la réponse » : la bonne page + les flèches du guide
# ---------------------------------------------------------------------------

def preparer_montrer(q: dict):
    """
    Bouton (callback, exécuté avant la page) : prépare le guidage par flèches puis demande d'ouvrir la page.
    L'action est validée par la liste blanche du guide ; si elle est refusée, la flèche montre le repère de la page.
    """
    montrer = q["montrer"]
    panneau = guide.obtenir_guide()
    app = guide.etat_application()
    action = None
    if montrer.get("action"):
        try:
            action = valider_action(montrer["action"], app["df"], app["exemples"], mode_scripte.TERMES)
        except ErreurAction:
            action = None
    panneau["nb_guidages"] += 1
    suivi = guidage.nouveau_guidage(montrer["etape"], action, evenements.dernier_numero(app["journal"]),
                                    panneau["nb_guidages"])
    if suivi:
        # Pour LIRE la réponse, inutile d'ajouter le graphique au dashboard : on s'arrête avant
        suivi["micro"] = [m for m in suivi["micro"] if m["cible"]["libelle"] != "Ajouter au dashboard"]
    panneau["guidage"] = suivi
    page = instructions_action(action)[0] if action else ETAPES[montrer["etape"]]["page"]
    st.session_state["guide_visible"] = True          # les flèches sont dessinées par le panneau du guide
    if page == "visualisation":
        st.session_state["visu_famille"] = "classiques"   # les graphiques du quiz sont des graphiques classiques
    st.session_state["quiz_aller_a"] = page


# La page demandée par le bouton (st.switch_page ne peut pas être appelé dans un callback)
if st.session_state.get("quiz_aller_a"):
    st.switch_page(PAGES[st.session_state.pop("quiz_aller_a")]["fichier"])


# ---------------------------------------------------------------------------
# Réglages et génération
# ---------------------------------------------------------------------------

def resultats_ml():
    """Le modèle entraîné dans la page Machine Learning, s'il correspond encore aux données."""
    resultats = st.session_state.get("ml_resultats")
    if resultats and resultats.get("cible") in df.columns:
        return resultats
    return None


with st.container(border=True):
    colonne_niveau, colonne_nombre = st.columns([3, 2], vertical_alignment="bottom")
    niveau = colonne_niveau.segmented_control("Niveau", list(quiz.NIVEAUX), format_func=quiz.NIVEAUX.get,
                                              default="debutant", required=True, key="quiz_niveau")
    nombre = colonne_nombre.slider("Nombre de questions", 3, 15, 5, key="quiz_nombre")
    if not resultats_ml():
        st.caption(":material/info: Entraîne un modèle dans la page **Machine Learning** pour ajouter des "
                   "questions sur ton modèle (fiabilité, colonne la plus importante, surapprentissage).")
    if st.button("Générer le quiz", type="primary", icon=":material/quiz:"):
        graine = random.randrange(1_000_000)   # un nouveau quiz à chaque clic
        resultat = quiz.generer_quiz(df, niveau, nombre, resultats_ml(), graine)
        st.session_state[CLE_QUIZ] = {"niveau": niveau, "questions": resultat["questions"],
                                      "message": resultat["message"], "graine": graine,
                                      "corrections": [None] * len(resultat["questions"]), "refus": []}

etat = st.session_state.get(CLE_QUIZ)
if not etat:
    st.info("Choisis un niveau et un nombre de questions, puis clique sur **Générer le quiz**.",
            icon=":material/quiz:")
    st.stop()
if etat["message"]:
    st.info(etat["message"], icon=":material/info:")


# ---------------------------------------------------------------------------
# Reformulation facultative par l'IA
# ---------------------------------------------------------------------------

llm = guide.obtenir_llm()
if llm is None:
    st.caption(":material/rule: Questions écrites par des règles Python (mode sans IA).")
elif not any(q.get("reformule") for q in etat["questions"]):
    if st.button("Reformuler les questions avec l'IA", icon=":material/auto_awesome:",
                 help="L'IA ne reçoit que les énoncés et les explications (pas les données, pas les réponses). "
                      "Un texte qui change un chiffre ou un nom est refusé."):
        with st.spinner("Reformulation…"):
            retour = quiz.reformuler(etat["questions"], llm)
        etat["questions"], etat["refus"] = retour["questions"], retour["refus"]
        if retour["erreur"]:
            st.warning(f"{retour['erreur']} Les textes d'origine sont gardés.", icon=":material/warning:")
for refus in etat["refus"]:
    st.caption(f":material/block: {refus}")


# ---------------------------------------------------------------------------
# Les questions
# ---------------------------------------------------------------------------

def mini_cours(terme: str, cle: str):
    _, definition, exemple = mode_scripte.LEXIQUE[terme]
    with st.expander(f"Mini-cours : {terme}", icon=":material/school:", key=cle):
        st.markdown(f"{definition}\n\n**Exemple.** {exemple}")


def afficher_question(i: int, q: dict):
    correction = etat["corrections"][i]
    with st.container(border=True, key=f"quiz_question_{i}"):
        st.caption(f"Question {i + 1} / {len(etat['questions'])} · {quiz.THEMES[q['theme']]} · "
                   f"{quiz.FORMATS[q['format']]}" + (" · reformulée par l'IA" if q.get("reformule") else ""))
        st.markdown(f"**{q['enonce']}**")
        if q["graphique"]:
            figure, _ = creer_figure(df, definition_par_defaut(**q["graphique"]), hauteur=340)
            if figure is not None:
                commun.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key=f"quiz_figure_{i}")
        cle = f"quiz_reponse_{etat['graine']}_{i}"
        if q["format"] == "nombre":
            reponse = st.text_input("Ta réponse (un nombre)", key=cle, disabled=correction is not None,
                                    placeholder="ex. 12,5")
        else:
            reponse = st.radio("Ta réponse", q["options"], index=None, key=cle, disabled=correction is not None,
                               horizontal=q["format"] == "vrai_faux")
        if correction is None:
            if st.button("Valider", key=f"quiz_valider_{i}", disabled=reponse in (None, ""),
                         icon=":material/check:"):
                etat["corrections"][i] = quiz.corriger(q, reponse)
                st.rerun()
            return
        if correction["juste"]:
            st.success(f"**Bonne réponse** : {correction['bonne']}", icon=":material/check_circle:")
        else:
            st.error(f"**Pas tout à fait.** Ta réponse : {correction['reponse']} — bonne réponse : "
                     f"**{correction['bonne']}**", icon=":material/cancel:")
        st.markdown(f":material/calculate: **Le calcul.** {q['explication']}")
        if not correction["juste"] and q["terme"]:
            mini_cours(q["terme"], f"quiz_cours_{i}")
        if q["montrer"]:
            st.button("Montre-moi comment trouver la réponse", key=f"quiz_montrer_{i}", icon=":material/near_me:",
                      on_click=preparer_montrer, args=(q,))


for numero, question in enumerate(etat["questions"]):
    afficher_question(numero, question)


# ---------------------------------------------------------------------------
# Score final
# ---------------------------------------------------------------------------

if all(c is not None for c in etat["corrections"]):
    resume = quiz.bilan(etat["questions"], etat["corrections"])
    st.subheader("Ton score")
    colonne_score, colonne_texte = st.columns([1, 3], vertical_alignment="center")
    colonne_score.metric("Score", f"{resume['justes']} / {resume['total']}", f"{resume['pourcentage']} %",
                         delta_color="off")
    colonne_texte.markdown(resume["commentaire"])
    if resume["ratees"]:
        st.markdown("**Points à revoir** : " + ", ".join(resume["themes_a_revoir"]) + ".")
        for numero, terme in enumerate(resume["termes_a_revoir"]):
            mini_cours(terme, f"quiz_cours_bilan_{numero}")
    else:
        st.success("Aucune erreur : bravo !", icon=":material/trophy:")
