"""
Mode Autopilote (interface) : panneau d'explication à droite, lecteur bleu néon fixé en bas de l'écran.

La logique (but, scénario, gestes, lecteur) est dans modules/guide/autopilote.py. Ici :
- chaque étape se JOUE geste par geste : une flèche (assets/autopilote.js) vise l'élément, la bulle explique,
  une onde montre le clic ; puis PYTHON fait le vrai changement (valeur d'une liste, action de la liste blanche
  exécutée avec les MÊMES fonctions que les boutons des pages, vues/guide.py) ;
- on garde un instantané de l'état après chaque étape : une étape rejouée repart de l'état d'AVANT elle ;
- on fait avancer la lecture toute seule grâce à st.fragment(run_every=...) ;
- à la fin d'une étape, une question de compréhension (QCM du guide, ou réponse libre évaluée par l'IA).

L'autopilote travaille sur une COPIE : l'état de l'application est sauvegardé au départ
(« sauvegarde ») et remis tel quel par « Annuler tout ». Les données originales ne sont jamais modifiées.
"""

import copy
import time
from pathlib import Path

import streamlit as st

from modules.chargement import lister_exemples
from modules.guide import autopilote, evenements, moteur
from modules.guide.conversation import PALETTE_GUIDE
from modules.guide.mode_scripte import cle_question, cours, question_comprehension
from modules.guide.plan import PAGES
from modules.preparation import rejouer
from vues import commun, guide

CLE = "autopilote"                    # le lecteur (dictionnaire de modules/guide/autopilote.py)
CLE_SAUVEGARDE = "autopilote_sauvegarde"
CLE_PROPOSITIONS = "autopilote_propositions"
CLE_MODE = "autopilote_mode"          # l'interrupteur de la barre latérale
CLE_PAGE_A_OUVRIR = "autopilote_page_a_ouvrir"   # page à rouvrir après « Annuler tout » (voir ouvrir_page_demandee)
BLEU = PALETTE_GUIDE["element"]       # bleu néon du lecteur
VERT = PALETTE_GUIDE["explication"]   # vert néon des explications
SCRIPT = Path(__file__).resolve().parent.parent / "assets" / "autopilote.js"
# La flèche ne vise jamais un élément du panneau de l'autopilote, du lecteur ou du guide
EXCLURE = ".st-key-panneau_autopilote, .st-key-autopilote_lecteur, .st-key-panneau_guide"


def en_lecture() -> bool:
    """Vrai pendant qu'un scénario est chargé (en lecture ou en pause)."""
    return st.session_state.get(CLE) is not None


# ---------------------------------------------------------------------------
# États : capture, chargement, calcul d'une étape
# ---------------------------------------------------------------------------

def capturer(resultat: str = "", erreur: str | None = None) -> dict:
    """
    Instantané de l'état de l'application. Le DataFrame n'y est PAS copié : il se reconstruit en rejouant
    l'historique sur les données originales (rapide et toujours identique). Le dashboard (petit) et le modèle
    (long à recalculer) sont gardés tels quels.
    """
    ml = None
    if st.session_state.get("ml_resultats") is not None:
        ml = {"resultats": st.session_state["ml_resultats"], "configuration": st.session_state.get("ml_configuration")}
    return {"historique": list(commun.obtenir_historique()), "dashboard": copy.deepcopy(commun.obtenir_dashboard()),
            "ml": ml, "journal": list(commun.obtenir_journal()), "resultat": resultat, "erreur": erreur}


def appliquer_ml(ml: dict | None):
    """Remet le modèle et règle les widgets de la page Machine Learning comme après son entraînement."""
    commun.effacer_cles(("ml_", "sim_"))
    if ml is None or not ml.get("configuration"):
        return
    cible, colonnes, tache, _, choix, _ = ml["configuration"]
    version = st.session_state.get(commun.CLE_VERSION, 0)
    st.session_state["ml_cible"] = cible
    st.session_state[f"ml_tache_{cible}"] = tache
    st.session_state[f"ml_colonnes_{cible}_{version}"] = list(colonnes)
    st.session_state["ml_resultats"] = ml["resultats"]
    st.session_state["ml_configuration"] = commun.configuration_modele(cible, list(colonnes), tache, list(choix), None)


def charger(etat: dict, donnees=None):
    """Met un instantané dans la mémoire de l'application : les pages l'affichent comme d'habitude."""
    df = donnees if donnees is not None else rejouer(commun.obtenir_originales(), etat["historique"])
    commun.remplacer_preparation(df, list(etat["historique"]))
    commun.remplacer_dashboard(copy.deepcopy(etat["dashboard"]))
    appliquer_ml(etat["ml"])
    st.session_state[commun.CLE_JOURNAL] = list(etat["journal"])


def executer_etape(etape: dict) -> str | None:
    """Exécute l'action de l'étape (mêmes fonctions que les boutons). Renvoie un message d'erreur, ou None."""
    if etape["action"] is None:
        return None
    temoin = moteur.nouveau_guide()  # recueille les messages d'erreur de l'exécution
    st.session_state[commun.CLE_ACTION_GUIDE] = True
    try:
        guide.executer_sans_naviguer(etape["action"]["nom"], etape["action"]["parametres"], temoin)
    except Exception as erreur:  # une étape impossible ne doit pas arrêter toute la lecture
        return f"{erreur}"
    finally:
        st.session_state[commun.CLE_ACTION_GUIDE] = False
    erreurs = [m["texte"] for m in temoin["messages"] if ":material/error:" in m["texte"]]
    return erreurs[0].replace(":material/error: ", "") if erreurs else None


def calculer_etape(auto: dict, i: int):
    """
    Calcule l'instantané APRÈS l'étape i, à partir de celui d'avant (rien n'est enregistré à moitié :
    si le calcul est interrompu par une pause ou un clic, il recommencera proprement).
    On note aussi l'événement du journal qui servira à la question de compréhension.
    """
    avant = auto["etats"][i - 1] if i > 0 else st.session_state[CLE_SAUVEGARDE]
    charger(avant, avant.get("donnees"))
    df_avant = commun.obtenir_donnees()
    nb_evenements = len(commun.obtenir_journal())
    etape = auto["etapes"][i]
    with st.spinner(f"Autopilote : {etape['titre']}…"):
        erreur = executer_etape(etape)
    resultats_ml = st.session_state.get("ml_resultats")
    resultat = autopilote.resultat_etape(etape, df_avant, commun.obtenir_donnees(), commun.obtenir_dashboard(),
                                         resultats_ml, erreur)
    etat = capturer(resultat, erreur)
    nouveaux = [e for e in commun.obtenir_journal()[nb_evenements:] if cle_question(e)]
    etat["evenement"] = nouveaux[-1] if nouveaux else None
    auto["etats"][i] = etat


def calculer_jusqua(auto: dict, position: int):
    """Calcule (une seule fois, sans animation) les instantanés des étapes jusqu'à « position » comprise."""
    for i in range(position + 1):
        if i not in auto["etats"]:
            calculer_etape(auto, i)


def etat_avant(auto: dict, position: int) -> dict:
    """L'état de l'application juste AVANT l'étape (celui d'après l'étape précédente, ou le départ)."""
    calculer_jusqua(auto, position - 1)
    return auto["etats"][position - 1] if position > 0 else st.session_state[CLE_SAUVEGARDE]


def imposer(valeurs: dict):
    """
    Effet réel d'un geste « choisir » / « saisir » / onglet : les widgets des pages affichent la valeur
    (commun.index_impose). Les deux listes de la page Machine Learning ont une clé : on règle leur valeur.
    """
    if not valeurs:
        return
    st.session_state.setdefault(commun.CLE_IMPOSES, {}).update(valeurs)
    if "ml.cible" in valeurs:
        st.session_state["ml_cible"] = valeurs["ml.cible"]
    if "ml.colonnes" in valeurs:
        version = st.session_state.get(commun.CLE_VERSION, 0)
        st.session_state[f"ml_colonnes_{st.session_state.get('ml_cible')}_{version}"] = list(valeurs["ml.colonnes"])


def faire_action(auto: dict):
    """
    Le clic qui exécute l'action de l'étape. Déjà calculée (étape rejouée) : on recharge son instantané,
    identique, sans tout recalculer (un modèle prend plusieurs secondes). Une seule fois par passage.
    """
    if auto["action_faite"]:
        return
    if auto["position"] not in auto["etats"]:
        calculer_etape(auto, auto["position"])
    charger(auto["etats"][auto["position"]])
    auto["action_faite"] = True


def appliquer_a_faire(auto: dict):
    """
    Applique les effets notés par le lecteur (modules/guide/autopilote.py, « a_faire ») :
    « debut » = recharger l'état d'AVANT l'étape (une étape rejouée repart vraiment de zéro) ;
    (« geste », n) = l'effet réel du geste n (valeur d'un widget, page ouverte, action exécutée).
    """
    gestes = autopilote.gestes(auto)
    while auto["a_faire"]:
        quoi = auto["a_faire"].pop(0)
        if quoi == "debut":
            avant = etat_avant(auto, auto["position"])
            charger(avant, avant.get("donnees"))
            st.session_state[commun.CLE_IMPOSES] = {}
            auto["page"] = next((g["page"] for g in gestes if g["page"]), auto["etapes"][auto["position"]]["page"])
        else:
            g = gestes[quoi[1]]
            imposer(g["imposer"])
            if g["aller"]:
                auto["page"] = g["aller"]
            if g["action"]:
                faire_action(auto)
    if autopilote.en_fin_d_etape(auto):
        faire_action(auto)  # étape sans geste d'action (ou sans action) : son état final est enregistré


def page_voulue(auto: dict) -> str:
    """La page à afficher : celle du geste en cours, ou celle du résultat à la fin de l'étape."""
    if autopilote.en_fin_d_etape(auto):
        return auto["etapes"][auto["position"]]["page"]
    return autopilote.gestes(auto)[auto["micro"]]["page"] or auto["page"]


def poser_question(auto: dict):
    """Fin d'étape : la question du guide sur le but de l'action, si l'étape en a une. La lecture se met en pause."""
    auto["question_posee"] = True
    evenement = auto["etats"][auto["position"]].get("evenement")
    question = question_comprehension(evenement) if evenement else None
    if question is None:
        return
    question["libre"] = guide.obtenir_llm() is not None  # avec IA : réponse libre ; sans IA : choix multiples
    auto["question"] = question
    autopilote.mettre_en_pause(auto, time.time())


def synchroniser(auto: dict):
    """
    Appelée avant la page, à chaque relance : effets en attente, question de fin d'étape,
    début du compte à rebours, puis ouverture de la bonne page.
    """
    appliquer_a_faire(auto)
    if autopilote.en_fin_d_etape(auto) and not auto["question_posee"]:
        if auto["questions"]:
            poser_question(auto)
        auto["question_posee"] = True  # questions désactivées : on ne la posera pas après coup
    if auto["lecture"] and auto["debut"] is None:
        auto["debut"] = time.time()  # le geste s'affiche maintenant : son temps commence maintenant
    page = page_voulue(auto)
    if st.session_state.get("page_ouverte") != page:
        st.switch_page(PAGES[page]["fichier"])  # relance l'application sur la bonne page


# ---------------------------------------------------------------------------
# Démarrer, adopter, annuler, reprendre la main
# ---------------------------------------------------------------------------

def demarrer(but: str, objectif: dict | None = None):
    df = commun.obtenir_donnees()
    with st.spinner("Construction du scénario…"):
        scenario = autopilote.construire_scenario(but, df, guide.obtenir_llm(), objectif)
    if scenario["objectif"] is None:  # but trop vague : on propose des buts
        st.session_state[CLE_PROPOSITIONS] = autopilote.buts_proposes(df)
        return
    st.session_state.pop(CLE_PROPOSITIONS, None)
    sauvegarde = capturer()
    sauvegarde["donnees"] = df  # le DataFrame exact de départ (simple référence : il n'est jamais modifié)
    sauvegarde["page"] = st.session_state.get("page_ouverte", "donnees")
    st.session_state[CLE_SAUVEGARDE] = sauvegarde
    st.session_state[CLE] = autopilote.nouvel_autopilote(but, scenario)


def terminer():
    """Sort de l'autopilote. Le guide ne commente pas après coup toutes les actions de l'autopilote."""
    st.session_state.pop(CLE, None)
    st.session_state.pop(CLE_SAUVEGARDE, None)
    st.session_state.pop(commun.CLE_IMPOSES, None)  # les listes des pages redeviennent libres
    st.session_state[CLE_MODE] = False
    etat_guide = st.session_state.get(guide.CLE_GUIDE)
    if etat_guide:
        etat_guide["vu_jusqua"] = evenements.dernier_numero(commun.obtenir_journal())


def reprendre_la_main():
    """L'utilisateur continue seul à partir de l'étape affichée : son état est déjà dans l'application."""
    commun.journaliser("autopilote_termine", {"etape": st.session_state[CLE]["position"] + 1, "choix": "reprise"})
    terminer()


def adopter():
    """Garde le résultat final (le bouton n'apparaît qu'à la dernière étape, déjà affichée)."""
    commun.journaliser("autopilote_termine", {"etape": len(st.session_state[CLE]["etapes"]), "choix": "adopte"})
    terminer()


def annuler_tout():
    """Remet l'application exactement comme avant l'autopilote, et rouvre la page où l'on était."""
    sauvegarde = st.session_state[CLE_SAUVEGARDE]
    charger(sauvegarde, sauvegarde["donnees"])
    terminer()
    # st.switch_page ne marche pas dans un callback de bouton : app.py ouvrira la page au début de la relance
    st.session_state[CLE_PAGE_A_OUVRIR] = sauvegarde["page"]


def ouvrir_page_demandee():
    """Appelée par app.py au début de chaque exécution."""
    page = st.session_state.pop(CLE_PAGE_A_OUVRIR, None)
    if page:
        st.switch_page(PAGES[page]["fichier"])


# ---------------------------------------------------------------------------
# Style : lecteur fixé en bas (bleu néon), explications en vert néon
# ---------------------------------------------------------------------------

def style():
    st.html(commun.adapter_css(f"""<style>
    /* Le lecteur : barre fixée en bas de l'écran, bordure bleu néon.
       z-index au-dessus de la barre latérale, sinon elle cache le début du lecteur */
    .st-key-autopilote_lecteur {{
        position: fixed; bottom: 0; left: 0; right: 0; z-index: 1000001;
        background: #0A0A10 !important; border-top: 2px solid {BLEU};
        box-shadow: 0 -4px 24px {BLEU}55; padding: 0.5rem 2rem 0.7rem 2rem;
    }}
    /* Place libre sous les pages pour que le lecteur ne cache rien */
    [data-testid="stMain"] {{ padding-bottom: 210px; }}
    /* La barre de progression (curseur et compte à rebours) en bleu néon, au lieu du rose du thème */
    /* piste : on fait « tourner » le rose vers le bleu (garde la différence partie lue / partie à venir) */
    .st-key-autopilote_lecteur [role="group"] > div > div:first-child {{ filter: hue-rotate(216deg) saturate(1.4); }}
    /* poignée */
    .st-key-autopilote_lecteur [role="group"] > div > div[style*="absolute"] {{
        background-color: {BLEU} !important; box-shadow: 0 0 10px {BLEU} !important; }}
    .st-key-autopilote_lecteur [data-testid="stSliderThumbValue"] {{ color: {BLEU} !important; }}
    .st-key-autopilote_lecteur [data-testid="stProgress"] div div div div {{ background-color: {BLEU} !important; }}
    /* Repères des étapes : l'étape affichée est soulignée en bleu */
    [class*="st-key-auto_repere_"] button {{ border-color: {BLEU}66; color: {BLEU}; font-size: 0.8rem; }}
    .st-key-auto_repere_actuel button {{ background: {BLEU} !important; box-shadow: 0 0 12px {BLEU}; }}
    .st-key-auto_repere_actuel button p {{ color: #0A0A10 !important; font-weight: 600; }}
    /* Explications de l'étape : vert néon */
    .st-key-autopilote_explication, .st-key-autopilote_explication p,
    .st-key-autopilote_explication li {{ color: {VERT}; }}
    .st-key-autopilote_explication {{ border-left: 3px solid {VERT}; padding-left: 0.8rem; }}
    /* Petite fenêtre : le lecteur se fait plus discret (la barre reste cliquable pour aller à une étape) */
    @media (max-height: 760px), (max-width: 900px) {{
        .st-key-autopilote_lecteur [class*="st-key-auto_repere_"] {{ display: none; }}
        .st-key-autopilote_lecteur {{ padding: 0.3rem 1rem 0.4rem 1rem; }}
        [data-testid="stMain"] {{ padding-bottom: 150px; }}
    }}
    /* Question de compréhension : encadré bleu néon */
    .st-key-autopilote_question {{ border: 1px solid {BLEU} !important; box-shadow: 0 0 12px {BLEU}55; }}
    {guide.css_fleches()}
    /* Flèche de l'autopilote : au-dessus du lecteur ; son glissement est calculé par assets/autopilote.js */
    .pybi-fleche-auto {{ z-index: 1000002; cursor: default; }}
    .pybi-fleche-auto.pybi-pause svg {{ animation-play-state: paused; }}
    .pybi-bulle-auto {{ z-index: 1000003; max-width: 320px; font-size: 0.9rem; }}
    /* L'onde du clic : un cercle bleu qui grandit et s'efface */
    .pybi-onde {{ position: fixed; z-index: 1000002; width: 16px; height: 16px; margin: -8px 0 0 -8px;
        border: 3px solid {BLEU}; border-radius: 50%; pointer-events: none; animation: pybi-onde 0.8s ease-out forwards; }}
    @keyframes pybi-onde {{ from {{ transform: scale(1); opacity: 1; }} to {{ transform: scale(5); opacity: 0; }} }}
    @media (prefers-reduced-motion: reduce) {{ .pybi-onde {{ animation: none; }} }}
    /* Plan B : petit message discret en haut à droite, la lecture continue */
    .pybi-auto-discret {{ position: fixed; top: 64px; right: 16px; z-index: 1000003; max-width: 320px;
        padding: 6px 10px; font-size: 0.8rem; color: {BLEU}; background: #0B1A22; border: 1px dashed {BLEU};
        border-radius: 8px; opacity: 0.9; }}
    </style>""", {"#0A0A10": "#FFFFFF"}))


# ---------------------------------------------------------------------------
# Panneau (colonne de droite)
# ---------------------------------------------------------------------------

def panneau_depart():
    """Mode Autopilote activé, rien en lecture : on demande le but."""
    st.markdown("### :material/smart_toy: Autopilote")
    st.caption("Donne ton but : l'application fait toute l'analyse sous tes yeux, étape par étape. "
               "Elle travaille sur une copie : rien n'est gardé sans ton accord.")
    if not commun.donnees_chargees():
        st.info("Charge d'abord un fichier (page Données) ou un exemple :", icon=":material/upload_file:")
        for chemin in lister_exemples(guide.DOSSIER_EXEMPLES):
            if st.button(chemin.name, key=f"auto_exemple_{chemin.name}", icon=":material/dataset:", width="stretch"):
                guide.executer_sans_naviguer("choisir_exemple", {"fichier": chemin.name}, moteur.nouveau_guide())
                st.rerun()
        return
    but = st.text_area("Ton but", key="autopilote_but", height=90,
                       placeholder="Ex. « savoir quels facteurs influencent la panne »")
    if st.button("Lancer l'autopilote", type="primary", icon=":material/play_circle:", width="stretch",
                 disabled=not (but or "").strip()):
        demarrer(but)
        st.rerun()
    propositions = st.session_state.get(CLE_PROPOSITIONS)
    if propositions:
        st.warning("Ton but est un peu vague pour moi. Choisis un de ces buts adaptés à ton fichier :",
                   icon=":material/help:")
        for numero, objectif in enumerate(propositions):
            if st.button(objectif["texte"], key=f"auto_proposition_{numero}", width="stretch"):
                demarrer(objectif["texte"], objectif)
                st.rerun()
    st.caption("Mode " + ("IA (Groq) : le scénario est proposé par l'IA puis vérifié." if guide.obtenir_llm()
                          else "sans IA : le scénario est construit par des règles."))


def panneau_question(auto: dict):
    """La question de compréhension (fin d'étape) : QCM sans IA, réponse libre évaluée par l'IA sinon."""
    question = auto["question"]
    with st.container(border=True, key="autopilote_question"):
        st.markdown(f"**:material/quiz: {question['question']}**")
        if question["libre"]:
            st.text_input("Ta réponse", key=f"auto_reponse_{auto['rejeu']}",
                          placeholder="Explique avec tes mots à quoi servait cette action")
        else:
            st.radio("Ta réponse", range(len(question["choix"])), index=None, key=f"auto_qcm_{auto['rejeu']}",
                     format_func=lambda i: question["choix"][i])
        st.button("Valider ma réponse", type="primary", width="stretch", on_click=repondre, key="auto_valider")
        st.button("Passer", width="stretch", on_click=repondre, kwargs={"passer": True}, key="auto_passer")


def repondre(passer: bool = False):
    """Évalue la réponse avec la fonction du guide (moteur.repondre_question), puis la lecture reprend."""
    auto = st.session_state[CLE]
    question = auto["question"]
    if not passer:
        temoin = moteur.nouveau_guide()  # le guide écrit son avis dans ses messages : on le récupère
        temoin["question"] = question
        if question["libre"]:
            texte = (st.session_state.get(f"auto_reponse_{auto['rejeu']}") or "").strip()
            if not texte:
                return
            moteur.repondre_question(temoin, guide.etat_application(), guide.obtenir_llm(), texte=texte)
            auto["avis"] = {"juste": None, "texte": temoin["messages"][-1]["texte"]}
        else:
            index = st.session_state.get(f"auto_qcm_{auto['rejeu']}")
            if index is None:
                return
            moteur.repondre_question(temoin, guide.etat_application(), None, index=index)
            auto["avis"] = {"juste": index == question["bonne"], "texte": temoin["messages"][-1]["texte"]}
    auto["question"] = None
    autopilote.reprendre(auto, time.time())
    auto["ecoule"] = 0.0  # le temps de fin d'étape repart : on a le temps de lire l'avis


def panneau_lecture(auto: dict):
    """Pendant la lecture : l'étape, ses explications en vert, le geste en cours, le résultat réel, le mini-cours."""
    etape = auto["etapes"][auto["position"]]
    etat = auto["etats"].get(auto["position"], {}) if auto["action_faite"] else {}
    st.markdown("### :material/smart_toy: Autopilote")
    st.caption(f"But : {auto['objectif']['texte']} · scénario {'proposé par l IA' if auto['source'] == 'ia' else 'par règles'}"
               .replace("l IA", "l'IA"))
    for message in auto["messages"]:
        st.caption(f":material/info: {message}")
    st.markdown(f"#### Étape {auto['position'] + 1} / {len(auto['etapes'])} : {etape['titre']}")
    gestes = autopilote.gestes(auto)
    if gestes and not autopilote.en_fin_d_etape(auto):
        g = gestes[auto["micro"]]
        st.caption(f":material/near_me: Geste {auto['micro'] + 1} / {len(gestes)} : {g['geste'] or 'je montre'} "
                   f"— {g['cible']['libelle']}")
    if auto["question"]:
        panneau_question(auto)
    if auto["avis"]:
        alerte = st.success if auto["avis"]["juste"] else st.info if auto["avis"]["juste"] is None else st.warning
        alerte(auto["avis"]["texte"], icon=":material/school:")
    explication = etape["explication"]
    with st.container(key="autopilote_explication"):
        st.markdown(f"**Ce que je fais.** {explication['quoi']}")
        if explication["pourquoi"]:
            st.markdown(f"**Pourquoi.** {explication['pourquoi']}")
        if explication["lecture"]:
            st.markdown(f"**Comment lire le résultat.** {explication['lecture']}")
        if etat.get("resultat"):
            st.markdown(f"**{etat['resultat']}**")
    if etat.get("erreur"):
        st.warning(etat["erreur"], icon=":material/warning:")
    if etape.get("terme"):
        with st.expander(f"Mini-cours : {etape['terme']}", icon=":material/school:"):
            st.markdown(cours(etape["terme"], df=commun.obtenir_donnees(), objectif=auto["objectif"],
                              resultats=st.session_state.get("ml_resultats")))

    if autopilote.derniere(auto):
        st.markdown(autopilote.bilan(auto, commun.obtenir_donnees(),
                                     len(st.session_state[CLE_SAUVEGARDE]["historique"]),
                                     commun.obtenir_historique(), commun.obtenir_dashboard(),
                                     st.session_state.get("ml_resultats")))
        st.button("Adopter ce résultat", type="primary", icon=":material/check_circle:", width="stretch",
                  on_click=adopter, key="auto_adopter")
    st.button("Annuler tout", icon=":material/undo:", width="stretch", on_click=annuler_tout, key="auto_annuler",
              help="Remet l'application exactement comme avant l'autopilote.")


def afficher_panneau():
    """Appelé par app.py AVANT la page : l'état du geste en cours est appliqué avant que la page ne s'affiche."""
    style()
    auto = st.session_state.get(CLE)
    with st.container(key="panneau_autopilote"):
        if auto is None:
            panneau_depart()
            return
        synchroniser(auto)
        panneau_lecture(auto)


# ---------------------------------------------------------------------------
# Lecteur (fixé en bas) et avance automatique
# ---------------------------------------------------------------------------

def basculer_lecture():
    auto = st.session_state[CLE]
    if auto["lecture"]:
        autopilote.mettre_en_pause(auto, time.time())
    else:
        autopilote.reprendre(auto, time.time())


def changer_position(decalage: int | None = None, position: int | None = None):
    """Précédente, Suivante, repère ou barre : l'étape repart de son DÉBUT (elle se rejoue)."""
    auto = st.session_state[CLE]
    autopilote.commencer_etape(auto, position if position is not None else auto["position"] + decalage)


def rejouer_etape():
    autopilote.commencer_etape(st.session_state[CLE], st.session_state[CLE]["position"])


def barre_deplacee():
    changer_position(position=st.session_state["auto_barre"])


def vitesse_changee():
    st.session_state[CLE]["vitesse"] = st.session_state["auto_vitesse"] or "normal"


def questions_changees():
    st.session_state[CLE]["questions"] = st.session_state["auto_questions"]


def minuteur():
    """
    Avance automatique. Ce fragment est relancé SEUL toutes les demi-secondes (st.fragment(run_every=0.5)) :
    il ne redessine que la petite barre de temps. Quand le temps du geste est écoulé, il note le geste
    comme fait et demande une relance complète (st.rerun(scope="app")) : synchroniser() applique alors
    son effet réel, et la flèche passe au geste suivant.
    """
    auto = st.session_state.get(CLE)
    if auto is None or not auto["lecture"] or auto["question"]:
        return
    if auto["debut"] is None:
        auto["debut"] = time.time()
    restant = autopilote.temps_restant(auto, time.time())
    duree = autopilote.duree_actuelle(auto)
    quoi = "Étape suivante" if autopilote.en_fin_d_etape(auto) else "Geste suivant"
    st.progress(min(1.0, max(0.0, 1 - restant / duree)), text=f"{quoi} dans {max(0, round(restant))} s")
    if restant <= 0:
        if autopilote.avancer(auto) == "fin_etape":
            autopilote.etape_suivante(auto)
        st.rerun(scope="app")


def injecter_choregraphie(auto: dict):
    """
    Envoie au navigateur le geste à montrer (assets/autopilote.js, après les outils de assets/fleches.js).
    Le repère « pybi-auto-ancre » disparaît avec le lecteur : le script efface alors sa flèche.
    """
    config = autopilote.config_fleche(auto, time.time(), EXCLURE)
    st.html(f'<span id="pybi-auto-ancre" hidden></span><script>{guide.script_avec_config(SCRIPT, config)}</script>',
            unsafe_allow_javascript=True)


def afficher_lecteur():
    """La barre de lecture bleu néon, fixée en bas de l'écran."""
    auto = st.session_state.get(CLE)
    if auto is None:
        return
    etapes = auto["etapes"]
    with st.container(key="autopilote_lecteur"):
        injecter_choregraphie(auto)
        # La barre : un clic n'importe où (ou un glissement) va directement à cette étape
        st.session_state["auto_barre"] = auto["position"]
        st.select_slider("Étape", options=list(range(len(etapes))), key="auto_barre", on_change=barre_deplacee,
                         format_func=lambda i: f"{i + 1}. {etapes[i]['titre']}", label_visibility="collapsed")
        # Un repère par étape, avec son nom
        with st.container(horizontal=True, gap="small"):
            for i, etape in enumerate(etapes):
                cle = "auto_repere_actuel" if i == auto["position"] else f"auto_repere_{i}"
                st.button(f"{i + 1}. {etape['titre'][:22]}", key=cle, on_click=changer_position,
                          kwargs={"position": i}, type="tertiary" if i != auto["position"] else "secondary",
                          help=etape["titre"])
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button("Précédente", icon=":material/skip_previous:", key="auto_precedente", on_click=changer_position,
                      args=(-1,), disabled=auto["position"] == 0)
            st.button("Pause" if auto["lecture"] else "Lecture", key="auto_lecture", on_click=basculer_lecture,
                      icon=":material/pause:" if auto["lecture"] else ":material/play_arrow:", type="primary",
                      disabled=auto["question"] is not None)
            st.button("Suivante", icon=":material/skip_next:", key="auto_suivante", on_click=changer_position,
                      args=(1,), disabled=autopilote.derniere(auto))
            st.button("Rejouer cette étape", icon=":material/replay:", key="auto_rejouer", on_click=rejouer_etape,
                      help="Repart de l'état d'avant l'étape et refait chaque geste.")
            st.session_state["auto_vitesse"] = auto["vitesse"]
            st.segmented_control("Vitesse", autopilote.VITESSES, key="auto_vitesse", on_change=vitesse_changee,
                                 format_func=lambda v: v.capitalize(), label_visibility="collapsed")
            st.session_state["auto_questions"] = auto["questions"]
            st.toggle("Questions de compréhension", key="auto_questions", on_change=questions_changees,
                      help="À la fin de chaque étape, une question sur le but de l'action. Désactive pour regarder en continu.")
            st.button("Reprendre la main", icon=":material/pan_tool:", key="auto_reprendre", on_click=reprendre_la_main,
                      help="Quitte la lecture : tu continues toi-même à partir de l'étape affichée.")
            # Le fragment n'est relancé QUE pendant la lecture : en pause (ou pendant une question), aucune relance
            actif = auto["lecture"] and not auto["question"]
            st.fragment(minuteur, run_every=0.5 if actif else None)()
