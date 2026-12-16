"""
Panneau du guide (affiché à droite de chaque page par app.py ; ce n'est pas une page).

Pourquoi une colonne « collante » à droite ?
- la barre latérale contient déjà le menu, et elle est trop étroite pour une discussion ;
- une fenêtre (st.dialog) ou un menu (st.popover) masquerait la page ou se fermerait à chaque clic ;
- une colonne à droite ne recouvre rien, et le CSS « position: sticky » (voir commun.appliquer_style)
  la garde à l'écran pendant que l'on fait défiler la page. On peut la masquer depuis la barre latérale.

Ce fichier ne contient que l'affichage et l'exécution des actions :
la logique (quoi dire, quoi proposer) est dans modules/guide/moteur.py,
les micro-étapes de « Montre-moi » dans modules/guide/guidage.py,
les couleurs et le découpage de la conversation dans modules/guide/conversation.py.
"""

import json
from pathlib import Path

import streamlit as st

from modules import correlations
from modules.chargement import ErreurChargement, charger_fichier, lister_exemples
from modules.dashboard import nouvel_element
from modules.graphiques import AGREGATIONS, PERIODES, TYPES_GRAPHIQUES, titre_automatique
from modules.guide import conversation, evenements, guidage, moteur
from modules.guide.conversation import PALETTE_GUIDE
from modules.guide.llm_groq import client_groq
from modules.guide.plan import OPERATIONS_PREPARATION, PAGES
from modules.kpi import CALCULS
from modules.ml import ErreurML, entrainer_et_comparer, modeles_par_defaut
from modules.preparation import CASSES, METHODES_ABERRANTES, METHODES_MANQUANTS, TYPES, decrire_etape
from vues import assistant_ia, commun


CLE_GUIDE = "guide"
DOSSIER_EXEMPLES = Path(__file__).resolve().parent.parent / "data"
SCRIPT_GUIDAGE = Path(__file__).resolve().parent.parent / "assets" / "guidage.js"
SCRIPT_FLECHES = Path(__file__).resolve().parent.parent / "assets" / "fleches.js"  # outils communs avec l'autopilote
# Textes des choix des listes de l'application : cités par le guide, ils s'affichent en bleu néon
OPTIONS_INTERFACE = [OPERATIONS_PREPARATION, METHODES_MANQUANTS, METHODES_ABERRANTES, CASSES, TYPES,
                     TYPES_GRAPHIQUES, AGREGATIONS, PERIODES, CALCULS, {cle: p["titre"] for cle, p in PAGES.items()}]


def obtenir_guide() -> dict:
    if CLE_GUIDE not in st.session_state:
        st.session_state[CLE_GUIDE] = moteur.nouveau_guide()
    return st.session_state[CLE_GUIDE]


def obtenir_llm():
    """
    La fonction qui appelle l'IA, ou None (mode sans IA).
    Pour les tests, une fausse IA peut être placée dans st.session_state["llm_de_test"].
    """
    if "llm_de_test" in st.session_state:
        return st.session_state["llm_de_test"]
    cle, modele, _ = assistant_ia.cle_active()   # clé collée dans l'app, sinon secrets.toml, sinon variable d'env.
    return client_groq(cle, modele) if cle else None


def etat_application() -> dict:
    """Ce que le moteur du guide a besoin de connaître de l'application."""
    return {
        "df": commun.obtenir_donnees(),
        "journal": commun.obtenir_journal(),
        "exemples": [chemin.name for chemin in lister_exemples(DOSSIER_EXEMPLES)],
        "historique": commun.obtenir_historique(),
        "dashboard": commun.obtenir_dashboard(),
        "resultats_ml": st.session_state.get("ml_resultats"),
    }


# ---------------------------------------------------------------------------
# Exécution d'une action VALIDÉE (mêmes fonctions que les boutons des pages)
# ---------------------------------------------------------------------------

def executer(action: dict | None, guide: dict):
    """Exécute l'action puis ouvre la page où l'on voit le résultat (st.switch_page relance l'application)."""
    if action is None:
        st.rerun()
    nom, p = action["nom"], action["parametres"]
    st.session_state[commun.CLE_ACTION_GUIDE] = True  # les événements seront marqués « guide »
    try:
        page = executer_sans_naviguer(nom, p, guide)
    finally:
        st.session_state[commun.CLE_ACTION_GUIDE] = False
    if page:
        st.switch_page(PAGES[page]["fichier"])
    st.rerun()


def executer_sans_naviguer(nom: str, p: dict, guide: dict) -> str | None:
    """Modifie la mémoire de l'application. Renvoie la page à ouvrir ensuite."""
    if nom != "analyser_correlations":
        st.session_state.pop("visu_onglet_demande", None)   # la Visualisation rouvre sur son premier onglet
    if nom == "aller_a_la_page":
        return p["page"]

    if nom == "choisir_exemple":
        try:
            df, infos = charger_fichier(p["fichier"], (DOSSIER_EXEMPLES / p["fichier"]).read_bytes())
        except ErreurChargement as erreur:
            moteur.dire(guide, f":material/error: {erreur}")
            return None
        commun.enregistrer_donnees(df, p["fichier"], infos)
        return "donnees"

    if nom == "appliquer_etape_preparation":
        commun.ajouter_etape(p["etape"])  # comme le bouton « Appliquer »
        st.session_state["message_preparation"] = decrire_etape(p["etape"])
        return "preparation"

    if nom == "definir_graphique":
        definition = p["definition"]  # comme le bouton « Ajouter au dashboard »
        commun.ajouter_au_dashboard(nouvel_element("graphique", definition["titre"] or titre_automatique(definition),
                                                   definition, []))
        return "dashboard"

    if nom == "ajouter_kpi":
        commun.ajouter_au_dashboard(nouvel_element("kpi", p["libelle"], p, []))
        return "dashboard"

    if nom == "definir_filtre":
        dashboard = commun.obtenir_dashboard()
        dashboard["filtres"] = [f for f in dashboard["filtres"] if f["colonne"] != p["filtre"]["colonne"]] + [p["filtre"]]
        commun.effacer_cles(("dash_",))  # les widgets de filtre repartent des filtres enregistrés
        if not dashboard["elements"]:
            moteur.dire(guide, "Filtre enregistré : il s'appliquera dès que le dashboard contiendra des éléments.")
        return "dashboard"

    if nom == "construire_dashboard":
        for kpi in p["kpis"]:
            commun.ajouter_au_dashboard(nouvel_element("kpi", kpi["libelle"], kpi, []), noter=False)
        for definition in p["graphiques"]:
            titre = definition["titre"] or titre_automatique(definition)
            commun.ajouter_au_dashboard(nouvel_element("graphique", titre, definition, []), noter=False)
        commun.obtenir_dashboard()["titre"] = p["titre"]
        commun.journaliser("dashboard_construit", {"titre": p["titre"], "nb_kpis": len(p["kpis"]),
                                                   "nb_graphiques": len(p["graphiques"])})
        return "dashboard"

    if nom == "analyser_correlations":
        # Comme si l'utilisateur ouvrait l'onglet et choisissait la cible : l'onglet calcule et affiche le reste
        st.session_state["corr_cible_demandee"] = p["cible"]
        st.session_state["corr_methode_demandee"] = p["methode"]
        st.session_state["visu_onglet_demande"] = "Corrélations"
        df = commun.obtenir_donnees()
        details = {"cible": p["cible"], "methode": p["methode"], "plus_liees": []}
        if p["cible"]:
            gardees, _ = correlations.colonnes_analysables(df)
            resultat = correlations.analyser(df, gardees[:correlations.MAX_COLONNES], p["cible"], p["methode"])
            details["plus_liees"] = [{"colonne": l["Variable"], "force": round(float(l["Force du lien"]), 2),
                                      "mesure": l["Mesure"]}
                                     for l in correlations.lien_avec_cible(resultat).dropna().head(3).to_dict("records")]
            details["fuites"] = [f["colonne"] for f in correlations.fuites(resultat)]
        commun.journaliser("correlations_analysees", details)
        return "visualisation"

    if nom == "entrainer_modele":
        df = commun.obtenir_donnees()
        cible, tache, colonnes = p["cible"], p["tache"], p["colonnes"]
        choix = modeles_par_defaut(int(df[cible].notna().sum()))  # modèles cochés par défaut sur la page
        try:
            with st.spinner("Entraînement des modèles…"):
                resultats = entrainer_et_comparer(df, cible, colonnes, tache, choix_modeles=choix)
        except ErreurML as erreur:
            moteur.dire(guide, f":material/error: {erreur}")
            return None
        # On règle les widgets de la page Machine Learning comme si l'utilisateur l'avait fait
        version = st.session_state.get(commun.CLE_VERSION, 0)
        st.session_state["ml_cible"] = cible
        st.session_state[f"ml_tache_{cible}"] = tache
        st.session_state[f"ml_colonnes_{cible}_{version}"] = colonnes
        commun.effacer_cles(("ml_modele_", "ml_reglage_"))  # cases et réglages reviennent à leurs valeurs par défaut
        commun.enregistrer_modele(resultats, commun.configuration_modele(cible, colonnes, tache, choix, None))
        return "machine_learning"
    return None


# ---------------------------------------------------------------------------
# « Montre-moi » : flèches (assets/guidage.js) et suivi par Python
# ---------------------------------------------------------------------------

def etat_guidage() -> dict:
    """Ce que Python observe pour valider une micro-étape : widgets déclarés par la page, page, journal."""
    return {"widgets": commun.widgets_declares(), "page": st.session_state.get("page_ouverte"),
            "journal": commun.obtenir_journal()}


def injecter_fleches(guide: dict):
    """
    Envoie au navigateur les indications à montrer (ou None pour effacer la flèche).
    st.html exécute le script directement dans la page (pas d'iframe). Le repère « pybi-guidage-ancre »
    disparaît avec le panneau : le script efface alors sa flèche.
    """
    config = guidage.pour_le_navigateur(guide.get("guidage"), st.session_state.get("page_ouverte"))
    st.html(f'<span id="pybi-guidage-ancre" hidden></span><script>{script_avec_config(SCRIPT_GUIDAGE, config)}</script>',
            unsafe_allow_javascript=True)


def script_avec_config(fichier: Path, config) -> str:
    """Les outils communs des flèches (fleches.js), puis le script demandé, avec sa configuration en JSON."""
    # Chaque « < » est écrit \u003c : un nom de colonne ne peut ni fermer la balise <script>, ni ressembler
    # à une balise (le filtre de sécurité de Streamlit, DOMPurify, supprimerait alors tout le script)
    donnees = json.dumps(config, ensure_ascii=False).replace("<", "\\u003c")
    return SCRIPT_FLECHES.read_text(encoding="utf-8") + "\n" + fichier.read_text(encoding="utf-8").replace("__CONFIG__", donnees)


def style_guide():
    """
    CSS du guide, fabriqué à partir de PALETTE_GUIDE (la palette est définie une seule fois).
    Chaque message est dans un conteneur de clé guide_msg_<genre>_<numéro> : Streamlit lui donne
    la classe CSS « st-key-guide_msg_<genre>_<numéro> », que l'on cible ici.
    """
    p = PALETTE_GUIDE
    regles = [f"""
    /* Couleur du texte de chaque genre de message */
    [class*="st-key-guide_msg_{genre}_"] [data-testid="stMarkdownContainer"] {{ color: {p[genre]}; }}"""
              for genre in conversation.GENRES]
    regles.append(f"""
    /* Noms des boutons, listes et éléments à sélectionner, cités par le guide : bleu néon */
    .pybi-element {{ color: {p['element']}; font-weight: 600; }}
    /* Récapitulatif : liseré rouge à gauche (repérable aussi sans les couleurs) */
    [class*="st-key-guide_msg_recap_"] [data-testid="stChatMessage"] {{
        border-left: 3px solid {p['recap']}; background: {lueur(p['recap'], 0.07)};
    }}
    /* Trait blanc entre deux étapes (cliquable pour une étape passée) */
    [class*="st-key-guide_trait_"] {{ border-top: 2px solid {p['trait']}; padding-top: 2px; margin: 6px 0 2px; }}
    [class*="st-key-guide_trait_"] button p, [class*="st-key-guide_trait_"] p {{ font-size: 0.78rem; opacity: 0.85; }}
    /* Carte du guidage en cours */
    .st-key-guide_carte_guidage {{ border-color: {p['element']} !important; box-shadow: 0 0 10px {lueur(p['element'], 0.35)}; }}""")
    regles.append(css_fleches())
    st.html(commun.adapter_css("<style>" + "".join(regles) + "</style>", {"#FFFFFF": "#1A1A22"}))


def lueur(couleur: str, opacite: float) -> str:
    """« #00E5FF » -> « rgba(0, 229, 255, 0.5) » (pour les ombres lumineuses)."""
    rouge, vert, bleu = (int(couleur[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({rouge}, {vert}, {bleu}, {opacite})"


def css_fleches() -> str:
    """CSS de la flèche, de la bulle et du plan B (créés par assets/fleches.js) : guide ET autopilote."""
    p = PALETTE_GUIDE
    return f"""
    /* Flèche, bulle et plan B */
    .pybi-fleche {{
        position: fixed; z-index: 1000000; width: 46px; height: 46px; cursor: help;
        color: {p['element']}; filter: drop-shadow(0 0 6px {lueur(p['element'], 0.9)});
    }}
    .pybi-fleche svg {{ animation: pybi-rebond 0.9s ease-in-out infinite; }}
    .pybi-fleche[data-sens="gauche"] {{ transform: rotate(180deg); }}
    .pybi-fleche[data-sens="bas"] {{ transform: rotate(90deg); }}
    @keyframes pybi-rebond {{ 0%, 100% {{ transform: translateX(-5px); }} 50% {{ transform: translateX(3px); }} }}
    @media (prefers-reduced-motion: reduce) {{ .pybi-fleche svg {{ animation: none; }} }}
    .pybi-bulle, .pybi-plan-b {{
        position: fixed; z-index: 1000001; background: #0B1A22; color: {p['element']};
        border: 1px solid {p['element']}; border-radius: 10px; box-shadow: 0 0 14px {lueur(p['element'], 0.45)};
    }}
    .pybi-bulle {{ max-width: 280px; padding: 8px 12px; font-size: 0.85rem; pointer-events: none; }}
    .pybi-plan-b {{
        left: 50%; bottom: 20px; transform: translateX(-50%); width: min(560px, 90vw);
        padding: 10px 16px; border: 2px dashed {p['element']}; font-size: 0.9rem;
    }}"""


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def entete(guide: dict, llm):
    st.markdown("#### :material/assistant: Guide")
    if llm is not None and guide["ia_active"] and not guide["erreur_ia"]:
        st.caption(":green[:material/cloud_done:] IA Groq connectée")
    elif llm is not None and guide["ia_active"]:
        st.caption(":orange[:material/cloud_off:] IA momentanément indisponible : mode sans IA")
    else:
        st.caption(":material/cloud_off: Mode sans IA (parcours guidé)")
        if llm is None:
            st.caption("Pour activer l'assistant IA, collez une clé Groq gratuite dans le volet « Assistant IA "
                       "(optionnel) » de la barre latérale.")


def progression(guide: dict):
    plan = guide["plan"]
    if not plan:
        return
    faites = sum(e["statut"] != "a_faire" for e in plan)
    courante = next((e for e in plan if e["statut"] == "a_faire"), None)
    texte = f"Étape : {courante['titre']}" if courante else "Analyse terminée"
    st.progress(faites / len(plan), text=f"{texte} ({faites}/{len(plan)})")


def discussion(guide: dict, app: dict):
    """
    La conversation, découpée en parties (une par étape). Entre deux parties, un trait blanc ;
    celui d'une étape passée est un bouton : on y revient pour poser une question ou refaire l'action.
    """
    df = app["df"]
    noms = conversation.noms_elements(guidage.ELEMENTS_INTERFACE, OPTIONS_INTERFACE,
                                      df.columns if df is not None else [], app["exemples"])
    parties = conversation.decouper_par_etapes(guide["messages"][-60:], guide["plan"])
    numero = 0
    with st.container(height=420, key="guide_messages", autoscroll=True):
        for position, partie in enumerate(parties):
            for message in partie["messages"]:
                numero += 1
                genre = message.get("genre", message["role"])
                avatar = ":material/assistant:" if message["role"] == "guide" else ":material/person:"
                with st.container(key=f"guide_msg_{genre}_{numero}"):
                    with st.chat_message("assistant" if message["role"] == "guide" else "user", avatar=avatar):
                        st.markdown(commun.adapter_css(conversation.mettre_en_forme(message["texte"], noms)), unsafe_allow_html=True)
            if position < len(parties) - 1:
                trait_de_fin(guide, partie, position)


def trait_de_fin(guide: dict, partie: dict, position: int):
    """Trait blanc de fin de partie. Cliquable si c'est une étape passée du plan."""
    if partie["passee"] and partie["etape"] != guide["retour"]:
        if st.button(f"Fin de l'étape « {partie['titre']} » · y revenir", key=f"guide_trait_{position}",
                     icon=":material/history:", type="tertiary", width="stretch",
                     help="Revenir sur cette étape : poser une question, ou refaire l'action avec les flèches"):
            moteur.revenir_a_etape(guide, partie["etape"])
            st.rerun()
    else:
        with st.container(key=f"guide_trait_{position}"):
            st.caption(f"Fin de la partie « {partie['titre']} »")


def legende():
    """Rappel des couleurs, écrit dans chaque couleur (le sens ne repose pas seulement sur la couleur)."""
    p = PALETTE_GUIDE
    morceaux = [("guide", "guide"), ("utilisateur", "toi"), ("element", "éléments à utiliser"),
                ("explication", "explications"), ("recap", "récapitulatifs")]
    texte = " · ".join(f'<span style="color: {p[genre]}">{nom}</span>' for genre, nom in morceaux)
    st.caption(commun.adapter_css(f"Couleurs : {texte}", {"#FFFFFF": "#1A1A22"}), unsafe_allow_html=True)


def carte_guidage(guide: dict):
    """Le guidage en cours : l'instruction écrite (toujours visible, c'est aussi le plan B) et ses boutons."""
    suivi = guide["guidage"]
    indications = guidage.indications(suivi, st.session_state.get("page_ouverte"))
    if not indications:
        return
    with st.container(border=True, key="guide_carte_guidage"):
        faites = suivi["position"]
        st.markdown(f"**:material/near_me: Guidage** — indication {faites + 1} sur {len(suivi['micro'])}")
        noms = set(guidage.ELEMENTS_INTERFACE) | {i["cible"].get("option") or "" for i in indications}
        for indication in indications:
            st.markdown(commun.adapter_css(conversation.mettre_en_forme(indication["consigne"], noms)), unsafe_allow_html=True)
        derniere = indications[-1]
        if derniere["reussite"]["genre"] == "lu":
            if st.button("C'est vu, suivant", icon=":material/arrow_forward:", type="primary", width="stretch"):
                moteur.passer_indication(guide)
                st.rerun()
        c1, c2 = st.columns(2)
        if derniere["reussite"]["genre"] != "lu" and c1.button("Passer cette indication", width="stretch",
                                                                help="Si tu ne peux pas faire cette action"):
            moteur.passer_indication(guide)
            st.rerun()
        if c2.button("Arrêter le guidage", icon=":material/close:", width="stretch"):
            moteur.arreter_guidage(guide)
            st.rerun()


def controles(guide: dict, app: dict, llm):
    """Boutons adaptés au moment de la conversation. Chaque clic met à jour le guide, puis relance."""
    phase = guide["phase"]

    if guide["action_proposee"]:
        st.caption(f"Proposition : {moteur.decrire_action(guide['action_proposee'])}")
        c1, c2 = st.columns(2)
        if c1.button("Oui, fais-le", type="primary", width="stretch"):
            executer(moteur.confirmer_action(guide, True), guide)
        if c2.button("Non merci", width="stretch"):
            executer(moteur.confirmer_action(guide, False), guide)
        return

    if phase == "question_but":
        c1, c2 = st.columns(2)
        if c1.button("Oui, je le connais", width="stretch"):
            moteur.repondre_connait_but(guide, True, app)
            st.rerun()
        if c2.button("Non, aide-moi", width="stretch"):
            moteur.repondre_connait_but(guide, False, app)
            st.rerun()

    elif phase == "attente_donnees":
        st.caption("Charger un exemple :")
        for fichier in app["exemples"]:
            if st.button(fichier, icon=":material/table_chart:", width="stretch"):
                executer({"nom": "choisir_exemple", "parametres": {"fichier": fichier}}, guide)

    elif phase == "choix_objectif":
        for numero, objectif in enumerate(guide["propositions"]):
            if st.button(f"Objectif {numero + 1}", help=objectif["texte"], width="stretch"):
                moteur.choisir_objectif(guide, numero, app)
                st.rerun()

    elif guide["question"] and not guide["question"].get("libre"):
        question = guide["question"]  # mode sans IA : choix multiples
        choix = st.radio("Ta réponse", range(len(question["choix"])), index=None,
                         format_func=lambda i: question["choix"][i], key=f"qcm_{question['evenement']['numero']}")
        if st.button("Valider ma réponse", type="primary", disabled=choix is None, width="stretch"):
            moteur.repondre_question(guide, app, llm, index=choix)
            st.rerun()
        if st.button("Passer", width="stretch"):
            moteur.passer_question(guide, app)
            st.rerun()

    elif guide["question"]:
        st.caption("Réponds avec tes mots dans le champ ci-dessous.")
        if st.button("Passer la question", width="stretch"):
            moteur.passer_question(guide, app)
            st.rerun()

    elif guide["retour"]:
        if st.button("Remontre-moi cette étape", icon=":material/visibility:", type="primary", width="stretch"):
            executer(moteur.montre_moi(guide, app), guide)
        if st.button("Revenir à l'étape en cours", icon=":material/undo:", width="stretch"):
            moteur.revenir_au_present(guide, app)
            st.rerun()

    elif phase == "en_cours":
        if st.button("Fais-le pour moi", icon=":material/bolt:", type="primary", width="stretch"):
            executer(moteur.fais_le(guide, app), guide)
        if st.button("Montre-moi", icon=":material/visibility:", width="stretch"):
            executer(moteur.montre_moi(guide, app), guide)
        if st.button("Étape suivante", icon=":material/skip_next:", width="stretch"):
            moteur.etape_suivante(guide, app)
            st.rerun()


def afficher_panneau():
    """Le panneau complet. Appelé par app.py AVANT la page (voir relancer_si_nouveaux_evenements)."""
    guide = obtenir_guide()
    llm = obtenir_llm()
    app = etat_application()
    # Le guide réagit d'abord à ce qui s'est passé depuis son dernier affichage
    moteur.suivre_guidage(guide, etat_guidage())
    moteur.traiter_evenements(guide, app, llm)

    style_guide()
    with st.container(key="panneau_guide"):
        entete(guide, llm)
        if guide["phase"] == "inactif":
            st.markdown("Je t'accompagne de l'import des données jusqu'au dashboard : je te dis où cliquer, "
                        "je commente tes choix et je peux agir pour toi.")
            if st.button("Démarrer une analyse", type="primary", icon=":material/rocket_launch:", width="stretch"):
                moteur.demarrer(guide, app)
                st.rerun()
            if guide.get("guidage"):   # flèches lancées depuis une autre page (ex. bouton du Quiz)
                carte_guidage(guide)
        else:
            progression(guide)
            discussion(guide, app)
            legende()
            if guide.get("guidage"):
                carte_guidage(guide)
            controles(guide, app, llm)
            texte = st.chat_input("Écris au guide…", key="guide_saisie")
            st.caption("Ex. « explique-moi la médiane », « un dashboard du total par catégorie »")
            if texte:
                executer(moteur.message_utilisateur(guide, texte, app, llm), guide)
            if st.button("Recommencer", icon=":material/restart_alt:", type="tertiary"):
                moteur.demarrer(guide, app)
                st.rerun()

        if llm is not None:
            with st.expander("Ce qui est envoyé à l'IA", icon=":material/shield:"):
                st.caption("Uniquement les noms de colonnes, leurs types, des statistiques (min, médiane, effectifs...), "
                           "les étapes déjà faites et les derniers messages. Jamais les lignes de ton fichier.")
                if guide["dernier_envoi"]:
                    st.caption("Dernier envoi :")
                    st.json(guide["dernier_envoi"], expanded=False)

        # Flèches de « Montre-moi » (toujours envoyé : une configuration vide efface la flèche)
        injecter_fleches(guide)


def relancer_si_nouveaux_evenements():
    """
    Appelée par app.py APRÈS la page. Le panneau, dessiné avant, n'a pas encore vu ce que la page vient de faire :
    - une micro-étape réussie (widget choisi, bouton cliqué) : la flèche doit passer à la suivante ;
    - une action notée dans le journal : le guide doit la commenter.
    Dans ces deux cas, on relance une fois l'affichage.
    """
    guide = st.session_state.get(CLE_GUIDE)
    if not guide or guide["phase"] == "inactif":
        return
    if moteur.suivre_guidage(guide, etat_guidage()):
        st.rerun()
    if evenements.dernier_numero(commun.obtenir_journal()) > guide["vu_jusqua"]:
        st.rerun()
