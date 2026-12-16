"""
Interface des graphiques 3D et multi-variables (appelée par la page Visualisation, ce n'est pas une page).
Toute la logique est dans modules/graphiques_avances.py : ici, seulement les widgets et l'affichage.

Démarche proposée à l'utilisateur :
1. il choisit les variables à étudier -> une suggestion de graphique, avec une phrase d'explication ;
2. il choisit le type (seuls les types possibles avec son fichier sont proposés) ;
3. chaque champ ne propose que les colonnes compatibles (nombres, catégories, temps...) ;
4. aperçu, garde-fous (échantillon, manquants...), avertissement 3D, alternative 2D, mini-cours, dashboard.
"""

import streamlit as st

from modules import graphiques_avances as G
from modules.dashboard import nouvel_element
from modules.graphiques import PALETTES, creer_figure
from vues import commun

NOMS_ROLES = {"nombre": "nombre", "date": "date", "categorie": "catégorie"}


def champ_simple(df, type_g: str, champ: str, requis: bool, defaut, roles: dict):
    """Une liste déroulante qui ne propose que les colonnes compatibles avec ce champ."""
    options = ([] if requis else [None]) + G.colonnes_possibles(df, type_g, champ, roles)
    index = options.index(defaut) if defaut in options else 0
    # La clé contient la valeur par défaut : une nouvelle suggestion remet le champ sur sa valeur proposée
    return st.selectbox(G.libelle_champ(type_g, champ), options, index=index, key=f"avance_{type_g}_{champ}_{defaut}",
                        format_func=lambda c: "(aucune)" if c is None else f"{c}  ·  {NOMS_ROLES[roles[c]]}")


def reglages(df, roles: dict) -> dict | None:
    """Colonne de gauche. Renvoie la définition du graphique, ou None si aucun type n'est possible."""
    variables = st.multiselect("Variables à étudier", list(df.columns), key="avance_variables",
                               help="Choisis 2 à 6 colonnes : je propose le graphique adapté à leur nombre et à leur type.")
    type_suggere, suggestion, phrase = G.suggerer(df, variables, roles)
    # Autopilote : la définition qu'il construit geste par geste remplace la suggestion
    imposee = commun.valeur_imposee("visualisation.avance")
    if imposee:
        type_suggere, suggestion = imposee["type"], G.definition_avancee(**imposee)
        phrase = "L'autopilote règle ce graphique."
    if type_suggere:
        st.info(f"**Suggestion : {G.TYPES_AVANCES[type_suggere].lower()}.** {phrase}", icon=":material/lightbulb:")
    else:
        st.info(phrase, icon=":material/lightbulb:")

    raisons = G.types_possibles(df, roles)
    possibles = [t for t in G.TYPES_AVANCES if not raisons[t]]
    impossibles = [f"{G.TYPES_AVANCES[t]} ({raisons[t]})" for t in G.TYPES_AVANCES if raisons[t]]
    if not possibles:
        st.warning("Aucun graphique multi-variables n'est possible avec ce fichier : " + " ; ".join(impossibles) + ".",
                   icon=":material/warning:")
        return None
    index = possibles.index(type_suggere) if type_suggere in possibles else 0
    type_g = st.selectbox("Type de graphique", possibles, index=index, format_func=G.TYPES_AVANCES.get,
                          key=f"avance_type_{type_suggere}")
    if impossibles:
        st.caption("Non proposés avec ce fichier : " + " ; ".join(impossibles) + ".")

    proposee = suggestion if type_g == type_suggere else {}
    definition = G.definition_avancee(type=type_g)
    for champ, regle in G.CHAMPS[type_g].items():
        if champ == "colonnes":
            options = G.colonnes_possibles(df, type_g, champ, roles)
            defaut = [c for c in proposee.get("colonnes", []) if c in options] or options[:regle[1]]
            definition["colonnes"] = st.multiselect(
                G.libelle_champ(type_g, champ), options, default=defaut, max_selections=regle[2],
                key=f"avance_{type_g}_colonnes_{'|'.join(defaut)}",
                help=f"Entre {regle[1]} et {regle[2]} colonnes. Seules les colonnes compatibles sont proposées.")
        else:
            possibles_champ = G.colonnes_possibles(df, type_g, champ, roles)
            defaut = proposee.get(champ)
            if defaut is None and regle[1]:   # champ obligatoire : une colonne pas encore prise
                prises = [definition.get(c) for c in ("x", "y", "z")]
                defaut = next((c for c in possibles_champ if c not in prises), None)
            definition[champ] = champ_simple(df, type_g, champ, regle[1], defaut, roles)

    if type_g == "surface":
        methode = proposee.get("methode", "cases")
        definition["methode"] = st.radio("Construction de la grille", list(G.METHODES), format_func=G.METHODES.get,
                                         index=list(G.METHODES).index(methode), key=f"avance_methode_{methode}",
                                         help="Moyenne par case : honnête, avec des trous là où il n'y a pas de données. "
                                              "Interpolation : surface lisse, mais elle invente entre les points.")
    if type_g == "surface" or (type_g == "densite" and definition.get("z")):
        conseil = G.finesse_conseillee(len(df))
        definition["finesse"] = st.slider("Finesse de la grille (cases par côté)", G.FINESSE[0], G.FINESSE[1], conseil,
                                          key=f"avance_finesse_{conseil}",
                                          help=f"Conseillé pour {len(df)} lignes : {conseil} (environ 4 lignes par case).")

    with st.expander("Personnalisation", icon=":material/palette:"):
        definition["titre"] = st.text_input("Titre", key="avance_titre",
                                            placeholder="(titre automatique)")
        definition["palette"] = st.selectbox("Palette de couleurs", list(PALETTES), key="avance_palette")
    return definition


def changer_alternative(type_g: str):
    st.session_state[f"avance_alternative_{type_g}"] = not st.session_state.get(f"avance_alternative_{type_g}", False)


def apercu(df, definition: dict, filtres: list[dict]):
    """Colonne de droite : le graphique, ses garde-fous, l'alternative 2D, le mini-cours, l'ajout au dashboard."""
    type_g = definition["type"]
    figure, messages = creer_figure(df, definition)
    if figure is None:
        for message in messages:
            st.warning(message, icon=":material/warning:")
        return
    if type_g in G.TYPES_3D:
        st.warning(G.AVERTISSEMENT_3D, icon=":material/view_in_ar:")
    commun.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="avance_figure")
    for message in messages:
        st.caption(f":material/info: {message}")

    boutons = st.container(horizontal=True)
    if boutons.button("Ajouter au dashboard", type="primary", icon=":material/add_chart:", key="avance_ajouter"):
        titre = definition["titre"] or G.titre_auto(G.valider(df, definition))
        commun.ajouter_au_dashboard(nouvel_element("graphique", titre, definition, filtres))
        st.toast(f"« {titre} » ajouté au dashboard", icon=":material/check_circle:")
    alternative = st.session_state.get(f"avance_alternative_{type_g}", False)
    if type_g in G.TYPES_3D:
        boutons.button("Masquer l'alternative 2D" if alternative else "Voir une alternative en 2D",
                       icon=":material/flip:", key="avance_bouton_2d", on_click=changer_alternative, args=(type_g,))
    if type_g in G.TYPES_3D and alternative:
        definition_2d, explication = G.alternative_2d(df, definition)
        figure_2d, messages_2d = creer_figure(df, definition_2d)
        st.markdown(f"**Alternative en 2D : {G.TYPES_AVANCES[definition_2d['type']].lower()}.** {explication}")
        if figure_2d is not None:
            commun.plotly_chart(figure_2d, width="stretch", config={"displaylogo": False}, key="avance_figure_2d")
        for message in messages_2d:
            st.caption(f":material/info: {message}")

    usage, lecture, piege = G.COURS[type_g]
    with st.expander(f"Mini-cours : {G.TYPES_AVANCES[type_g]}", icon=":material/school:"):
        st.markdown(f"**À quoi ça sert.** {usage}\n\n**Comment le lire.** {lecture}\n\n**Le piège.** {piege}")


def section(df, filtres: list[dict]):
    """Le contenu de la famille « 3D et multi-variables » de la page Visualisation."""
    roles = G.roles_colonnes(df)   # calculé une fois par affichage (quelques millisecondes, même sur 50 000 lignes)
    colonne_reglages, colonne_apercu = st.columns([1, 2], gap="large")
    with colonne_reglages:
        definition = reglages(df, roles)
    if definition is None:
        return
    commun.noter_widget("visualisation.avance", definition)  # suivi des flèches du guide
    with colonne_apercu:
        apercu(df, definition, filtres)
