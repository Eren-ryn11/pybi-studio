"""
Page « Visualisation » : explorer les données avec des graphiques et des KPI,
puis les ajouter au dashboard.
On utilise les données préparées (après les étapes de la page Préparation).
"""

import streamlit as st

from modules.dashboard import nouvel_element
from modules.filtres import appliquer_filtres
from modules.graphiques import (
    AGREGATIONS, PALETTES, PERIODES, TRIS, TYPES_AGREGES, TYPES_AVEC_COULEUR, TYPES_AVEC_ETIQUETTES,
    TYPES_AVEC_ORIENTATION, TYPES_AVEC_TRI, TYPES_GRAPHIQUES,
    colonnes_groupe, colonnes_par_role, creer_figure, definition_par_defaut, suggerer_graphique,
    titre_automatique, types_compatibles,
)
from modules.kpi import CALCULS, calculer_kpi, calculs_possibles, libelle_par_defaut
from modules.types_colonnes import detecter_type, role_colonne
from vues import commun, correlations, graphiques_avances


NOMS_ROLES = {"nombre": "nombre", "date": "date", "categorie": "catégorie"}


def section_filtres(df):
    """Filtres de la page. Renvoie (données filtrées, filtres)."""
    filtres_actuels = st.session_state.get("filtres_visu", [])
    titre = f"Filtres ({len(filtres_actuels)} actif(s))" if filtres_actuels else "Filtres"
    with st.expander(titre, icon=":material/filter_alt:"):
        filtres = commun.formulaire_filtres(df, "visu", filtres_actuels)
        if st.button("Réinitialiser les filtres", icon=":material/filter_alt_off:", disabled=not filtres):
            st.session_state["filtres_visu"] = []
            commun.effacer_cles(("visu_",))
            st.rerun()
    st.session_state["filtres_visu"] = filtres

    df_filtre, messages = appliquer_filtres(df, filtres)
    commun.signaler_filtres("Visualisation", filtres, len(df_filtre), len(df))
    for message in messages:
        st.warning(message, icon=":material/warning:")
    st.caption(f":material/filter_alt: {len(df_filtre):,} ligne(s) retenue(s) sur {len(df):,}".replace(",", " "))
    return df_filtre, filtres


def reglages_graphique(df) -> dict:
    """Colonne de gauche : choix des colonnes, du type et des options. Renvoie la définition."""
    x = st.selectbox("Axe X", list(df.columns), index=commun.index_impose("visualisation.x", df.columns),
                     format_func=lambda c: f"{c}  ·  {NOMS_ROLES[role_colonne(df[c])]}")
    if role_colonne(df[x]) == "categorie" and detecter_type(df[x]) == "Date":
        st.caption(":material/lightbulb: Cette colonne contient des dates écrites en texte. Convertissez-la "
                   "en date (Préparation → Changer le type) pour la regrouper par jour, mois ou année.")

    options_y = [None] + [c for c in colonnes_par_role(df, "nombre") if c != x]
    y = st.selectbox("Axe Y (valeur)", options_y, index=commun.index_impose("visualisation.y", options_y),
                     format_func=lambda c: "(aucune : compter les lignes)" if c is None else c)

    # Suggestion automatique, et seulement les types compatibles avec les colonnes choisies
    type_suggere, explication = suggerer_graphique(df, x, y)
    st.info(f"**Suggestion : {TYPES_GRAPHIQUES[type_suggere].lower()}.** {explication}", icon=":material/lightbulb:")
    types = types_compatibles(df, x, y)
    type_g = st.selectbox("Type de graphique", types, index=commun.index_impose("visualisation.type", types,
                                                                                types.index(type_suggere)),
                          format_func=TYPES_GRAPHIQUES.get)

    definition = definition_par_defaut(type=type_g, x=x, y=y)
    if type_g == "chaleur":
        st.caption("La carte de chaleur utilise toutes les colonnes de nombres (les axes X et Y sont ignorés).")
        definition.update(x=None, y=None)
    else:
        if type_g in TYPES_AGREGES and y is not None:
            definition["agregation"] = st.selectbox("Calcul", list(AGREGATIONS), format_func=AGREGATIONS.get,
                                                    index=commun.index_impose("visualisation.agregation", AGREGATIONS))
        if type_g in TYPES_AVEC_COULEUR:
            options_couleur = [None] + [c for c in colonnes_groupe(df) if c not in (x, y)]
            definition["couleur"] = st.selectbox("Couleur / groupe", options_couleur,
                                                 format_func=lambda c: "(aucun)" if c is None else c)
        if type_g in ("barres", "lignes") and role_colonne(df[x]) == "date":
            definition["periode"] = st.selectbox("Regrouper les dates par", [None, *PERIODES],
                                                 index=commun.index_impose("visualisation.periode", [None, *PERIODES], 2),
                                                 format_func=lambda p: "(pas de regroupement)" if p is None else PERIODES[p])

    with st.expander("Personnalisation", icon=":material/palette:"):
        definition["titre"] = st.text_input("Titre", placeholder=titre_automatique(definition))
        definition["palette"] = st.selectbox("Palette de couleurs", list(PALETTES))
        if type_g in TYPES_AVEC_TRI:
            definition["tri"] = st.selectbox("Tri", list(TRIS), format_func=TRIS.get)
            definition["top_n"] = st.number_input("Top N (0 = toutes les catégories)", 0, 100, 0)
        if type_g in TYPES_AVEC_ORIENTATION:
            definition["orientation"] = st.radio("Orientation", ["verticale", "horizontale"], horizontal=True,
                                                 format_func=str.capitalize)
        if type_g in TYPES_AVEC_ETIQUETTES:
            definition["etiquettes"] = st.toggle("Afficher les valeurs", value=type_g == "chaleur")
    return definition


FAMILLES = {"classiques": "Classiques (X / Y)", "avances": "3D et multi-variables"}


def section_graphique(df, filtres):
    # Pendant l'autopilote, la famille est celle qu'il impose (« Classiques » par défaut) : une autre clé
    # crée un nouveau widget qui s'ouvre sur cette valeur
    impose = commun.valeur_imposee("visualisation.famille", "classiques")
    cle = f"visu_famille_autopilote_{impose}" if commun.CLE_IMPOSES in st.session_state else "visu_famille"
    famille = st.segmented_control("Famille de graphiques", list(FAMILLES), default=impose, required=True,
                                   format_func=FAMILLES.get, key=cle)
    commun.noter_widget("visualisation.famille", famille)  # suivi des flèches du guide
    if famille == "avances":
        graphiques_avances.section(df, filtres)
        return
    colonne_reglages, colonne_apercu = st.columns([1, 2], gap="large")
    with colonne_reglages:
        definition = reglages_graphique(df)
    commun.noter_widget("visualisation.graphique", definition)  # suivi des flèches du guide

    with colonne_apercu:
        figure, messages = creer_figure(df, definition)
        if figure is None:
            for message in messages:
                st.warning(message, icon=":material/warning:")
            return
        commun.plotly_chart(figure, width="stretch", config={"displaylogo": False})
        for message in messages:
            st.caption(f":material/info: {message}")

        if st.button("Ajouter au dashboard", type="primary", icon=":material/add_chart:"):
            titre = definition["titre"] or titre_automatique(definition)
            commun.ajouter_au_dashboard(nouvel_element("graphique", titre, definition, filtres))
            st.toast(f"« {titre} » ajouté au dashboard", icon=":material/check_circle:")


def section_kpi(df, filtres):
    c1, c2, c3 = st.columns(3)
    colonne = c1.selectbox("Colonne du KPI", [None, *df.columns],
                           index=commun.index_impose("kpi.colonne", [None, *df.columns]),
                           format_func=lambda c: "(toutes les lignes)" if c is None else c)
    calculs = calculs_possibles(df, colonne)
    calcul = c2.selectbox("Calcul du KPI", calculs, index=commun.index_impose("kpi.calcul", calculs), format_func=CALCULS.get)
    kpi = {"colonne": colonne, "calcul": calcul}
    commun.noter_widget("visualisation.kpi", kpi)  # suivi des flèches du guide
    kpi["libelle"] = c3.text_input("Libellé", placeholder=libelle_par_defaut(kpi)) or libelle_par_defaut(kpi)

    resultat = calculer_kpi(df, kpi)
    colonne_apercu, _ = st.columns([1, 2])
    colonne_apercu.metric(kpi["libelle"], resultat["texte"])
    if resultat["message"]:
        st.warning(resultat["message"], icon=":material/warning:")

    if st.button("Ajouter le KPI au dashboard", type="primary", icon=":material/add:",
                 disabled=resultat["valeur"] is None):
        commun.ajouter_au_dashboard(nouvel_element("kpi", kpi["libelle"], kpi, filtres))
        st.toast(f"KPI « {kpi['libelle']} » ajouté au dashboard", icon=":material/check_circle:")


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Visualisation")
commun.exiger_donnees()
df = commun.obtenir_donnees()

df_filtre, filtres = section_filtres(df)
if df_filtre.empty:
    st.warning("Aucune ligne ne correspond aux filtres. Élargissez-les ou cliquez sur « Réinitialiser les filtres ».",
               icon=":material/filter_alt_off:")
    st.stop()

ONGLETS = [":material/bar_chart: Graphique", ":material/speed: Indicateur (KPI)", ":material/grid_on: Corrélations"]
# Pendant l'autopilote, une clé propre à l'onglet choisi crée de NOUVEAUX onglets : ils s'ouvrent sur « default »
# (de simples onglets existants ne changent pas d'onglet ouvert). Hors autopilote : aucune clé, comme avant.
# Le guide peut aussi demander un onglet (« visu_onglet_demande », ex. après l'action « analyser les corrélations »).
impose = commun.onglet_impose("visualisation.onglet", ONGLETS) or next(
    (l for l in ONGLETS if st.session_state.get("visu_onglet_demande") and l.endswith(st.session_state["visu_onglet_demande"])), None)
onglet_graphique, onglet_kpi, onglet_correlations = st.tabs(ONGLETS, default=impose,
                                                            key=f"visu_onglets_{impose}" if impose else None)
with onglet_graphique:
    section_graphique(df_filtre, filtres)
with onglet_kpi:
    section_kpi(df_filtre, filtres)
with onglet_correlations:
    correlations.section(df_filtre)

nb_elements = len(commun.obtenir_dashboard()["elements"])
if nb_elements:
    st.page_link("vues/dashboard.py", label=f"Voir le dashboard ({nb_elements} élément(s))", icon=":material/dashboard:")
