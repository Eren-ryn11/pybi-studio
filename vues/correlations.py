"""
Onglet « Corrélations » de la page Visualisation (ce n'est pas une page).
Toute la logique est dans modules/correlations.py : ici, seulement les widgets et l'affichage.

1. Choix des colonnes (identifiants, constantes et dates exclus automatiquement) et d'une cible facultative.
2. Matrice de la force du lien (une mesure adaptée à chaque type de paire), tableau CSV.
3. Avec une cible : classement des variables, phrases, fuites de données, lien vers le Machine Learning.
4. Paires redondantes et encadré « corrélation n'est pas causalité ».
"""

import streamlit as st

from modules import correlations as C
from modules.ml import analyser_explicatives
from vues import commun

AUCUNE = "(aucune)"


@st.cache_data(show_spinner="Calcul des corrélations…")
def analyse_en_cache(df, colonnes: tuple, cible: str | None, methode: str):
    return C.analyser(df, list(colonnes), cible, methode)


def utiliser_dans_ml(cible: str, variables: list[str]):
    """Bouton (callback) : règle la page Machine Learning avec cette cible et ces variables, puis l'ouvre."""
    df = commun.obtenir_donnees()
    possibles = [a["colonne"] for a in analyser_explicatives(df, cible)]
    version = st.session_state.get(commun.CLE_VERSION, 0)
    st.session_state["ml_cible"] = cible
    st.session_state[f"ml_tache_{cible}"] = "automatique"
    st.session_state[f"ml_colonnes_{cible}_{version}"] = [v for v in variables if v in possibles]
    st.session_state["corr_aller_ml"] = True


def section(df):
    """Le contenu de l'onglet « Corrélations »."""
    if st.session_state.pop("corr_aller_ml", False):   # st.switch_page ne peut pas être appelé dans un callback
        st.switch_page("vues/machine_learning.py")
    if len(df) < C.MIN_LIGNES:
        st.info(f"Seulement {len(df)} ligne(s) : il en faut au moins {C.MIN_LIGNES} pour qu'une corrélation ait un "
                "sens.", icon=":material/info:")
        return
    gardees, exclues = C.colonnes_analysables(df)
    if len(gardees) < 2:
        st.info("Il faut au moins deux colonnes analysables (nombres ou catégories) pour mesurer un lien.",
                icon=":material/info:")
        return

    # --- Réglages ---
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        defaut = gardees[:C.MAX_COLONNES]
        version = st.session_state.get(commun.CLE_VERSION, 0)
        colonnes = st.multiselect("Colonnes à analyser", gardees, default=defaut, max_selections=C.MAX_COLONNES,
                                  key=f"corr_colonnes_{version}",
                                  help=f"Toutes par défaut (au plus {C.MAX_COLONNES}). Les identifiants, les colonnes "
                                       "constantes et les dates sont exclus automatiquement.")
        if len(gardees) > C.MAX_COLONNES:
            st.caption(f":material/info: {len(gardees)} colonnes analysables : seules les {C.MAX_COLONNES} premières "
                       "sont choisies. Change la sélection pour en analyser d'autres.")
        if exclues:
            with st.expander(f"{len(exclues)} colonne(s) exclue(s) automatiquement", icon=":material/block:"):
                for colonne, raison in exclues.items():
                    st.markdown(f"- **{colonne}** : {raison}")
    with droite:
        options_cible = [AUCUNE] + gardees
        # Cible voulue par l'autopilote ou par le guide : la clé change, la liste repart sur cette valeur
        voulue = commun.valeur_imposee("correlations.cible") or st.session_state.get("corr_cible_demandee")
        cible = st.selectbox("Variable cible (facultatif)", options_cible, key=f"corr_cible_{voulue}",
                             index=options_cible.index(voulue) if voulue in options_cible else 0,
                             help="La colonne que tu cherches à expliquer : les autres sont classées selon la force "
                                  "de leur lien avec elle.")
        cible = None if cible == AUCUNE else cible
        commun.noter_widget("correlations.cible", cible)   # suivi des flèches du guide
        methode_voulue = st.session_state.get("corr_methode_demandee", "pearson")
        methode = st.segmented_control("Mesure entre deux nombres", list(C.METHODES), format_func=C.METHODES.get,
                                       default=methode_voulue, required=True, key=f"corr_methode_{methode_voulue}",
                                       help="Pearson : lien en ligne droite. Spearman : calculé sur les rangs, il capte "
                                            "aussi un lien qui monte toujours sans être droit (relation non linéaire).")
        masquer = st.toggle("Masquer le triangle du haut", key="corr_masquer",
                            help="La matrice est symétrique : la moitié du haut répète celle du bas.")

    try:
        resultat = analyse_en_cache(df, tuple(colonnes), cible, methode)
    except C.ErreurCorrelations as erreur:
        st.info(str(erreur), icon=":material/info:")
        return

    # --- 1. La matrice ---
    commun.plotly_chart(C.figure_matrice(resultat, masquer), width="stretch", config={"displaylogo": False},
                        key="corr_matrice")
    st.caption("Mesures utilisées : " + " ; ".join(f"**{t}** → {m}" for t, m in resultat["mesures_utilisees"].items())
               + ". Toutes sont ramenées entre 0 (aucun lien) et 1 (lien parfait). Chaque paire est calculée sur les "
                 "lignes où les deux cellules sont remplies (nombre de lignes au survol).")

    # --- 2. Le lien avec la cible ---
    if cible:
        st.subheader(f"Force du lien avec la cible « {cible} »")
        classement = C.lien_avec_cible(resultat)
        commun.plotly_chart(C.figure_cible(classement, cible), width="stretch", config={"displaylogo": False},
                            key="corr_cible_barres")
        st.caption("Couleurs : rose = fort (≥ 0,6), violet = moyen (≥ 0,3), bleu = faible (≥ 0,1), gris = très faible. "
                   "Pour deux nombres, le signe indique le sens : + (ils montent ensemble) ou − (l'un monte, l'autre baisse).")
        for ligne in classement.dropna(subset=["Force du lien"]).head(3).to_dict("records"):
            st.markdown(f"- {C.phrase_lien(ligne, cible)}")
        for fuite in C.fuites(resultat):
            force = f"{fuite['force']:.2f}".replace(".", ",")
            st.error(f"**Fuite de données probable** : « {fuite['colonne']} » a un lien de {force} avec « {cible} » "
                     "(plus de 0,95). Elle donne "
                     "probablement la réponse (par exemple, elle est calculée à partir de la cible, ou connue seulement "
                     "après coup) : ne l'utilise pas pour prédire.", icon=":material/warning:")
        variables = C.variables_pour_ml(resultat)
        if variables:
            st.button("Utiliser ces variables dans le Machine Learning", icon=":material/model_training:",
                      key="corr_vers_ml", on_click=utiliser_dans_ml, args=(cible, variables),
                      help="Ouvre la page Machine Learning avec cette cible et les variables qui ont au moins un "
                           "lien faible avec elle (sans les fuites) : " + ", ".join(variables) + ".")

    # --- 3. Le tableau téléchargeable ---
    tableau = C.tableau_paires(resultat)
    with st.expander("Tableau de toutes les paires", icon=":material/table:"):
        st.dataframe(tableau, hide_index=True, width="stretch")
    st.download_button("Télécharger les corrélations (CSV)", tableau.to_csv(index=False, sep=";", decimal=",")
                       .encode("utf-8-sig"), "correlations.csv", "text/csv", icon=":material/download:",
                       key="corr_csv")

    # --- 4. Les paires redondantes ---
    redondantes = C.paires_redondantes(resultat)
    if redondantes:
        st.warning("**Colonnes redondantes** : le modèle n'apprend rien de plus des deux. Garde-en une par paire.\n\n"
                   + "\n".join(f"- « {p['a']} » et « {p['b']} » : {p['mesure']} = " + f"{p['force']:.2f}".replace(".", ",")
                               for p in redondantes[:10]), icon=":material/content_copy:")

    # --- 5. L'encadré pédagogique ---
    with st.container(border=True):
        st.markdown("**:material/school: Corrélation n'est pas causalité.** Deux colonnes peuvent varier ensemble sans "
                    "que l'une cause l'autre. Exemple : les ventes de glaces et les coups de soleil montent ensemble… "
                    "parce que les deux dépendent du beau temps.\n\n"
                    "**Lire la force du lien** : vers 0,1 → lien faible ; vers 0,3 → lien moyen ; 0,6 et plus → lien "
                    "fort. Un lien faible ne veut pas dire « aucune influence » : Pearson ne voit que les liens en ligne "
                    "droite (essaie Spearman).")
