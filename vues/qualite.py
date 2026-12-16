"""
Page « Qualité » : diagnostic des données, en lecture seule.
On analyse les données de travail (donc après les éventuelles étapes de préparation).
"""

import streamlit as st

from modules.graphiques import graphique_manquants
from modules.qualite import calculer_score, detecter_problemes, format_nombre, resumer_colonnes, statistiques_numeriques
from vues import commun


# Icône et couleur affichées selon la gravité d'un problème.
ICONES_GRAVITE = {"Élevée": ":red[:material/error:]",
                  "Moyenne": ":orange[:material/warning:]",
                  "Faible": ":blue[:material/info:]"}


def pourcentage(valeur: float) -> str:
    """12.345 -> "12,3 %" (format français)."""
    return f"{format_nombre(round(valeur, 1))} %"


def section_score(score: dict):
    """Score global + les 3 notes qui le composent + la formule expliquée."""
    colonne_score, colonne_details = st.columns([1, 3])
    colonne_score.metric("Score de qualité", f"{score['score']} / 100")
    c1, c2, c3 = colonne_details.columns(3)
    c1.metric("Complétude", pourcentage(score["completude"]), help="% de cellules remplies")
    c2.metric("Unicité", pourcentage(score["unicite"]), help="% de lignes qui ne sont pas des doublons")
    c3.metric("Cohérence", pourcentage(score["coherence"]), help="% de colonnes sans anomalie de contenu")

    with st.expander("Comment le score est-il calculé ?", icon=":material/calculate:"):
        st.markdown(f"""
Le score est la **moyenne de trois notes sur 100** :

| Note | Calcul | Vos données |
|---|---|---|
| **Complétude** | cellules remplies ÷ cellules totales | {score['nb_cellules'] - score['nb_vides']} ÷ {score['nb_cellules']} = **{score['completude']:.1f}** |
| **Unicité** | lignes uniques ÷ lignes totales | {score['nb_lignes'] - score['nb_doublons']} ÷ {score['nb_lignes']} = **{score['unicite']:.1f}** |
| **Cohérence** | colonnes sans anomalie ÷ colonnes totales | {score['nb_colonnes'] - score['nb_colonnes_anomalie']} ÷ {score['nb_colonnes']} = **{score['coherence']:.1f}** |

**Score** = ({score['completude']:.1f} + {score['unicite']:.1f} + {score['coherence']:.1f}) ÷ 3 = **{score['score']}**

*Anomalie de contenu* : valeurs aberrantes, textes incohérents, colonne vide ou constante,
nombres ou dates écrits en texte. Les valeurs manquantes et les doublons ne comptent pas ici :
ils ont déjà leur propre note.
""")


def section_indicateurs(df, score: dict, problemes: list[dict]):
    """Trois indicateurs clés."""
    colonnes_a_probleme = {p["colonne"] for p in problemes if p["colonne"] is not None}
    c1, c2, c3 = st.columns(3)
    # Le « delta » sert ici de sous-titre : sans flèche et en gris (ce n'est pas une évolution).
    pct_vides = 100 * score["nb_vides"] / max(score["nb_cellules"], 1)
    pct_doublons = 100 * score["nb_doublons"] / max(score["nb_lignes"], 1)
    c1.metric("Valeurs manquantes", score["nb_vides"], f"{pourcentage(pct_vides)} des cellules",
              delta_color="off", delta_arrow="off")
    c2.metric("Lignes en double", score["nb_doublons"], f"{pourcentage(pct_doublons)} des lignes",
              delta_color="off", delta_arrow="off")
    c3.metric("Colonnes à problème", f"{len(colonnes_a_probleme)} / {df.shape[1]}")


def section_problemes(problemes: list[dict]):
    """Chaque problème : explication simple + action recommandée."""
    st.subheader("Problèmes détectés")
    if not problemes:
        st.success("Aucun problème détecté : vos données sont prêtes pour l'analyse.",
                   icon=":material/check_circle:")
        return

    st.caption(f"{len(problemes)} problème(s), du plus grave au moins grave.")
    for probleme in problemes:
        cible = f"« {probleme['colonne']} »" if probleme["colonne"] is not None else "Tout le dataset"
        with st.container(border=True):
            st.markdown(f"{ICONES_GRAVITE[probleme['gravite']]} **{probleme['type']}** — {cible} "
                        f"· gravité {probleme['gravite'].lower()}")
            st.write(probleme["explication"])
            st.markdown(f":material/lightbulb: **Action recommandée :** {probleme['action']}")


def section_manquants(df):
    """Graphique Plotly des valeurs manquantes."""
    st.subheader("Valeurs manquantes par colonne")
    figure = graphique_manquants(df)
    if figure is None:
        st.success("Aucune valeur manquante.", icon=":material/check_circle:")
    else:
        commun.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def section_colonnes(df):
    """Tableaux de description des colonnes."""
    st.subheader("Détail par colonne")
    st.dataframe(
        resumer_colonnes(df),
        width="stretch",
        hide_index=True,
        column_config={
            "% manquants": st.column_config.ProgressColumn(
                "% manquants", min_value=0, max_value=100, format="%.1f %%"),
        },
    )

    statistiques = statistiques_numeriques(df)
    if not statistiques.empty:
        st.markdown("##### Statistiques des colonnes numériques")
        st.dataframe(statistiques, width="stretch", hide_index=True,
                     column_config={nom: st.column_config.NumberColumn(format="%.2f")
                                    for nom in statistiques.columns if nom != "Colonne"})


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Qualité")
commun.exiger_donnees()

df = commun.obtenir_donnees()
problemes = detecter_problemes(df)
score = calculer_score(df, problemes)

nb_etapes = len(commun.obtenir_historique())
if nb_etapes:
    st.caption(f"Analyse des données après {nb_etapes} étape(s) de préparation.")

section_score(score)
section_indicateurs(df, score, problemes)
st.divider()
section_problemes(problemes)
st.divider()
section_manquants(df)
section_colonnes(df)
