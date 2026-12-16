"""
Page « Comparateur » : deux datasets (ou deux versions du même) côte à côte.

A est la référence, B celui qu'on compare à A. Chacun peut venir des données de l'application
(préparées ou originales), d'un fichier envoyé ou d'un exemple : le dataset actif n'est jamais remplacé.
Tous les calculs sont dans modules/comparaison.py.
"""

from pathlib import Path

import streamlit as st

from modules.chargement import ErreurChargement, charger_fichier, lister_exemples
from modules.comparaison import comparer, nb, signe
from modules.graphiques import graphique_avant_apres
from vues import commun

DOSSIER_EXEMPLES = Path(__file__).resolve().parent.parent / "data"
SOURCES = {"preparees": "Données préparées", "originales": "Données originales",
           "fichier": "Un fichier", "exemple": "Un exemple"}
MAX_BARRES = 15
SANS_MENU = {"displayModeBar": False}


@st.cache_data(show_spinner="Lecture du fichier…")
def lire(nom: str, contenu: bytes):
    return charger_fichier(nom, contenu)[0]


@st.cache_data(show_spinner="Comparaison en cours…")
def comparer_en_cache(a, b):
    return comparer(a, b)


def choisir_dataset(cote: str, defaut: str):
    """Source du dataset A ou B. Renvoie (données ou None, nom court)."""
    st.markdown(f"##### Fichier {cote}")
    options = [s for s in SOURCES if commun.donnees_chargees() or s in ("fichier", "exemple")]
    source = st.segmented_control("Source", options, default=defaut if defaut in options else "exemple",
                                  format_func=SOURCES.get, required=True, key=f"comp_source_{cote}")
    nom_actif = st.session_state.get(commun.CLE_NOM_FICHIER) or "données"
    df, nom = None, ""
    if source == "preparees":
        df, nom = commun.obtenir_donnees(), f"{nom_actif} (préparé)"
    elif source == "originales":
        df, nom = commun.obtenir_originales(), f"{nom_actif} (original)"
    elif source == "fichier":
        fichier = st.file_uploader("Fichier CSV, Excel ou JSON", type=["csv", "txt", "xlsx", "xls", "json", "jsonl"], key=f"comp_fichier_{cote}")
        if fichier is not None:
            try:
                df, nom = lire(fichier.name, fichier.getvalue()), fichier.name
            except ErreurChargement as erreur:
                st.error(str(erreur), icon=":material/error:")
    else:
        exemples = lister_exemples(DOSSIER_EXEMPLES)
        if exemples:
            chemin = st.selectbox("Exemple", exemples, format_func=lambda c: c.name, key=f"comp_exemple_{cote}",
                                  index=min(1 if cote == "B" else 0, len(exemples) - 1))
            df, nom = lire(chemin.name, chemin.read_bytes()), chemin.name
    if df is not None:
        st.caption(f"{len(df)} lignes · {df.shape[1]} colonnes")
    return df, nom


def section_indicateurs(a, b, resultat):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes (B)", len(b), f"{signe(len(b) - len(a), 0)} par rapport à A", delta_color="off")
    c2.metric("Colonnes (B)", b.shape[1], f"{signe(b.shape[1] - a.shape[1], 0)} par rapport à A", delta_color="off")
    m = resultat["manquants"]
    c3.metric("Cellules vides (B)", m["total_b"], f"{signe(m['total_b'] - m['total_a'], 0)} par rapport à A",
              delta_color="off")
    c4.metric("Colonnes communes", len(resultat["colonnes"]["communes"]), f"sur {a.shape[1]} dans A",
              delta_color="off", delta_arrow="off")


def phrases(liste):
    for phrase in liste:
        st.markdown(f"- {phrase}")


def onglet_structure(resultat):
    phrases(resultat["structure"]["phrases"])
    st.dataframe(resultat["structure"]["tableau"], hide_index=True, width="stretch",
                 alt="Liste des colonnes de A et de B, avec leur statut et leur type")


def onglet_lignes(resultat, nom_a, nom_b):
    lignes = resultat["lignes"]
    phrases(lignes["phrases"])
    commun.plotly_chart(graphique_avant_apres(["Lignes", "Lignes en double"], [lignes["a"], lignes["doublons_a"]],
                                          [lignes["b"], lignes["doublons_b"]], nom_a, nom_b, "Nombre de lignes"),
                    config=SANS_MENU, alt=lignes["phrases"][0])
    if lignes["identiques"]:
        n = lignes["identiques"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Lignes de B retrouvées dans A", n["retrouvees"])
        c2.metric("Nouvelles ou modifiées (B)", n["nouvelles"])
        c3.metric("Disparues (lignes de A)", n["disparues"])
        st.caption("Comparaison sur les colonnes communes dont le type n'a pas changé : "
                   + ", ".join(f"« {c} »" for c in n["colonnes"]) + ".")


def onglet_manquants(resultat, nom_a, nom_b):
    m = resultat["manquants"]
    phrases(m["phrases"])
    tableau = m["tableau"]
    visibles = tableau[(tableau["% A"] > 0) | (tableau["% B"] > 0)]
    visibles = visibles.reindex(visibles["Écart (points)"].abs().sort_values(ascending=False).index).head(MAX_BARRES)
    if visibles.empty:
        st.success("Aucune cellule vide dans les colonnes communes, ni dans A ni dans B.", icon=":material/check_circle:")
        return
    commun.plotly_chart(graphique_avant_apres(visibles["Colonne"].tolist(), visibles["% A"].tolist(), visibles["% B"].tolist(),
                                          nom_a, nom_b, "Cellules vides (%)"),
                    config=SANS_MENU, alt=m["phrases"][-1])
    st.dataframe(tableau, hide_index=True, width="stretch", alt="Cellules vides par colonne commune, dans A et dans B",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["% A", "% B", "Écart (points)"]})


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Comparateur")
st.caption("Compare deux fichiers, ou deux versions du même (par exemple avant et après la préparation). "
           "A est la référence, B est comparé à A. Le dataset actif de l'application n'est pas modifié.")

gauche, droite = st.columns(2, gap="large")
with gauche:
    a, nom_a = choisir_dataset("A", "originales")
with droite:
    b, nom_b = choisir_dataset("B", "preparees")

if a is None or b is None:
    st.info("Choisis les deux fichiers à comparer.", icon=":material/info:")
    st.stop()

resultat = comparer_en_cache(a, b)
nom_a, nom_b = f"A : {nom_a}", f"B : {nom_b}"

with st.container(border=True):
    st.subheader("En bref")
    phrases(resultat["en_bref"])
section_indicateurs(a, b, resultat)

onglets = st.tabs([":material/view_column: Colonnes", ":material/table_rows: Lignes",
                   ":material/grid_off: Valeurs manquantes"], key="comp_onglets")
with onglets[0]:
    onglet_structure(resultat)
with onglets[1]:
    onglet_lignes(resultat, nom_a, nom_b)
with onglets[2]:
    onglet_manquants(resultat, nom_a, nom_b)
