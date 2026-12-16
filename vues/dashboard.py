"""
Page « Dashboard » : assembler les KPI et graphiques ajoutés depuis Visualisation,
les disposer, appliquer des filtres globaux, sauvegarder / recharger, exporter.
"""

from pathlib import Path

import streamlit as st

from modules.dashboard import (
    LARGEURS, ErreurDashboard, calculer_element, construire_sauvegarde, deplacer, elements_ordonnes,
    exporter_html, lire_sauvegarde, ranger_en_lignes, supprimer, verifier_compatibilite, vers_json,
)
from modules.export import vers_csv
from modules.filtres import appliquer_filtres
from modules.preparation import rejouer_tolerant
from vues import commun


# ---------------------------------------------------------------------------
# Actions sur les éléments (fonctions « callback »)
# Elles s'exécutent au clic, AVANT que la page soit redessinée :
# la nouvelle disposition est donc visible immédiatement.
# ---------------------------------------------------------------------------

def trouver_element(identifiant: str) -> dict:
    return next(e for e in commun.obtenir_dashboard()["elements"] if e["id"] == identifiant)


def changer_titre(identifiant: str):
    trouver_element(identifiant)["titre"] = st.session_state[f"titre_{identifiant}"]


def changer_largeur(identifiant: str):
    trouver_element(identifiant)["largeur"] = st.session_state[f"largeur_{identifiant}"]


def deplacer_element(identifiant: str, sens: int):
    dashboard = commun.obtenir_dashboard()
    dashboard["elements"] = deplacer(dashboard["elements"], identifiant, sens)


def supprimer_element(identifiant: str):
    dashboard = commun.obtenir_dashboard()
    dashboard["elements"] = supprimer(dashboard["elements"], identifiant)


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def barre_edition(element: dict):
    """Titre, largeur, monter / descendre, supprimer."""
    identifiant = element["id"]
    st.text_input("Titre", element["titre"], key=f"titre_{identifiant}",
                  on_change=changer_titre, args=(identifiant,))
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
    c1.selectbox("Largeur", list(LARGEURS), index=list(LARGEURS).index(element["largeur"]),
                 key=f"largeur_{identifiant}", on_change=changer_largeur, args=(identifiant,))
    c2.button("", icon=":material/arrow_upward:", key=f"monter_{identifiant}", help="Avant",
              on_click=deplacer_element, args=(identifiant, -1), width="stretch")
    c3.button("", icon=":material/arrow_downward:", key=f"descendre_{identifiant}", help="Après",
              on_click=deplacer_element, args=(identifiant, 1), width="stretch")
    c4.button("", icon=":material/delete:", key=f"supprimer_{identifiant}", help="Supprimer",
              on_click=supprimer_element, args=(identifiant,), width="stretch")


def afficher_element(element: dict, donnees, mode_edition: bool):
    """Une carte : KPI ou graphique, avec ses éventuels messages."""
    with st.container(border=True):
        if mode_edition:
            barre_edition(element)
        resultat = calculer_element(element, donnees)
        if element["genre"] == "kpi":
            kpi = resultat["kpi"]
            # Forme courte (ex. « 64,74 M ») pour tenir dans la carte ; valeur exacte au survol du « ? »
            st.metric(element["titre"], kpi["texte_court"],
                      help=f"Valeur exacte : {kpi['texte']}" if kpi["texte_court"] != kpi["texte"] else None)
        elif resultat["figure"] is not None:
            commun.plotly_chart(resultat["figure"], width="stretch", key=f"graphique_{element['id']}",
                            config={"displaylogo": False})
        else:
            st.markdown(f"**{element['titre']}**")
        for message in resultat["messages"]:
            st.caption(f":orange[:material/warning:] {message}")


def afficher_grille(elements: list[dict], donnees, mode_edition: bool):
    """Range les éléments en lignes de 12 douzièmes (voir ranger_en_lignes)."""
    for ligne in ranger_en_lignes(elements):
        largeurs = [LARGEURS[e["largeur"]] for e in ligne]
        reste = 12 - sum(largeurs)
        colonnes = st.columns(largeurs + ([reste] if reste else []))
        for colonne, element in zip(colonnes, ligne):
            with colonne:
                afficher_element(element, donnees, mode_edition)


# ---------------------------------------------------------------------------
# Sauvegarde et rechargement
# ---------------------------------------------------------------------------

def charger_configuration(contenu: bytes):
    """Applique une configuration sauvegardée aux données actuelles, sans planter."""
    try:
        sauvegarde = lire_sauvegarde(contenu)
    except ErreurDashboard as erreur:
        st.error(str(erreur), icon=":material/error:")
        return

    # La préparation enregistrée est rejouée sur les données ORIGINALES du fichier actuel.
    df, etapes, messages = rejouer_tolerant(commun.obtenir_originales(), sauvegarde["etapes_preparation"])
    commun.remplacer_preparation(df, etapes)
    messages += verifier_compatibilite(sauvegarde, df)
    commun.remplacer_dashboard({"elements": sauvegarde["elements"], "filtres": sauvegarde["filtres"],
                                "titre": sauvegarde["titre"]})

    resume = (f"Configuration chargée : {len(sauvegarde['elements'])} élément(s), "
              f"{len(etapes)}/{len(sauvegarde['etapes_preparation'])} étape(s) de préparation rejouée(s).")
    if sauvegarde["fichier_source"] != st.session_state[commun.CLE_NOM_FICHIER]:
        resume += f" Elle avait été créée sur « {sauvegarde['fichier_source']} »."
    st.session_state["message_dashboard"] = (resume, messages)
    st.rerun()


def section_sauvegarde(dashboard: dict, nom: str):
    with st.expander("Sauvegarder ou recharger la configuration", icon=":material/save:"):
        st.caption("Le fichier JSON contient les graphiques, les KPI, les filtres et les étapes de préparation. "
                   "Il peut être rechargé plus tard, y compris sur un autre fichier de données.")
        sauvegarde = construire_sauvegarde(dashboard, commun.obtenir_historique(),
                                           st.session_state[commun.CLE_NOM_FICHIER])
        st.download_button("Sauvegarder la configuration (.json)", vers_json(sauvegarde), f"{nom}_dashboard.json",
                           mime="application/json", on_click="ignore", icon=":material/download:")

        fichier = st.file_uploader("Recharger une configuration", type=["json"])
        # Comme pour l'import de données : on ne charge qu'une fois chaque nouveau fichier.
        if fichier is not None and st.session_state.get("derniere_configuration") != fichier.file_id:
            st.session_state["derniere_configuration"] = fichier.file_id
            charger_configuration(fichier.getvalue())


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Dashboard")
commun.exiger_donnees()
df = commun.obtenir_donnees()
dashboard = commun.obtenir_dashboard()
nom = Path(st.session_state[commun.CLE_NOM_FICHIER]).stem

# Compte rendu du dernier rechargement (enregistré juste avant st.rerun)
compte_rendu = st.session_state.pop("message_dashboard", None)
if compte_rendu:
    resume, messages = compte_rendu
    st.success(resume, icon=":material/check_circle:")
    if messages:
        st.warning("**Points d'attention :**\n\n" + "\n".join(f"- {m}" for m in messages), icon=":material/warning:")

section_sauvegarde(dashboard, nom)

if not dashboard["elements"]:
    st.info("Le dashboard est vide. Ajoutez des graphiques et des KPI depuis la page Visualisation, "
            "ou rechargez une configuration.", icon=":material/info:")
    st.page_link("vues/visualisation.py", label="Aller à Visualisation", icon=":material/bar_chart:")
    st.stop()

# Filtres globaux : appliqués à tous les éléments
nb_filtres = len(dashboard["filtres"])
with st.expander(f"Filtres globaux ({nb_filtres} actif(s))" if nb_filtres else "Filtres globaux",
                 icon=":material/filter_alt:"):
    dashboard["filtres"] = commun.formulaire_filtres(df, "dash", dashboard["filtres"])
    if st.button("Réinitialiser les filtres", icon=":material/filter_alt_off:", disabled=not dashboard["filtres"]):
        dashboard["filtres"] = []
        commun.effacer_cles(("dash_",))
        st.rerun()
donnees, messages = appliquer_filtres(df, dashboard["filtres"])
commun.signaler_filtres("Dashboard", dashboard["filtres"], len(donnees), len(df))
for message in messages:
    st.warning(message, icon=":material/warning:")
if donnees.empty:
    st.warning("Aucune ligne ne correspond aux filtres globaux : élargissez-les ou réinitialisez-les.",
               icon=":material/filter_alt_off:")

# Barre d'outils : titre, mode édition, exports
c1, c2, c3, c4 = st.columns([3, 2, 2, 2], vertical_alignment="bottom")
dashboard["titre"] = c1.text_input("Titre du dashboard", dashboard.get("titre") or f"Dashboard — {nom}")
mode_edition = c2.toggle("Modifier la disposition", help="Renommer, redimensionner, réordonner, supprimer")
c3.download_button("Exporter en HTML", lambda: exporter_html(dashboard, df, dashboard["titre"]), f"{nom}_dashboard.html",
                   mime="text/html", on_click="ignore", icon=":material/html:", width="stretch",
                   help="Page autonome et interactive, qui s'ouvre dans un navigateur sans Python ni Internet.")
c4.download_button("Données filtrées (CSV)", lambda: vers_csv(donnees), f"{nom}_filtre.csv",
                   mime="text/csv", on_click="ignore", icon=":material/download:", width="stretch")
st.caption(f":material/filter_alt: {len(donnees):,} ligne(s) sur {len(df):,}".replace(",", " "))

# Grille : KPI en haut, graphiques en dessous
kpis, graphiques = elements_ordonnes(dashboard)
afficher_grille(kpis, donnees, mode_edition)
afficher_grille(graphiques, donnees, mode_edition)
