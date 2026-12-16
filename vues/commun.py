"""
Éléments partagés par toutes les pages :
- le style visuel (effet néon rose),
- la mémoire de l'application (st.session_state),
- l'historique de préparation (ajouter, annuler, réinitialiser),
- le dashboard en cours de construction,
- le formulaire de filtres (utilisé par Visualisation et Dashboard),
- le journal d'événements lu par le guide (chaque action importante y est notée),
- le message « Bientôt disponible ».
"""

import re

import pandas as pd
import streamlit as st

from modules.dashboard import dashboard_vide
from modules.filtres import MAX_VALEURS_FILTRE, type_filtre, valeurs_possibles
from modules.guide import evenements
from modules.guide.plan import PAGES as PAGES_GUIDE
from modules.ml import reglages_complets
from modules.preparation import appliquer_etape, decrire_etape_sure, rejouer
from modules.theme import FOND, FOND_SECONDAIRE, ROSE_NEON, en_clair, figure_claire


# Noms des « cases mémoire » utilisées dans st.session_state.
CLE_DONNEES = "donnees"                  # le DataFrame de travail (après préparation)
CLE_DONNEES_ORIGINALES = "donnees_originales"  # copie intacte, jamais modifiée
CLE_NOM_FICHIER = "nom_fichier"
CLE_INFOS_LECTURE = "infos_lecture"      # encodage, séparateur, avertissements...
CLE_HISTORIQUE = "historique"            # liste des étapes de préparation (dictionnaires)
CLE_DASHBOARD = "dashboard"              # {"elements": [...], "filtres": [...]}
CLE_VERSION = "version_donnees"          # augmente à chaque modification des données
CLE_JOURNAL = "journal"                  # journal d'événements (lu par le guide)
CLE_ACTION_GUIDE = "action_du_guide"     # vrai pendant que le guide exécute une action
CLE_WIDGETS = "widgets_guide"            # valeurs des widgets déclarées par la page (suivi de « Montre-moi »)
CLE_IMPOSES = "valeurs_autopilote"       # valeurs choisies par l'autopilote, affichées par les widgets


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def mode_clair() -> bool:
    """Vrai si l'utilisateur a choisi le thème clair (menu ⋮ → Settings). Inconnu au tout premier affichage : sombre."""
    return getattr(st.context.theme, "type", None) == "light"


def adapter_css(css: str, extra: dict | None = None) -> str:
    """Thème clair : couleurs normales à la place du néon (+ remplacements extra), et plus aucune lueur."""
    if not mode_clair():
        return css
    css = en_clair(css, extra)
    return re.sub(r"(text-shadow|box-shadow):[^;]*;", r"\1: none;", css)


def plotly_chart(figure, **options):
    """st.plotly_chart, avec les couleurs du thème clair si besoin (les graphiques sont dessinés en sombre)."""
    return st.plotly_chart(figure_claire(figure) if mode_clair() and figure is not None else figure, **options)


def appliquer_style():
    """Ajoute un peu de CSS pour l'effet néon (titres, boutons, indicateurs). En thème clair : sans néon."""
    # Thème clair : au survol, le texte des boutons garde la couleur choisie par Streamlit (pas de blanc forcé)
    st.markdown(adapter_css(
        f"""
        <style>
        /* Titres principaux avec une légère lueur rose */
        h1 {{
            color: {ROSE_NEON} !important;
            text-shadow: 0 0 12px rgba(255, 45, 149, 0.55);
        }}
        /* Boutons : bordure rose et lueur au survol */
        .stButton > button, .stDownloadButton > button {{
            border: 1px solid {ROSE_NEON};
            border-radius: 8px;
            transition: box-shadow 0.2s;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            box-shadow: 0 0 14px {ROSE_NEON};
            color: #FFFFFF;
        }}
        /* Cartes des indicateurs (st.metric) */
        [data-testid="stMetric"] {{
            background-color: {FOND_SECONDAIRE};
            border-left: 4px solid {ROSE_NEON};
            border-radius: 8px;
            padding: 12px 16px;
        }}
        [data-testid="stMetricValue"] {{
            color: {ROSE_NEON};
        }}

        /* ---------- Barre latérale ---------- */
        /* Fine séparation rose entre la barre latérale et la page */
        [data-testid="stSidebar"] {{
            border-right: 1px solid rgba(255, 45, 149, 0.15);
        }}
        /* Titres de sections du menu (DONNÉES, ANALYSE...) */
        [data-testid="stNavSectionHeader"] {{
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            opacity: 0.6;
        }}
        /* Liens du menu : pleine largeur, coins arrondis */
        [data-testid="stSidebarNavLink"] {{
            border-radius: 10px;
            margin: 2px 0;
            transition: background-color 0.15s, box-shadow 0.15s;
        }}
        /* Survol */
        [data-testid="stSidebarNavLink"]:hover {{
            background-color: rgba(255, 45, 149, 0.08);
        }}
        /* Page active : fond rose translucide + légère lueur */
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
            background-color: rgba(255, 45, 149, 0.15);
            box-shadow: inset 0 0 0 1px rgba(255, 45, 149, 0.5), 0 0 12px rgba(255, 45, 149, 0.3);
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] span {{
            color: {ROSE_NEON} !important;
        }}
        /* Carte du dataset actif */
        .st-key-carte_dataset {{
            background-color: {FOND};
            border-color: rgba(255, 45, 149, 0.35) !important;
        }}

        /* ---------- Panneau du guide ---------- */
        /* La colonne du guide « colle » en haut de l'écran : elle reste visible
           pendant que l'on fait défiler la page, sans la recouvrir. */
        div[data-testid="stColumn"]:has(.st-key-panneau_guide) {{
            position: sticky;
            top: 3.75rem;
            align-self: flex-start;
            max-height: calc(100vh - 4.5rem);
            overflow-y: auto;
        }}
        .st-key-panneau_guide {{
            border-left: 1px solid rgba(255, 45, 149, 0.3);
            padding-left: 14px;
        }}
        /* Messages du guide : texte un peu plus petit, avatars plus discrets (la colonne est étroite) */
        .st-key-guide_messages p, .st-key-guide_messages li {{
            font-size: 0.9rem;
        }}
        .st-key-guide_messages [data-testid="stChatMessage"] {{
            padding: 0.4rem 0.2rem;
            gap: 0.5rem;
        }}
        </style>
        """, {"color: #FFFFFF;": ""}),
        unsafe_allow_html=True,
    )


def bientot_disponible(titre: str, description: str):
    """Affiche une page « en construction »."""
    st.title(titre)
    st.info(f"**Bientôt disponible.** {description}", icon=":material/construction:")


# ---------------------------------------------------------------------------
# Mémoire de l'application (données conservées entre les pages)
# ---------------------------------------------------------------------------

def enregistrer_donnees(df: pd.DataFrame, nom_fichier: str, infos: dict):
    """Garde le dataset en mémoire pour que toutes les pages y aient accès."""
    st.session_state[CLE_DONNEES] = df
    st.session_state[CLE_DONNEES_ORIGINALES] = df.copy()
    st.session_state[CLE_NOM_FICHIER] = nom_fichier
    st.session_state[CLE_INFOS_LECTURE] = infos
    st.session_state[CLE_HISTORIQUE] = []  # nouveau fichier : nouvelle préparation
    donnees_modifiees()
    # Le dashboard est conservé : il peut être réutilisé sur un autre fichier.
    journaliser("donnees_chargees", evenements.details_chargement(df, nom_fichier))


def donnees_modifiees():
    """
    À appeler après chaque modification des données. Le numéro de version fait
    partie des clés des filtres : ils sont redessinés à partir des données à jour
    (sinon un filtre pourrait garder une valeur ou une colonne qui n'existe plus).
    """
    st.session_state[CLE_VERSION] = st.session_state.get(CLE_VERSION, 0) + 1


def donnees_chargees() -> bool:
    """Vrai si un dataset a déjà été chargé."""
    return st.session_state.get(CLE_DONNEES) is not None


def obtenir_donnees() -> pd.DataFrame | None:
    """Renvoie le dataset en mémoire (ou None s'il n'y en a pas)."""
    return st.session_state.get(CLE_DONNEES)


def obtenir_originales() -> pd.DataFrame | None:
    """Renvoie les données telles qu'elles ont été importées."""
    return st.session_state.get(CLE_DONNEES_ORIGINALES)


def obtenir_historique() -> list[dict]:
    """Renvoie la liste des étapes de préparation appliquées."""
    return st.session_state.get(CLE_HISTORIQUE, [])


def exiger_donnees():
    """À appeler en haut d'une page : si aucun dataset n'est chargé, on arrête la page."""
    if not donnees_chargees():
        st.info("Aucun dataset chargé pour le moment.", icon=":material/info:")
        st.page_link("vues/donnees.py", label="Importer des données", icon=":material/database:")
        st.stop()


# ---------------------------------------------------------------------------
# Historique de préparation
# ---------------------------------------------------------------------------

def ajouter_etape(etape: dict):
    """Applique une étape aux données de travail et l'ajoute à l'historique."""
    avant = obtenir_donnees()
    st.session_state[CLE_DONNEES] = appliquer_etape(avant, etape)
    st.session_state[CLE_HISTORIQUE] = obtenir_historique() + [etape]
    donnees_modifiees()
    journaliser("etape_preparation", evenements.details_etape(avant, obtenir_donnees(), etape))


def annuler_derniere_etape():
    """Retire la dernière étape, puis rejoue les autres depuis les données originales."""
    retiree = obtenir_historique()[-1]
    historique = obtenir_historique()[:-1]
    st.session_state[CLE_HISTORIQUE] = historique
    st.session_state[CLE_DONNEES] = rejouer(obtenir_originales(), historique)
    donnees_modifiees()
    journaliser("etape_annulee", {"description": decrire_etape_sure(retiree)})


def revenir_aux_originales():
    """Efface toute la préparation."""
    st.session_state[CLE_HISTORIQUE] = []
    st.session_state[CLE_DONNEES] = obtenir_originales().copy()
    donnees_modifiees()
    journaliser("preparation_effacee", {})


def remplacer_preparation(df: pd.DataFrame, etapes: list[dict]):
    """Remplace données de travail et historique (rechargement d'une configuration)."""
    st.session_state[CLE_DONNEES] = df
    st.session_state[CLE_HISTORIQUE] = etapes
    donnees_modifiees()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def obtenir_dashboard() -> dict:
    """Renvoie le dashboard en cours (le crée vide la première fois)."""
    if CLE_DASHBOARD not in st.session_state:
        st.session_state[CLE_DASHBOARD] = dashboard_vide()
    return st.session_state[CLE_DASHBOARD]


def ajouter_au_dashboard(element: dict, noter: bool = True):
    """Ajoute un KPI ou un graphique. noter=False : pas d'événement (construction groupée par le guide)."""
    obtenir_dashboard()["elements"].append(element)
    if noter:
        type_evenement = "kpi_ajoute" if element["genre"] == "kpi" else "graphique_ajoute"
        journaliser(type_evenement, evenements.details_element(element, obtenir_donnees()))


def remplacer_dashboard(dashboard: dict):
    """Remplace tout le dashboard et oublie l'état des anciens widgets."""
    st.session_state[CLE_DASHBOARD] = dashboard
    effacer_cles(("dash_", "titre_", "largeur_"))


# ---------------------------------------------------------------------------
# Journal d'événements (lu par le guide)
# ---------------------------------------------------------------------------

def obtenir_journal() -> list[dict]:
    return st.session_state.get(CLE_JOURNAL, [])


def journaliser(type_evenement: str, details: dict):
    """
    Note une action dans le journal. Appelée par les fonctions ci-dessus : une action faite
    à la main ou par le guide passe par le même chemin, donc elle est notée de la même façon.
    """
    source = "guide" if st.session_state.get(CLE_ACTION_GUIDE) else "utilisateur"
    st.session_state[CLE_JOURNAL] = evenements.ajouter(obtenir_journal(), type_evenement, details, source)


def signaler_page(titre: str):
    """Note l'ouverture d'une page (seulement quand on change de page). La clé est retrouvée par le titre."""
    cle = next((c for c, page in PAGES_GUIDE.items() if page["titre"] == titre), titre)
    if st.session_state.get("page_ouverte") != cle:
        st.session_state["page_ouverte"] = cle
        journaliser("page_visitee", {"page_cle": cle, "titre": titre})


def index_impose(nom: str, options, defaut: int = 0) -> int:
    """
    Position de départ d'une liste (selectbox, radio). Pendant l'autopilote, c'est celle de la valeur choisie
    par l'autopilote (ex. « preparation.colonne ») : la liste l'affiche, comme si quelqu'un l'avait choisie.
    Hors autopilote, « defaut » ne change pas : le widget se comporte exactement comme avant.
    (Un widget sans clé dont l'index change devient un nouveau widget : il repart de cet index.)
    """
    imposes = st.session_state.get(CLE_IMPOSES) or {}
    options = list(options)
    if nom in imposes and imposes[nom] in options:
        return options.index(imposes[nom])
    return defaut


def valeur_imposee(nom: str, defaut=None):
    """Valeur d'un champ texte ou d'un onglet choisie par l'autopilote (ou « defaut »)."""
    return (st.session_state.get(CLE_IMPOSES) or {}).get(nom, defaut)


def onglet_impose(nom: str, libelles: list[str]) -> str | None:
    """L'onglet à ouvrir choisi par l'autopilote (libellé complet, avec son icône), ou None."""
    voulu = valeur_imposee(nom)
    return next((l for l in libelles if voulu and l.endswith(voulu)), None)


def oublier_widgets():
    """Appelée par app.py au début de chaque exécution : chaque page redéclare ses widgets."""
    st.session_state[CLE_WIDGETS] = {}


def noter_widget(nom: str, valeur):
    """
    La page déclare la valeur d'un widget utile au guide (ex. « preparation.etape »).
    Le guide vérifie ainsi côté Python qu'une flèche a été suivie (voir modules/guide/guidage.py).
    """
    st.session_state.setdefault(CLE_WIDGETS, {})[nom] = valeur


def widgets_declares() -> dict:
    return st.session_state.get(CLE_WIDGETS, {})


def signaler_filtres(page: str, filtres: list[dict], nb_lignes: int, nb_total: int):
    """Note un changement de filtres, seulement s'il change vraiment les lignes gardées."""
    derniers = st.session_state.setdefault("derniers_filtres", {})
    precedent = derniers.get(page, {"filtres": [], "lignes": nb_total, "total": nb_total})
    if filtres != precedent["filtres"]:
        derniers[page] = {"filtres": filtres, "lignes": nb_lignes, "total": nb_total}
        if nb_lignes < nb_total or precedent["lignes"] < precedent["total"]:
            journaliser("filtre_modifie", evenements.details_filtres(page, filtres, nb_lignes, nb_total))


def configuration_modele(cible: str, colonnes: list[str], tache: str, choix: list[str], reglages: dict | None) -> tuple:
    """
    Résumé des choix d'un entraînement. S'il diffère des choix affichés sur la page,
    on prévient que les résultats ne sont plus à jour.
    """
    return (cible, tuple(colonnes), tache, st.session_state.get(CLE_VERSION, 0), tuple(choix),
            str(reglages_complets(reglages)))


def enregistrer_modele(resultats: dict, configuration: tuple):
    """Garde le dernier modèle entraîné (page Machine Learning) et le note dans le journal."""
    st.session_state["ml_resultats"] = resultats
    st.session_state["ml_configuration"] = configuration
    effacer_cles(("sim_",))  # nouveau modèle : la simulation « Et si ? » repart du cas de départ
    journaliser("modele_entraine", evenements.details_modele(resultats))


def effacer_cles(prefixes: tuple[str, ...]):
    """Supprime de la mémoire les widgets dont la clé commence par un de ces préfixes."""
    for cle in [c for c in st.session_state if str(c).startswith(prefixes)]:
        del st.session_state[cle]


# ---------------------------------------------------------------------------
# Formulaire de filtres (Visualisation et Dashboard)
# ---------------------------------------------------------------------------

def formulaire_filtres(df: pd.DataFrame, prefixe: str, filtres_actuels: list[dict]) -> list[dict]:
    """
    Affiche les filtres et renvoie la liste des filtres choisis (dictionnaires).
    filtres_actuels sert de valeur de départ (filtres déjà choisis ou rechargés).
    """
    version = st.session_state.get(CLE_VERSION, 0)
    actuels = {f["colonne"]: f for f in filtres_actuels if f["colonne"] in df.columns}

    colonnes = st.multiselect("Filtrer sur les colonnes", list(df.columns), default=list(actuels),
                              key=f"{prefixe}_{version}_colonnes", placeholder="Choisissez une ou plusieurs colonnes")
    filtres = []
    for colonne in colonnes:
        filtre = widget_filtre(df[colonne], colonne, f"{prefixe}_{version}_{colonne}", actuels.get(colonne))
        if filtre is not None:
            filtres.append(filtre)
    return filtres


def widget_filtre(serie: pd.Series, colonne: str, cle: str, actuel: dict | None) -> dict | None:
    """Un widget adapté au type de la colonne. Les valeurs de départ sont ramenées dans les limites des données."""
    genre = type_filtre(serie)
    if actuel is not None and actuel["type"] != genre:
        actuel = None  # le type de la colonne a changé : on repart de zéro

    if genre == "categories":
        valeurs = valeurs_possibles(serie)
        if len(valeurs) > MAX_VALEURS_FILTRE:
            st.caption(f":material/warning: « {colonne} » a trop de valeurs différentes ({len(valeurs)}) "
                       "pour un filtre par liste.")
            return None
        depart = [v for v in actuel["valeurs"] if v in valeurs] if actuel else valeurs
        choix = st.multiselect(colonne, valeurs, default=depart, key=cle)
        return {"colonne": colonne, "type": "categories", "valeurs": choix}

    if genre == "plage":
        mini, maxi = serie.min(), serie.max()
        if pd.isna(mini) or mini == maxi:
            st.caption(f"« {colonne} » n'a qu'une seule valeur : pas de filtre possible.")
            return None
        # Curseur d'entiers pour une colonne d'entiers, de décimaux sinon
        convertir = int if pd.api.types.is_integer_dtype(serie) else float
        mini, maxi = convertir(mini), convertir(maxi)
        depart = (mini, maxi)
        if actuel:  # ancienne plage, ramenée entre mini et maxi
            bas = min(max(convertir(actuel["min"]), mini), maxi)
            haut = max(min(convertir(actuel["max"]), maxi), bas)
            depart = (bas, haut)
        bas, haut = st.slider(colonne, mini, maxi, depart, key=cle)
        return {"colonne": colonne, "type": "plage", "min": bas, "max": haut}

    # Période
    debut, fin = serie.min(), serie.max()
    if pd.isna(debut):
        st.caption(f"« {colonne} » ne contient aucune date.")
        return None
    debut, fin = debut.date(), fin.date()
    depart = (debut, fin)
    if actuel:
        depart = (min(max(pd.Timestamp(actuel["debut"]).date(), debut), fin),
                  max(min(pd.Timestamp(actuel["fin"]).date(), fin), debut))
    choix = st.date_input(colonne, value=depart, min_value=debut, max_value=fin, key=cle, format="DD/MM/YYYY")
    if len(choix) != 2:
        st.caption("Choisissez aussi la date de fin.")
        return None
    return {"colonne": colonne, "type": "periode", "debut": choix[0].isoformat(), "fin": choix[1].isoformat()}


def afficher_carte_dataset():
    """Carte compacte (barre latérale) indiquant le dataset actif."""
    # key="carte_dataset" donne la classe CSS .st-key-carte_dataset (voir appliquer_style).
    with st.container(border=True, key="carte_dataset"):
        if donnees_chargees():
            df = obtenir_donnees()
            st.caption("DATASET ACTIF")
            st.markdown(f":material/table_chart: **{st.session_state[CLE_NOM_FICHIER]}**")
            st.caption(f"{df.shape[0]:,} lignes · {df.shape[1]} colonnes".replace(",", " "))
            nb_etapes = len(obtenir_historique())
            if nb_etapes:
                st.caption(f":material/tune: {nb_etapes} étape(s) de préparation")
        else:
            st.caption(":material/upload_file: Aucun dataset chargé")
