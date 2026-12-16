"""
Page « Données » : importer un fichier (ou un exemple), puis l'examiner.
"""

from pathlib import Path

import streamlit as st

from modules.chargement import EXTENSIONS_JSON, ErreurChargement, charger_fichier, lister_exemples, lister_feuilles
from modules.json_import import FORMES, LISTES, ErreurJSON, analyser, colonnes_avec_listes, niveaux_objets, vers_dataframe
from modules.types_colonnes import decrire_colonnes
from vues import commun


# Dossier contenant les datasets d'exemple (data/ à la racine du projet).
DOSSIER_EXEMPLES = Path(__file__).resolve().parent.parent / "data"


def tenter_chargement(nom_fichier: str, contenu: bytes, feuille: str | None = None,
                      options_json: dict | None = None) -> bool:
    """Charge le fichier et l'enregistre. Affiche une erreur claire si besoin."""
    try:
        df, infos = charger_fichier(nom_fichier, contenu, feuille, options_json)
    except ErreurChargement as erreur:
        st.error(str(erreur), icon=":material/error:")
        return False
    except Exception as erreur:  # cas imprévu : on reste lisible pour l'utilisateur
        st.error(f"Impossible de lire « {nom_fichier} ». Détail technique : {erreur}", icon=":material/error:")
        return False

    commun.enregistrer_donnees(df, nom_fichier, infos)
    st.toast(f"« {nom_fichier} » chargé avec succès", icon=":material/check_circle:")
    return True


def est_json(nom_fichier: str) -> bool:
    return Path(nom_fichier).suffix.lower() in EXTENSIONS_JSON


@st.cache_data(max_entries=2, show_spinner=False)
def structure_json(nom_fichier: str, contenu: bytes) -> dict:
    """Lecture du JSON mise en cache : on ne relit pas le fichier à chaque clic."""
    return analyser(contenu, nom_fichier)


def options_json(nom_fichier: str, contenu: bytes, prefixe: str) -> dict | None:
    """
    Aperçu de la STRUCTURE d'un JSON avant chargement, et choix de lecture :
    chemin des enregistrements, profondeur d'aplatissement, traitement des listes.
    Renvoie les options pour charger_fichier, ou None si le fichier est illisible.
    """
    try:
        structure = structure_json(nom_fichier, contenu)
    except ErreurJSON as erreur:
        st.error(str(erreur), icon=":material/error:")
        return None
    candidats = {c["chemin"]: c for c in structure["candidats"]}

    with st.container(border=True):
        st.markdown("#### :material/account_tree: Structure détectée")
        st.caption(f"{'JSON Lines (un objet par ligne)' if structure['jsonl'] else 'JSON'} · "
                   f"encodage : {structure['encodage']} · imbrication : {structure['profondeur']} niveau(x)")
        chemin = next(iter(candidats))   # le plus plausible
        if len(candidats) > 1:
            chemin = st.selectbox(
                "Où sont les enregistrements ?", list(candidats), key=f"{prefixe}_chemin",
                format_func=lambda c: f"{c or '(racine)'} : {candidats[c]['nb']} enregistrement(s)",
                help="Plusieurs tables possibles : la plus plausible est proposée en premier.")
        options = {"chemin": chemin}

        niveaux = niveaux_objets(structure["objet"], chemin)
        if niveaux > 0:
            options["profondeur"] = st.slider(
                "Profondeur d'aplatissement", 0, niveaux, niveaux, key=f"{prefixe}_profondeur",
                help="Chaque niveau d'objet imbriqué devient des colonnes « parent.enfant ». "
                     "0 = les objets restent entiers, écrits en texte dans la cellule.")
        avec_listes = colonnes_avec_listes(structure["objet"], chemin, options.get("profondeur"))
        if avec_listes:
            options["listes"] = st.segmented_control(
                f"Listes dans une cellule ({', '.join(avec_listes)})", list(LISTES), default="garder",
                format_func=LISTES.get, key=f"{prefixe}_listes", required=True)
            if options["listes"] == "deplier" and len(avec_listes) > 1:
                options["a_deplier"] = st.selectbox("Colonne à déplier", avec_listes, key=f"{prefixe}_deplier")

        try:
            apercu, messages = vers_dataframe(structure["objet"], chemin, options.get("profondeur"),
                                              options.get("listes", "garder"), options.get("a_deplier"))
        except ErreurJSON as erreur:
            st.error(str(erreur), icon=":material/error:")
            return None
        st.markdown(f"Chemin des enregistrements : `{chemin or '(racine)'}` · {FORMES[candidats[chemin]['forme']]}")
        c1, c2 = st.columns(2)
        c1.metric("Enregistrements", candidats[chemin]["nb"])
        c2.metric("Résultat", f"{apercu.shape[0]} × {apercu.shape[1]}", help="lignes × colonnes")
        aplaties = [c for c in apercu.columns if "." in str(c)]
        if aplaties:
            st.caption("Colonnes issues de l'aplatissement : " + ", ".join(f"`{c}`" for c in aplaties))
        for message in messages:
            st.caption(f":material/info: {message}")
        st.dataframe(apercu.head(5), width="stretch")
    return options


def section_import():
    """Onglet 1 : import d'un fichier depuis l'ordinateur."""
    fichier = st.file_uploader(
        "Glissez un fichier CSV, Excel ou JSON",
        type=["csv", "txt", "xlsx", "xls", "json", "jsonl"],
        help="Le séparateur (, ; tabulation |), l'encodage et la structure d'un JSON sont détectés automatiquement.",
    )
    if fichier is None:
        return

    contenu = fichier.getvalue()

    # JSON : on montre d'abord la structure détectée, le chargement se fait au clic
    if est_json(fichier.name):
        options = options_json(fichier.name, contenu, "import_json")
        if options is not None and st.button("Charger ce fichier", type="primary", key="import_json_charger"):
            st.session_state["dernier_import"] = (fichier.name, fichier.size, None)
            tenter_chargement(fichier.name, contenu, options_json=options)
        return

    # Classeur Excel avec plusieurs feuilles : on laisse choisir la feuille.
    feuille = None
    if fichier.name.lower().endswith(".xlsx"):
        try:
            feuilles = lister_feuilles(contenu)
        except ErreurChargement as erreur:
            st.error(str(erreur), icon=":material/error:")
            return
        if len(feuilles) > 1:
            feuille = st.selectbox("Feuille à charger", feuilles)

    # Streamlit ré-exécute la page à chaque clic : on ne recharge le fichier
    # que s'il est nouveau (sinon on écraserait un exemple chargé entre-temps).
    identifiant = (fichier.name, fichier.size, feuille)
    if st.session_state.get("dernier_import") != identifiant:
        st.session_state["dernier_import"] = identifiant
        tenter_chargement(fichier.name, contenu, feuille)


def section_exemples():
    """Onglet 2 : chargement d'un dataset d'exemple du dossier data/."""
    exemples = lister_exemples(DOSSIER_EXEMPLES)
    if not exemples:
        st.warning("Aucun fichier d'exemple trouvé dans le dossier data/.")
        return

    choix = st.selectbox("Dataset d'exemple", exemples, format_func=lambda chemin: chemin.name)
    commun.noter_widget("donnees.exemple", choix.name)  # suivi des flèches du guide
    options = None
    if est_json(choix.name):
        options = options_json(choix.name, choix.read_bytes(), "exemple_json")
        if options is None:
            return
    if st.button("Charger cet exemple", type="primary"):
        tenter_chargement(choix.name, choix.read_bytes(), options_json=options)


def section_apercu():
    """Résumé, aperçu et types des colonnes du dataset chargé."""
    df = commun.obtenir_donnees()
    infos = st.session_state[commun.CLE_INFOS_LECTURE]

    st.subheader(f":material/description: {st.session_state[commun.CLE_NOM_FICHIER]}")

    # Détails de lecture (encodage, séparateur ou feuille)
    if infos["format"] == "CSV":
        st.caption(f"Format CSV · encodage : {infos['encodage']} · séparateur : {infos['separateur']}")
    elif infos["format"].startswith("JSON"):
        st.caption(f"Format {infos['format']} · encodage : {infos['encodage']} · chemin : {infos['chemin']} · "
                   f"{infos['forme']} · {infos['nb_enregistrements']} enregistrement(s)")
        if infos["colonnes_aplaties"]:
            st.caption("Colonnes aplaties : " + ", ".join(infos["colonnes_aplaties"]))
    else:
        st.caption(f"Format Excel · feuille : {infos['feuille']}")

    for avertissement in infos.get("avertissements", []):
        st.warning(avertissement, icon=":material/warning:")

    # Indicateurs principaux
    colonne1, colonne2, colonne3 = st.columns(3)
    colonne1.metric("Lignes", f"{df.shape[0]:,}".replace(",", " "))
    colonne2.metric("Colonnes", df.shape[1])
    colonne3.metric("Cellules vides", int(df.isna().sum().sum()))

    # Aperçu des premières lignes
    st.markdown("#### Aperçu")
    nb_total = len(df)
    nb_lignes = nb_total
    # Un curseur a besoin d'au moins 2 valeurs possibles (sinon min = max).
    if nb_total > 1:
        nb_lignes = st.slider("Nombre de lignes affichées", 1, nb_total, min(10, nb_total))
    st.dataframe(df.head(nb_lignes), width="stretch")

    # Type détecté pour chaque colonne
    st.markdown("#### Types des colonnes")
    st.dataframe(decrire_colonnes(df), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Contenu de la page (exécuté à chaque ouverture de la page)
# ---------------------------------------------------------------------------

st.title("Données")
st.write("Importez votre fichier ou choisissez un exemple pour commencer.")

onglet_import, onglet_exemples = st.tabs(["Importer un fichier", "Utiliser un exemple"])
with onglet_import:
    section_import()
with onglet_exemples:
    section_exemples()

st.divider()
if commun.donnees_chargees():
    section_apercu()
else:
    st.info("Aucune donnée pour le moment.")
