"""
Page « Préparation » : nettoyer les données, étape par étape.

Fonctionnement :
1. l'utilisateur choisit une opération et ses options -> on construit une « étape » (dictionnaire),
2. on affiche l'aperçu de son effet (lignes et cellules touchées),
3. s'il clique sur « Appliquer », l'étape est ajoutée à l'historique.
L'historique peut être sauvegardé en « recette » (JSON) et rejoué sur un autre fichier du même type.
Les données originales ne sont jamais modifiées.
"""

from pathlib import Path

import streamlit as st

from modules.export import vers_csv, vers_excel
from modules.preparation import (
    CASSES, METHODES_ABERRANTES, METHODES_MANQUANTS, TYPES, ErreurPreparation,
    apercu_effet, decrire_etape, effet_nul, methodes_manquants_possibles, types_possibles,
)
from modules.qualite import bornes_iqr, est_texte, format_nombre, masque_aberrantes, nb_espaces_superflus, variantes_texte
from modules.recettes import ErreurRecette, analyser_compatibilite, appliquer_recette, creer_recette, lire_recette, vers_json
from modules.types_colonnes import detecter_type
from vues import commun


# ---------------------------------------------------------------------------
# Formulaires : un par opération. Chacun renvoie une étape (dict) ou None.
# ---------------------------------------------------------------------------

def formulaire_doublons(df):
    nb_doublons = int(df.duplicated().sum())
    if nb_doublons == 0:
        st.success("Aucune ligne en double.", icon=":material/check_circle:")
        return None
    st.write(f"{nb_doublons} ligne(s) sont des copies exactes d'une autre ligne. "
             "La première occurrence de chaque ligne est conservée.")
    return {"action": "supprimer_doublons"}


def noter(nom: str, valeur):
    """Déclare au guide la valeur d'un widget du formulaire (suivi des flèches de « Montre-moi »)."""
    commun.noter_widget(f"preparation.{nom}", valeur)


def formulaire_manquants(df):
    colonnes = [c for c in df.columns if df[c].isna().any()]
    if not colonnes:
        st.success("Aucune valeur manquante.", icon=":material/check_circle:")
        return None

    nb_vides = df.isna().sum()
    colonne = st.selectbox("Colonne", colonnes, index=commun.index_impose("preparation.colonne", colonnes),
                           format_func=lambda c: f"{c} ({nb_vides[c]} vide(s))")
    noter("colonne", colonne)
    # Les méthodes proposées dépendent du type : pas de moyenne sur du texte.
    methodes = methodes_manquants_possibles(df[colonne])
    methode = st.radio("Que faire des cellules vides ?", methodes, index=commun.index_impose("preparation.choix", methodes),
                       format_func=METHODES_MANQUANTS.get)
    noter("choix", methode)
    etape = {"action": "valeurs_manquantes", "colonne": colonne, "methode": methode}
    if methode == "plus_frequente":
        ex_aequo = df[colonne].mode()
        if len(ex_aequo) > 1:
            st.caption(f"{len(ex_aequo)} valeurs sont à égalité : la plus petite "
                       f"(ou la première par ordre alphabétique) est retenue, « {ex_aequo.iloc[0]} ».")
    if methode == "valeur":
        etape["valeur"] = st.text_input("Valeur de remplacement", placeholder="ex. Inconnu, 0, 15/03/2024")
    return etape


def formulaire_textes(df):
    colonnes = [c for c in df.columns if est_texte(df[c]) and df[c].notna().any()]
    if not colonnes:
        st.info("Aucune colonne de texte.", icon=":material/info:")
        return None

    # Les colonnes avec des incohérences sont proposées en premier.
    def a_corriger(c):
        return bool(variantes_texte(df[c])) or nb_espaces_superflus(df[c]) > 0
    colonnes = sorted(colonnes, key=lambda c: not a_corriger(c))
    colonne = st.selectbox("Colonne", colonnes, index=commun.index_impose("preparation.colonne", colonnes),
                           format_func=lambda c: f"{c} — incohérences détectées" if a_corriger(c) else c)
    noter("colonne", colonne)

    variantes = variantes_texte(df[colonne])
    if variantes:
        exemples = " · ".join(" / ".join(f"« {v} »" for v in groupe) for groupe in variantes[:3])
        st.caption(f"Variantes trouvées : {exemples}")
    casse = st.radio("Écriture à appliquer", list(CASSES), format_func=CASSES.get,
                     index=commun.index_impose("preparation.choix", CASSES),
                     help="Dans tous les cas, les espaces en trop sont supprimés.")
    noter("choix", casse)
    return {"action": "harmoniser_texte", "colonne": colonne, "casse": casse}


def formulaire_aberrantes(df):
    colonnes = [c for c in df.columns if bornes_iqr(df[c]) is not None]
    if not colonnes:
        st.info("Aucune colonne numérique sur laquelle la méthode IQR s'applique.", icon=":material/info:")
        return None

    nb_aberrantes = {c: int(masque_aberrantes(df[c]).sum()) for c in colonnes}
    colonne = st.selectbox("Colonne", colonnes, index=commun.index_impose("preparation.colonne", colonnes),
                           format_func=lambda c: f"{c} ({nb_aberrantes[c]} aberrante(s))")
    noter("colonne", colonne)
    bas, haut = bornes_iqr(df[colonne])
    st.caption(f"Valeurs normales selon la méthode IQR : entre {format_nombre(bas)} et {format_nombre(haut)}.")
    if nb_aberrantes[colonne] == 0:
        st.success("Aucune valeur aberrante dans cette colonne.", icon=":material/check_circle:")
        return None

    methode = st.radio("Que faire des valeurs aberrantes ?", list(METHODES_ABERRANTES),
                       index=commun.index_impose("preparation.choix", METHODES_ABERRANTES),
                       format_func=METHODES_ABERRANTES.get)
    noter("choix", methode)
    if methode == "garder":
        st.info("Les valeurs sont conservées telles quelles : aucune étape n'est ajoutée.", icon=":material/info:")
        return None
    return {"action": "valeurs_aberrantes", "colonne": colonne, "methode": methode}


def formulaire_type(df):
    colonne = st.selectbox("Colonne", list(df.columns), index=commun.index_impose("preparation.colonne", df.columns))
    noter("colonne", colonne)
    st.caption(f"Type actuel : {detecter_type(df[colonne])}")
    types = types_possibles(df[colonne])
    nouveau_type = st.radio("Nouveau type", types, index=commun.index_impose("preparation.choix", types),
                            format_func=TYPES.get)
    noter("choix", nouveau_type)
    return {"action": "changer_type", "colonne": colonne, "nouveau_type": nouveau_type}


def formulaire_renommer(df):
    colonne = st.selectbox("Colonne", list(df.columns), index=commun.index_impose("preparation.colonne", df.columns))
    noter("colonne", colonne)
    nouveau_nom = st.text_input("Nouveau nom", value=commun.valeur_imposee("preparation.nouveau_nom", colonne))
    noter("nouveau_nom", nouveau_nom)
    return {"action": "renommer", "colonne": colonne, "nouveau_nom": nouveau_nom}


def formulaire_supprimer_colonne(df):
    colonne = st.selectbox("Colonne", list(df.columns), index=commun.index_impose("preparation.colonne", df.columns))
    noter("colonne", colonne)
    return {"action": "supprimer_colonne", "colonne": colonne}


# Menu des opérations : texte affiché -> formulaire correspondant.
OPERATIONS = {
    "Supprimer les doublons": formulaire_doublons,
    "Valeurs manquantes": formulaire_manquants,
    "Harmoniser les textes": formulaire_textes,
    "Valeurs aberrantes": formulaire_aberrantes,
    "Changer le type d'une colonne": formulaire_type,
    "Renommer une colonne": formulaire_renommer,
    "Supprimer une colonne": formulaire_supprimer_colonne,
}


# ---------------------------------------------------------------------------
# Sections de la page
# ---------------------------------------------------------------------------

def section_apercu_et_application(df, etape: dict):
    """Montre l'effet de l'étape, puis propose de l'appliquer."""
    try:
        apercu = apercu_effet(df, etape)
    except ErreurPreparation as erreur:
        st.warning(str(erreur), icon=":material/warning:")
        return

    st.markdown("##### Aperçu de l'effet")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes supprimées", apercu["lignes_supprimees"])
    c2.metric("Cellules modifiées", apercu["cellules_modifiees"])
    c3.metric("Cellules vidées", apercu["cellules_videes"])

    if apercu["cellules_videes"] and etape["action"] == "changer_type":
        st.warning(f"{apercu['cellules_videes']} valeur(s) ne peuvent pas être converties "
                   "et deviendront des cellules vides.", icon=":material/warning:")
    for colonne in apercu["colonnes_supprimees"]:
        st.caption(f"La colonne « {colonne} » sera supprimée.")
    if apercu["colonne_renommee"]:
        st.caption(f"« {etape['colonne']} » deviendra « {etape['nouveau_nom'].strip()} ».")
    if not apercu["exemples"].empty:
        st.caption("Exemples de cellules modifiées :")
        st.dataframe(apercu["exemples"], width="stretch")

    rien_a_faire = effet_nul(apercu)
    if rien_a_faire:
        st.info("Cette action ne changerait rien aux données.", icon=":material/info:")
    if st.button("Appliquer", type="primary", icon=":material/check:", disabled=rien_a_faire):
        commun.ajouter_etape(etape)
        st.session_state["message_preparation"] = decrire_etape(etape)
        st.rerun()  # relance la page pour afficher les données à jour partout


def section_historique():
    """Liste des étapes appliquées + annuler / réinitialiser."""
    st.subheader("Historique")
    historique = commun.obtenir_historique()
    if not historique:
        st.caption("Aucune action pour l'instant : les données sont identiques aux originales.")
    else:
        for numero, etape in enumerate(historique, start=1):
            st.markdown(f"**{numero}.** {decrire_etape(etape)}")
        with st.expander("Voir les étapes au format technique", icon=":material/data_object:"):
            st.caption("Chaque étape est un dictionnaire : la liste pourra être sauvegardée puis rejouée.")
            st.json(historique)

    c1, c2 = st.columns(2)
    if c1.button("Annuler la dernière action", icon=":material/undo:", disabled=not historique, width="stretch"):
        commun.annuler_derniere_etape()
        st.rerun()
    if c2.button("Revenir aux données originales", icon=":material/restart_alt:", disabled=not historique,
                 width="stretch"):
        commun.revenir_aux_originales()
        st.rerun()


def afficher_bilan_recette():
    """Résultat de la dernière recette appliquée (enregistré juste avant st.rerun)."""
    bilan = st.session_state.pop("bilan_recette", None)
    if not bilan:
        return
    ignorees = [(numero, texte, message) for numero, texte, ok, message in bilan if not ok]
    st.success(f"Recette appliquée : {len(bilan) - len(ignorees)} étape(s) sur {len(bilan)}.",
               icon=":material/check_circle:")
    if ignorees:
        st.warning("Étape(s) ignorée(s) :\n" + "\n".join(f"- **{numero}.** {message}" for numero, _, message in ignorees),
                   icon=":material/warning:")


def rejouer_recette(fichier, originales):
    """Lit la recette, dit ce qui manque dans ce fichier, puis la rejoue si l'utilisateur le demande."""
    try:
        recette = lire_recette(fichier.getvalue())
    except ErreurRecette as erreur:
        st.error(str(erreur), icon=":material/error:")
        return
    st.caption(f"« {recette['nom']} » : {len(recette['etapes'])} étape(s), créée le {recette['creee_le']} "
               f"à partir de « {recette['fichier_source']} ».")

    # Vérification AVANT de rejouer : rien n'est modifié tant qu'on n'a pas cliqué
    compatibilite = analyser_compatibilite(recette, originales)
    if not compatibilite["meme_type"]:
        st.warning(f"Seulement {format_nombre(round(100 * compatibilite['part_colonnes_source']))} % des colonnes du "
                   "fichier d'origine sont présentes : ce fichier ne semble pas du même type.", icon=":material/warning:")
    if compatibilite["absentes"]:
        st.warning("Colonne(s) absente(s) de ce fichier : " + ", ".join(f"« {c} »" for c in compatibilite["absentes"])
                   + ". Ces étapes seront ignorées :\n"
                   + "\n".join(f"- **{numero}.** {texte}" for numero, texte in compatibilite["etapes_concernees"]),
                   icon=":material/warning:")
    for numero, action in compatibilite["actions_inconnues"]:
        st.warning(f"Étape {numero} : action inconnue « {action} », elle sera ignorée.", icon=":material/warning:")
    if not compatibilite["absentes"] and not compatibilite["actions_inconnues"]:
        st.success("Toutes les colonnes utilisées par la recette sont présentes.", icon=":material/check_circle:")

    historique = commun.obtenir_historique()
    if historique:
        st.caption(f"La préparation actuelle ({len(historique)} étape(s)) sera remplacée par celle de la recette.")
    if st.button("Appliquer la recette", type="primary", icon=":material/play_arrow:", width="stretch"):
        resultat = appliquer_recette(recette, originales)
        if not resultat["appliquees"]:
            st.error("Aucune étape n'a pu être appliquée : les données ne sont pas modifiées.", icon=":material/error:")
            return
        commun.remplacer_preparation(resultat["donnees"], resultat["appliquees"])
        st.session_state["bilan_recette"] = resultat["bilan"]
        st.rerun()


def section_recettes(originales):
    """Sauvegarder l'historique en recette (JSON) / rejouer une recette sur le fichier actuel."""
    st.subheader("Recettes")
    st.caption("Une recette est la liste des étapes ci-dessus, enregistrée dans un fichier JSON. Tu peux la rejouer "
               "sur un autre fichier du même type (par exemple les ventes du mois suivant) : chaque étape est "
               "recalculée sur ce fichier (la médiane du nouveau fichier, par exemple).")
    afficher_bilan_recette()
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.markdown("##### Sauvegarder la préparation")
        historique = commun.obtenir_historique()
        nom_fichier = st.session_state[commun.CLE_NOM_FICHIER]
        nom = st.text_input("Nom de la recette", placeholder=f"Préparation de {nom_fichier}", key="recette_nom")
        recette = creer_recette(historique, list(originales.columns), nom_fichier, nom)
        st.download_button("Télécharger la recette (JSON)", lambda: vers_json(recette),
                           f"recette_{Path(nom_fichier).stem}.json", mime="application/json", on_click="ignore",
                           icon=":material/save:", disabled=not historique, width="stretch")
        if not historique:
            st.caption("Applique d'abord au moins une étape.")
    with droite:
        st.markdown("##### Rejouer une recette sur ce fichier")
        fichier = st.file_uploader("Fichier de recette (.json)", type=["json"], key="recette_fichier")
        if fichier is not None:
            rejouer_recette(fichier, originales)


def section_telechargement(df):
    """
    Boutons de téléchargement des données préparées.
    On passe une fonction (lambda) plutôt que le fichier lui-même : le fichier
    n'est fabriqué qu'au moment du clic (un export Excel peut prendre quelques secondes).
    on_click="ignore" : télécharger ne relance pas la page.
    """
    st.subheader("Télécharger les données préparées")
    nom = Path(st.session_state[commun.CLE_NOM_FICHIER]).stem + "_prepare"
    c1, c2 = st.columns(2)
    c1.download_button("CSV (point-virgule, pour Excel FR)", lambda: vers_csv(df), f"{nom}.csv",
                       mime="text/csv", on_click="ignore", icon=":material/download:", width="stretch")
    c2.download_button("Excel (.xlsx)", lambda: vers_excel(df), f"{nom}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       on_click="ignore", icon=":material/download:", width="stretch")


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Préparation")
commun.exiger_donnees()

df = commun.obtenir_donnees()
originales = commun.obtenir_originales()

# Message de confirmation de la dernière action (enregistré juste avant st.rerun)
message = st.session_state.pop("message_preparation", None)
if message:
    st.success(f"Appliqué : {message}", icon=":material/check_circle:")

# Indicateurs, avec l'écart par rapport aux données originales (affiché seulement s'il y en a un)
ecart_lignes = df.shape[0] - originales.shape[0]
ecart_colonnes = df.shape[1] - originales.shape[1]
c1, c2, c3 = st.columns(3)
c1.metric("Lignes", df.shape[0], ecart_lignes or None, delta_color="off")
c2.metric("Colonnes", df.shape[1], ecart_colonnes or None, delta_color="off")
c3.metric("Étapes appliquées", len(commun.obtenir_historique()))

st.subheader("Nouvelle action")
operation = st.selectbox("Opération", list(OPERATIONS), index=commun.index_impose("preparation.operation", OPERATIONS))
noter("operation", operation)
with st.container(border=True):
    etape = OPERATIONS[operation](df)
    if etape is not None:
        section_apercu_et_application(df, etape)

st.divider()
section_historique()
st.divider()
section_recettes(originales)
st.divider()
section_telechargement(df)

with st.expander("Aperçu des données actuelles", icon=":material/table_view:"):
    st.dataframe(df.head(50), width="stretch")
