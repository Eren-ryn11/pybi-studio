"""
Page « Machine Learning » : parcours guidé en 3 étapes pour prédire une colonne,
puis simulation « Et si ? » et utilisation du modèle sur un nouveau cas ou un fichier entier.
On utilise les données préparées.
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from modules.chargement import ErreurChargement, charger_fichier
from modules.export import vers_csv, vers_excel
from modules import lineaires, simulation
from modules.graphiques import (
    creer_figure, definition_par_defaut, graphique_ajustements, graphique_effet_variable, graphique_importances,
    graphique_matrice_confusion, graphique_probabilites, graphique_reel_predit,
)
from modules.ml import (
    CHOIX_TACHE, EXPLICATION_PENALITE, EXPLICATIONS_METRIQUES, MODELES, MODELES_LEGERS, NOM_SCORE, NOYAUX_SVM, POIDS_KNN, REGLAGES_DEFAUT,
    ErreurML, alerte_gros_dataset, alerte_surapprentissage, analyser_explicatives, champs_formulaire,
    cible_par_defaut, detecter_fuites, detecter_tache, probleme_cible, entrainer_et_comparer, importances_du_modele,
    modele_par_cle, modeles_par_defaut, phrases_matrice_confusion, phrases_regression, predire, predire_un_cas,
    preparer_fichier_a_predire, resume_tache, taches_possibles, avertissement_forcage, desequilibre,
)
from modules.qualite import format_nombre
from modules.types_colonnes import role_colonne
from vues import commun


NOMS_ROLES = {"nombre": "nombre", "date": "date", "categorie": "catégorie"}
STYLE_VERDICT = {"fiable": (st.success, ":material/verified:"),
                 "moyen": (st.warning, ":material/help:"),
                 "peu fiable": (st.error, ":material/report:")}


# La recherche de fuites entraîne un petit modèle par colonne : on garde le résultat en mémoire
# tant que les données et les choix ne changent pas.
@st.cache_data(show_spinner="Recherche de fuites de données…")
def fuites_en_cache(df, cible, colonnes, tache):
    return detecter_fuites(df, cible, list(colonnes), tache)


def nombre(valeur, decimales=2) -> str:
    return format_nombre(round(valeur, decimales))


# ---------------------------------------------------------------------------
# Étapes 1 à 3
# ---------------------------------------------------------------------------

def etape_cible(df) -> tuple[str, str, bool]:
    st.subheader("1. Que voulez-vous prédire ?")
    colonne_choix, colonne_apercu = st.columns([1, 1], gap="large")
    with colonne_choix:
        candidates = [c for c in df.columns if role_colonne(df[c]) != "date"]
        # Les widgets ont une clé : le guide peut ainsi les régler (« Fais-le pour moi »).
        # Valeur de départ : la cible proposée, si aucune valeur valide n'est déjà en mémoire.
        if st.session_state.get("ml_cible") not in candidates:
            st.session_state["ml_cible"] = cible_par_defaut(df, candidates)
        cible = st.selectbox("Colonne à prédire", candidates, key="ml_cible",
                             format_func=lambda c: f"{c}  ·  {NOMS_ROLES[role_colonne(df[c])]}")
        commun.noter_widget("ml.cible", cible)  # suivi des flèches du guide
        tache_auto, explication = detecter_tache(df[cible])
        st.info(f"**Type de problème détecté : {resume_tache(df[cible], tache_auto)}.** {explication}",
                icon=":material/lightbulb:")
        # « Automatique » suit la détection ; on peut forcer l'autre type (la régression exige des nombres)
        choix_possibles = ["automatique"] + taches_possibles(df[cible])
        cle_tache = f"ml_tache_{cible}"  # une clé par cible : nouvelle cible = type redétecté
        if st.session_state.get(cle_tache) not in choix_possibles:
            st.session_state[cle_tache] = "automatique"
        choix = st.selectbox("Type de problème", choix_possibles, key=cle_tache, format_func=CHOIX_TACHE.get,
                             help="Automatique : le type détecté ci-dessus. Classification : prédire une catégorie. "
                                  "Régression : prédire un nombre.")
        tache = tache_auto if choix == "automatique" else choix
        avertissement = avertissement_forcage(df[cible], tache)
        if avertissement:
            st.warning(avertissement, icon=":material/warning:")
        # Signalé tout de suite, plutôt qu'après un clic sur « Entraîner »
        probleme = probleme_cible(df[cible], tache)
        if probleme:
            st.error(probleme, icon=":material/error:")
        elif tache == "classification":
            repartition = desequilibre(df[cible])
            st.caption("Répartition des catégories : " + " · ".join(
                f"{k} {nombre(100 * v, 1)} %" for k, v in repartition["parts"].items()))
            if repartition["desequilibre"]:
                st.warning(f"**Classes déséquilibrées** : « {repartition['minoritaire']} » ne représente que "
                           f"{nombre(100 * repartition['part_minoritaire'], 1)} % des lignes (moins de 15 %). Un modèle "
                           "qui répond toujours la catégorie majoritaire aurait déjà une bonne exactitude : "
                           "l'application garde donc les mêmes proportions dans l'apprentissage et dans le test "
                           "(stratification) et classe les modèles avec le F1 moyen des catégories. Regarde surtout "
                           "le rappel de la petite catégorie dans la matrice de confusion.",
                           icon=":material/balance:")
    with colonne_apercu:
        type_graphique = "barres" if tache == "classification" else "histogramme"
        figure, _ = creer_figure(df, definition_par_defaut(type=type_graphique, x=cible,
                                                           titre=f"Répartition de « {cible} »"), hauteur=280)
        if figure is not None:
            commun.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    return cible, tache, probleme is None


def etape_explicatives(df, cible: str, tache: str) -> list[str]:
    st.subheader("2. Avec quelles informations ?")
    analyse = analyser_explicatives(df, cible)
    version = st.session_state.get(commun.CLE_VERSION, 0)
    cle = f"ml_colonnes_{cible}_{version}"  # nouvelle cible ou nouvelles données : on repart des choix par défaut
    if cle not in st.session_state:
        st.session_state[cle] = [a["colonne"] for a in analyse if a["inclure"]]
    colonnes = st.multiselect("Colonnes explicatives", [a["colonne"] for a in analyse], key=cle,
                              help="Les informations que le modèle utilisera pour prédire.")
    commun.noter_widget("ml.colonnes", colonnes)  # suivi des flèches du guide

    exclues = [a for a in analyse if not a["inclure"]]
    if exclues:
        with st.expander(f"{len(exclues)} colonne(s) exclue(s) par défaut", icon=":material/block:"):
            for a in exclues:
                st.markdown(f"- **{a['colonne']}** : {a['raison']}")
            st.caption("Vous pouvez les ajouter quand même dans la liste ci-dessus.")
    for a in analyse:
        if a["role"] == "date" and a["colonne"] in colonnes:
            st.caption(f":material/event: « {a['colonne']} » : {a['raison']}.")

    for fuite in fuites_en_cache(df, cible, tuple(colonnes), tache):
        st.warning(f"**Fuite de données possible.** {fuite['message']}", icon=":material/warning:")
    return colonnes


def choix_des_modeles(df, cible: str, tache: str) -> list[str]:
    """Cases à cocher « Modèles à comparer ». Gros fichier : version allégée cochée par défaut."""
    nb_lignes = int(df[cible].notna().sum())
    prefixe = f"ml_modele_{st.session_state.get(commun.CLE_VERSION, 0)}_"  # nouvelles données : cases par défaut
    alerte = alerte_gros_dataset(nb_lignes)
    if alerte:
        st.warning(alerte, icon=":material/speed:")
        # Avant la création des cases : on peut encore changer leur valeur
        if st.button("Utiliser la version allégée", icon=":material/bolt:", key="ml_version_allegee"):
            for cle in MODELES:
                st.session_state[prefixe + cle] = cle in MODELES_LEGERS

    st.markdown("**Modèles à comparer**")
    par_defaut = modeles_par_defaut(nb_lignes)
    choix = []
    cases = st.columns(3)
    for numero, cle in enumerate(c for c in MODELES if c != "reference"):
        if prefixe + cle not in st.session_state:
            st.session_state[prefixe + cle] = cle in par_defaut
        aide = MODELES[cle]["explication"]
        if tache == "classification" and "aide_classification" in MODELES[cle]:
            aide = MODELES[cle]["aide_classification"] + " " + aide
        if cases[numero % 3].checkbox(MODELES[cle]["nom"], key=prefixe + cle, help=aide):
            choix.append(cle)
    st.caption("La référence naïve est toujours calculée : c'est l'étalon qui sert à juger les autres modèles.")
    return choix


def reglages_avances() -> dict:
    """Volet « Réglages avancés » : les principaux hyperparamètres des nouveaux modèles."""
    with st.expander("Réglages avancés", icon=":material/tune:"):
        st.caption("Les valeurs par défaut conviennent dans la plupart des cas.")
        if st.button("Remettre les valeurs par défaut", icon=":material/restart_alt:", key="ml_reglages_defaut"):
            commun.effacer_cles(("ml_reglage_",))  # avant la création des widgets : ils reprennent leur défaut
        knn, boosting, svm = REGLAGES_DEFAUT["knn"], REGLAGES_DEFAUT["boosting"], REGLAGES_DEFAUT["svm"]
        colonne_knn, colonne_boosting, colonne_svm = st.columns(3, gap="large")
        with colonne_knn:
            st.markdown(f"**{MODELES['knn']['nom']}**")
            voisins = st.number_input("Nombre de voisins (K)", 1, 50, knn["voisins"], key="ml_reglage_knn_voisins",
                                      help="Petit K : suit les détails (risque d'apprendre le bruit). "
                                           "Grand K : réponse plus lisse, mais moins fine.")
            poids = st.selectbox("Poids des voisins", list(POIDS_KNN), format_func=POIDS_KNN.get,
                                 key="ml_reglage_knn_poids")
        with colonne_boosting:
            st.markdown(f"**{MODELES['boosting']['nom']}**")
            arbres = st.number_input("Nombre d'arbres", 10, 500, boosting["arbres"], step=10,
                                     key="ml_reglage_boosting_arbres",
                                     help="Plus d'arbres : plus précis, mais plus long et risque d'apprendre par cœur.")
            taux = st.select_slider("Taux d'apprentissage", [0.01, 0.05, 0.1, 0.2, 0.3], boosting["taux"],
                                    key="ml_reglage_boosting_taux",
                                    help="La part d'erreur que chaque nouvel arbre corrige. Petit taux : plus prudent, "
                                         "mais il faut plus d'arbres.")
            profondeur = st.number_input("Profondeur des arbres", 1, 8, boosting["profondeur"],
                                         key="ml_reglage_boosting_profondeur",
                                         help="Nombre de questions par arbre. 2 à 4 suffit en général.")
        with colonne_svm:
            st.markdown(f"**{MODELES['svm']['nom']}**")
            severite = st.select_slider("C (sévérité)", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0], svm["C"],
                                        key="ml_reglage_svm_C",
                                        help="Petit C : accepte quelques erreurs pour une frontière simple. "
                                             "Grand C : colle aux données d'entraînement (risque d'apprendre par cœur).")
            noyau = st.selectbox("Forme de la frontière (noyau)", list(NOYAUX_SVM), format_func=NOYAUX_SVM.get,
                                 key="ml_reglage_svm_noyau")
    return {"knn": {"voisins": int(voisins), "poids": poids},
            "boosting": {"arbres": int(arbres), "taux": taux, "profondeur": int(profondeur)},
            "svm": {"C": severite, "noyau": noyau}}


def etape_entrainement(df, cible: str, colonnes: list[str], tache: str, cible_valide: bool):
    st.subheader("3. Entraîner et comparer")
    st.caption("80 % des lignes servent à apprendre, 20 % sont mises de côté pour tester le modèle sur des cas "
               "qu'il n'a jamais vus. Les modèles sont aussi comparés par validation croisée (5 essais).")
    with st.expander("Les modèles comparés", icon=":material/school:"):
        for modele in MODELES.values():
            aide = f" *{modele['aide_classification']}*" if tache == "classification" and "aide_classification" in modele else ""
            st.markdown(f"**{modele['nom']}** — {modele['explication']}{aide}")
        st.info(EXPLICATION_PENALITE, icon=":material/tune:")
    choix = choix_des_modeles(df, cible, tache)
    reglages = reglages_avances()

    configuration = commun.configuration_modele(cible, colonnes, tache, choix, reglages)
    if not choix:
        st.caption(":material/info: Cochez au moins un modèle à comparer.")
    if st.button("Entraîner les modèles", type="primary", icon=":material/model_training:",
                 disabled=not (colonnes and cible_valide and choix)):
        barre = st.progress(0.0, text="Préparation…")
        try:
            resultats = entrainer_et_comparer(df, cible, colonnes, tache,
                                              progression=lambda fraction, texte: barre.progress(fraction, text=texte),
                                              choix_modeles=choix, reglages=reglages)
        except ErreurML as erreur:
            barre.empty()
            st.error(str(erreur), icon=":material/error:")
            st.session_state.pop("ml_resultats", None)
            return None
        barre.empty()
        commun.enregistrer_modele(resultats, configuration)

    resultats = st.session_state.get("ml_resultats")
    if resultats is not None and st.session_state.get("ml_configuration") != configuration:
        st.info(f"Vos choix ont changé depuis le dernier entraînement (cible : « {resultats['cible']} »). "
                "Cliquez sur « Entraîner les modèles » pour mettre à jour les résultats ci-dessous.",
                icon=":material/sync_problem:")
    return resultats


# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------

def tableau_comparaison(resultats: dict) -> pd.DataFrame:
    nom_score = NOM_SCORE[resultats["tache"]]
    lignes = []
    for modele in resultats["modeles"]:
        ligne = {"Modèle": ("★ " if modele["cle"] == resultats["meilleur"] else "") + modele["nom"],
                 "Temps (s)": modele["duree"],  # juste après le nom : visible sans faire défiler le tableau
                 f"{nom_score} validation croisée": modele["cv_moyenne"],
                 "± écart": modele["cv_ecart"]}
        ligne.update({f"{nom} (test)": valeur for nom, valeur in modele["metriques"].items()})
        ligne[f"{nom_score} sur l'apprentissage"] = modele["score_entrainement"]
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def section_verdict(resultats: dict):
    verdict = resultats["verdict"]
    afficher, icone = STYLE_VERDICT[verdict["niveau"]]
    afficher(f"**Verdict : {verdict['niveau']}.** {verdict['explication']}", icon=icone)
    for alerte in resultats["alertes"]:
        st.warning(alerte, icon=":material/warning:")
    st.caption(f"{resultats['nb_lignes']} lignes : {resultats['nb_entrainement']} pour apprendre, "
               f"{resultats['nb_test']} pour tester. Validation croisée sur {resultats['nb_lignes_validation']} lignes.")

    st.markdown("##### Comparaison des modèles")
    tableau = tableau_comparaison(resultats)
    formats = {c: st.column_config.NumberColumn(format="%.3f") for c in tableau.columns if c != "Modèle"}
    formats["Temps (s)"] = st.column_config.NumberColumn(format="%.2f", help="Validation croisée + entraînement + test")
    st.dataframe(tableau, hide_index=True, width="stretch", column_config=formats)
    st.caption("★ = meilleur modèle selon la validation croisée. Le score « sur l'apprentissage » sert seulement "
               "à repérer le surapprentissage : un modèle doit être jugé sur des données qu'il n'a pas vues. "
               "Le temps comprend la validation croisée, l'entraînement et le test.")


def section_details(resultats: dict, cle: str):
    modele = modele_par_cle(resultats, cle)
    if cle != resultats["meilleur"]:  # le verdict du haut concerne le meilleur : on donne celui du modèle choisi
        verdict = simulation.fiabilite(resultats, cle)
        afficher, icone = STYLE_VERDICT[verdict["niveau"]]
        afficher(f"**Verdict pour ce modèle : {verdict['niveau']}.** {verdict['explication']}", icon=icone)
        if alerte_surapprentissage(modele):
            st.warning(alerte_surapprentissage(modele), icon=":material/warning:")
    metriques = modele["metriques"]
    colonnes = st.columns(len(metriques))
    for colonne, (nom, valeur) in zip(colonnes, metriques.items()):
        colonne.metric(nom, nombre(valeur, 3), help=EXPLICATIONS_METRIQUES[nom])

    y_test, predictions = resultats["y_test"], modele["predictions_test"]
    if resultats["tache"] == "classification":
        st.markdown("##### Matrice de confusion")
        gauche, droite = st.columns([1, 1], gap="large")
        matrice = confusion_matrix(y_test, predictions, labels=resultats["classes"])
        gauche.plotly_chart(graphique_matrice_confusion(matrice, resultats["classes"]), width="stretch",
                            config={"displayModeBar": False})
        with droite:
            st.caption("Chaque ligne = la vraie catégorie, chaque colonne = ce que le modèle a prédit. "
                       "Les cases de la diagonale sont les bonnes réponses.")
            for phrase in phrases_matrice_confusion(y_test, predictions, resultats["classes"]):
                st.markdown(f"- {phrase}")
    else:
        for phrase in phrases_regression(metriques, resultats["cible"]):
            st.markdown(f"- {phrase}")
        commun.plotly_chart(graphique_reel_predit(y_test, predictions, resultats["cible"]), width="stretch",
                        config={"displayModeBar": False})
        st.caption("Chaque point est une ligne de test. Plus les points sont proches de la diagonale, "
                   "plus les prédictions sont justes.")


def section_importances(resultats: dict, cle: str):
    modele = modele_par_cle(resultats, cle)
    nom_score = NOM_SCORE[resultats["tache"]]
    with st.spinner("Calcul de l'importance des variables…"):
        importances = importances_du_modele(resultats, cle)
    st.caption(f"Calculée pour « {modele['nom']} » : on mélange au hasard une colonne "
               f"à la fois dans les données de test, et on mesure de combien le {nom_score} baisse. "
               "Plus la baisse est grande, plus le modèle a besoin de cette colonne. Une valeur proche de 0, "
               "ou négative (le mélange a amélioré le score par hasard), signifie que la colonne n'aide pas. "
               "Le trait gris montre la variation entre 5 mélanges.")
    commun.plotly_chart(graphique_importances(importances, nom_score), width="stretch",
                    config={"displayModeBar": False})
    st.info("**Importance n'est pas causalité.** Une colonne importante aide le modèle à prédire, "
            "mais n'est pas forcément la cause du résultat : elle peut simplement varier en même temps "
            "qu'une autre cause. Deux colonnes très liées peuvent aussi se partager l'importance.",
            icon=":material/info:")


def formulaire_un_cas(resultats: dict, cle: str, df):
    """Formulaire généré automatiquement à partir des colonnes explicatives."""
    with st.form("formulaire_prediction"):
        valeurs = {}
        colonnes = st.columns(3)
        for numero, champ in enumerate(champs_formulaire(df, resultats["roles"])):
            with colonnes[numero % 3]:
                nom = champ["colonne"]
                if champ["role"] == "nombre":
                    valeurs[nom] = st.number_input(
                        nom, value=int(champ["defaut"]) if champ["entier"] else champ["defaut"],
                        step=1 if champ["entier"] else None,
                        help=f"Valeurs observées : de {nombre(champ['min'])} à {nombre(champ['max'])}")
                elif champ["role"] == "date":
                    valeurs[nom] = pd.Timestamp(st.date_input(nom, value=champ["defaut"].date(), format="DD/MM/YYYY"))
                else:
                    valeurs[nom] = st.selectbox(nom, champ["options"])
        envoye = st.form_submit_button("Prédire", type="primary", icon=":material/online_prediction:")

    if not envoye:
        return
    resultat = predire_un_cas(resultats, cle, valeurs)
    if resultats["tache"] == "classification":
        probabilite = resultat["probabilites"][str(resultat["prediction"])]
        gauche, droite = st.columns([1, 2])
        gauche.metric(f"« {resultats['cible']} » prédit", str(resultat["prediction"]),
                      f"probabilité {nombre(probabilite, 1)} %", delta_color="off", delta_arrow="off")
        droite.plotly_chart(graphique_probabilites(resultat["probabilites"]), width="stretch",
                            config={"displayModeBar": False})
        st.caption("La probabilité indique la confiance du modèle, pas une certitude : "
                   "elle n'est fiable que si le verdict du modèle l'est.")
    else:
        st.metric(f"« {resultats['cible']} » prédit", nombre(float(resultat["prediction"])))


# ---------------------------------------------------------------------------
# Simulation « Et si ? »
# ---------------------------------------------------------------------------

def curseur(champ: dict, cle: str):
    """Le widget adapté à la colonne (curseur pour un nombre ou une date, liste pour une catégorie)."""
    nom = champ["colonne"]
    if champ["role"] == "categorie":
        return st.selectbox(nom, champ["options"], index=champ["options"].index(champ["defaut"]), key=cle)
    if champ["min"] == champ["max"]:  # un curseur a besoin de deux bornes différentes
        st.caption(f"{nom} : une seule valeur dans les données, elle ne peut pas varier.")
        return champ["defaut"]
    if champ["role"] == "date":
        jour = st.slider(nom, champ["min"].date(), champ["max"].date(), champ["defaut"].date(),
                         format="DD/MM/YYYY", key=cle)
        return pd.Timestamp(jour)
    if champ["entier"]:
        return float(st.slider(nom, int(champ["min"]), int(champ["max"]), int(champ["defaut"]), key=cle))
    return st.slider(nom, float(champ["min"]), float(champ["max"]), float(champ["defaut"]),
                     step=float(champ["pas"]), key=cle)


def texte_valeur(valeur) -> str:
    if isinstance(valeur, pd.Timestamp):
        return valeur.strftime("%d/%m/%Y")
    if isinstance(valeur, float):
        return nombre(valeur)
    return str(valeur)


def texte_ecart(ecart: float, decimales: int, unite: str = "") -> str:
    """« +12,5 pts » ; Streamlit choisit la flèche (haut / bas) d'après le signe."""
    return ("+" if ecart > 0 else "") + nombre(ecart, decimales) + unite + " par rapport au départ"


def avertissement_fiabilite(resultats: dict, cle: str):
    """Avertissement bien visible si le modèle simulé n'est pas fiable."""
    verdict = simulation.fiabilite(resultats, cle)
    if verdict["niveau"] == "peu fiable":
        st.error("**Attention : modèle peu fiable.** " + verdict["explication"] + " Les variations ci-dessous "
                 "montrent seulement ce que le modèle a appris : elles ne décrivent pas la réalité.",
                 icon=":material/report:")
    elif verdict["niveau"] == "moyen":
        st.warning("**Modèle moyennement fiable** : lis les variations comme des tendances, pas comme des "
                   "valeurs exactes.", icon=":material/help:")
    if resultats["alertes"]:
        st.warning(f"{len(resultats['alertes'])} alerte(s) sur ce modèle (voir le verdict plus haut) : "
                   "la simulation en hérite.", icon=":material/warning:")


def afficher_comparaison(resultats: dict, comparaison: dict, nom_valeur: str):
    """La prédiction du cas actuel, avec le changement par rapport au cas de départ."""
    if resultats["tache"] == "classification":
        gauche, droite = st.columns(2)
        change = comparaison["prediction"] != comparaison["prediction_depart"]
        gauche.metric(f"« {resultats['cible']} » prédit", str(comparaison["prediction"]),
                      f"au départ : {comparaison['prediction_depart']}" if change else "inchangé",
                      delta_color="off", delta_arrow="off")
        droite.metric(nom_valeur, f"{nombre(comparaison['valeur'], 1)} %", texte_ecart(comparaison["ecart"], 1, " pts"),
                      delta_color="off", delta_arrow="auto" if round(comparaison["ecart"], 1) else "off")
    else:
        st.metric(nom_valeur, nombre(comparaison["valeur"]), texte_ecart(comparaison["ecart"], 2),
                  delta_color="off", delta_arrow="auto" if round(comparaison["ecart"], 2) else "off")


@st.fragment
def section_simulation(resultats: dict, cle: str, df):
    """
    Onglet « Et si ? ». @st.fragment : quand on bouge un curseur, Streamlit ne relance QUE cette
    fonction, pas toute la page (les autres onglets ne sont pas recalculés) : la mise à jour est immédiate.
    """
    avertissement_fiabilite(resultats, cle)
    st.caption("Modifie les valeurs du cas et regarde la prédiction bouger. Le cas de départ est un cas typique "
               "(médiane de chaque nombre, valeur la plus fréquente de chaque catégorie). Les curseurs couvrent "
               "la plage observée dans les données : le modèle ne sait rien au-delà. Une variation montre ce que le modèle "
               "a appris (une corrélation), pas forcément une cause.")

    # Clés des widgets : liées à la version des données (comme les filtres), effacées à chaque entraînement
    prefixe = f"sim_{st.session_state.get(commun.CLE_VERSION, 0)}_"
    if st.button("Revenir au cas de départ", icon=":material/restart_alt:", key="ml_sim_depart"):
        commun.effacer_cles((prefixe + "valeur_",))  # avant la création des curseurs : ils reprennent leur défaut

    champs = simulation.champs_simulation(df, resultats)
    depart = simulation.cas_de_depart(champs)
    classe = None
    if resultats["tache"] == "classification":
        classes = resultats["classes"]
        classe = st.selectbox("Probabilité à suivre", classes, key=prefixe + "classe",
                              index=classes.index(simulation.classe_suivie_par_defaut(resultats)),
                              format_func=lambda c: f"« {resultats['cible']} » = {c}")
    nom_valeur = simulation.nom_valeur_suivie(resultats, classe)

    gauche, droite = st.columns([1, 1.6], gap="large")
    with gauche:
        st.markdown("##### Valeurs du cas")
        actuel = {champ["colonne"]: curseur(champ, f"{prefixe}valeur_{champ['colonne']}") for champ in champs}

    with droite:
        st.markdown("##### Prédiction")
        comparaison = simulation.comparer(resultats, cle, depart, actuel, classe)
        afficher_comparaison(resultats, comparaison, nom_valeur)
        changees = simulation.modifications(depart, actuel)
        if changees:
            st.caption("Modifié : " + " ; ".join(f"« {c} » {texte_valeur(avant)} → {texte_valeur(apres)}"
                                                 for c, avant, apres in changees))
        else:
            st.caption("Aucune valeur modifiée : c'est le cas de départ.")

        st.markdown("##### Effet d'une seule variable")
        ordre = importances_du_modele(resultats, cle)["Colonne"].tolist()  # la plus importante (pour ce modèle) en premier
        colonne = st.selectbox("Variable à faire varier", ordre, key=prefixe + "variable",
                               help="Triées de la plus importante à la moins importante pour le modèle.")
        effet = simulation.effet_variable(resultats, cle, df, actuel, colonne, classe)
        figure = graphique_effet_variable(
            effet, colonne, resultats["roles"][colonne], nom_valeur,
            actuel=(actuel[colonne], comparaison["valeur"]),
            depart=(depart[colonne], simulation.predire_cas(resultats, cle, [actuel | {colonne: depart[colonne]}],
                                                            classe).loc[0, "valeur"]),
            pourcentage=classe is not None)
        commun.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        mini, maxi = effet["valeur"].min(), effet["valeur"].max()
        unite = " pts" if classe is not None else ""
        st.caption(f"Toutes les autres valeurs restent celles du cas actuel ; seule « {colonne} » varie sur toute "
                   f"sa plage observée. Écart entre le plus bas et le plus haut : {nombre(maxi - mini, 1)}{unite}. "
                   "Une courbe plate signifie que, dans ce cas, le modèle ne tient presque pas compte de cette variable.")


# ---------------------------------------------------------------------------
# Équations et schémas (régression) : les poids w1, w2… de chaque modèle, régression simple / polynomiale / multiple
# ---------------------------------------------------------------------------

MAX_LIGNES_EN_TEXTE = 20   # au-delà, les poids sont rangés dans un tableau


def section_equations(resultats: dict, cle: str, df):
    cible = resultats["cible"]
    if resultats["tache"] != "regression":
        st.info("Les équations « b + w1 × colonne1 + … » sont affichées en régression (prédire un nombre). En "
                "classification, regardez l'onglet « Importance des variables ».", icon=":material/info:")
        return

    st.markdown("##### 1. L'équation de chaque modèle")
    st.caption("Un modèle linéaire prédit avec une formule : prédiction = b + w1 × colonne1 + w2 × colonne2 + … "
               "Chaque poids w dit de combien la prédiction change quand la colonne augmente de 1, les autres restant "
               "fixes. Pour une catégorie (« Filière = Physique »), w est l'effet d'avoir cette valeur. "
               "b (la constante) est la prédiction quand tous les termes valent 0.")
    avec_equation = [m["cle"] for m in resultats["modeles"] if m["cle"] in lineaires.MODELES_A_EQUATION]
    if not avec_equation:
        st.info("Cochez la régression linéaire, polynomiale, Ridge, Lasso ou ElasticNet dans « Modèles à comparer », "
                "puis entraînez à nouveau.", icon=":material/info:")
        return
    ouvert = cle if cle in avec_equation else avec_equation[0]
    for cle_modele in avec_equation:
        equation = lineaires.equation_du_modele(resultats, cle_modele)
        with st.expander(modele_par_cle(resultats, cle_modele)["nom"], expanded=cle_modele == ouvert,
                         icon=":material/functions:"):
            st.markdown(f"**{lineaires.texte_equation(equation, cible)}**")
            termes = equation["termes"]
            lignes = [f"{l['Poids']} ({l['Terme']}) = {lineaires.nombre_lisible(l['Valeur'])}"
                      for l in termes.to_dict("records")]
            if len(lignes) <= MAX_LIGNES_EN_TEXTE:
                st.markdown("  \n".join([f"b (constante) = {lineaires.nombre_lisible(equation['constante'])}"] + lignes))
            else:
                st.markdown(f"b (constante) = {lineaires.nombre_lisible(equation['constante'])}")
                st.dataframe(pd.DataFrame({"Poids": [f"{l['Poids']} ({l['Terme']})" for l in termes.to_dict("records")],
                                           "Valeur": [lineaires.nombre_lisible(v) for v in termes["Valeur"]]}),
                             hide_index=True, width="stretch", height=300)
            if equation["unite_origine"]:
                st.caption("Poids dans l'unité d'origine des colonnes : « +1 » = un an, un euro, une heure de plus…"
                           + (" Lasso met les colonnes peu utiles exactement à 0." if cle_modele == "lasso" else ""))
            else:
                st.caption("Ici, chaque colonne de nombres est d'abord centrée-réduite : « Âge » veut dire "
                           "(Âge − moyenne) / écart-type. Les termes « Âge² » et « Âge × Heures » permettent à la "
                           "prédiction de suivre une courbe au lieu d'une droite.")
    autres = [m["nom"] for m in resultats["modeles"] if m["cle"] not in lineaires.MODELES_A_EQUATION + ["reference"]]
    if autres:
        st.caption(f"{', '.join(autres)} : pas de formule avec des poids w (ce sont des arbres, des voisins ou des "
                   "noyaux). Pour eux, regardez « Importance des variables ».")

    st.markdown("##### 2. Les schémas")
    st.markdown("**Régression simple et polynomiale** (une seule colonne)")
    nombres = [c for c in resultats["colonnes"] if role_colonne(df[c]) == "nombre"]
    if not nombres:
        st.caption("Aucune colonne de nombres parmi les colonnes explicatives : pas de schéma sur une colonne.")
    else:
        gauche, droite = st.columns([2, 1], vertical_alignment="bottom")
        x = gauche.selectbox("Colonne de l'axe X", nombres, key="ml_schema_x")
        degre = droite.slider("Degré du polynôme", 2, lineaires.DEGRE_MAX, 2, key="ml_schema_degre",
                              help="2 : une parabole (x²). Plus le degré est grand, plus la courbe peut se plier.")
        ajustements = [a for a in (lineaires.ajustement_une_colonne(df, x, cible, 1),
                                   lineaires.ajustement_une_colonne(df, x, cible, degre)) if a]
        if not ajustements:
            st.info(f"« {x} » n'a pas assez de valeurs différentes pour tracer une courbe.", icon=":material/info:")
        else:
            commun.plotly_chart(graphique_ajustements(df, x, cible, ajustements), width="stretch",
                                config={"displayModeBar": False}, key="ml_schema_courbes")
            for a in ajustements:
                titre = "Régression simple (droite)" if a["degre"] == 1 else f"Régression polynomiale (degré {a['degre']})"
                st.markdown(f"- **{titre}** : {lineaires.texte_polynome(a, x, cible)} "
                            f"(R² = {nombre(a['r2'], 3)}, sur {format_nombre(a['lignes'])} lignes)")
            st.caption("Régression simple : une droite, cible ≈ b + w × x. Polynomiale : on ajoute x², x³… et la "
                       "courbe peut se plier. Un degré trop grand colle aux points mais invente des virages "
                       "(surapprentissage). Ces deux schémas n'utilisent QUE la colonne de l'axe X.")

    st.markdown("**Régression multiple** (toutes les colonnes explicatives à la fois)")
    cle_multiple = st.selectbox("Modèle", avec_equation, key="ml_schema_modele",
                                index=avec_equation.index("lineaire") if "lineaire" in avec_equation else 0,
                                format_func=lambda c: modele_par_cle(resultats, c)["nom"])
    commun.plotly_chart(graphique_reel_predit(resultats["y_test"], modele_par_cle(resultats, cle_multiple)["predictions_test"],
                                              cible), width="stretch", config={"displayModeBar": False},
                        key="ml_schema_multiple")
    st.caption(f"Avec {len(resultats['colonnes'])} colonnes, l'équation décrit un plan (2 colonnes) ou un "
               "« hyperplan » (plus de 2) : impossible à dessiner. On compare donc la valeur réelle et la valeur "
               "prédite sur les lignes de test : plus les points sont près de la diagonale, meilleur est le modèle.")


def prediction_fichier(resultats: dict, cle: str):
    st.caption("Le fichier doit contenir les colonnes explicatives (les autres sont ignorées). "
               "Les conversions et renommages de la page Préparation lui sont appliqués ; "
               "les cellules vides sont complétées par le modèle.")
    fichier = st.file_uploader("Fichier à prédire (CSV, Excel ou JSON)", type=["csv", "txt", "xlsx", "json", "jsonl"], key="ml_fichier")
    if fichier is None:
        return
    try:
        nouveau, _ = charger_fichier(fichier.name, fichier.getvalue())
        nouveau, messages = preparer_fichier_a_predire(nouveau, commun.obtenir_historique())
        resultat = predire(resultats, cle, nouveau)
    except (ErreurChargement, ErreurML) as erreur:
        st.error(str(erreur), icon=":material/error:")
        return
    for message in messages:
        st.caption(f":material/info: {message}")

    st.success(f"{len(resultat)} ligne(s) prédite(s).", icon=":material/check_circle:")
    st.dataframe(resultat.head(50), width="stretch")
    nom = Path(fichier.name).stem + "_predictions"
    c1, c2 = st.columns(2)
    c1.download_button("Télécharger (CSV)", lambda: vers_csv(resultat), f"{nom}.csv", mime="text/csv",
                       on_click="ignore", icon=":material/download:", width="stretch")
    c2.download_button("Télécharger (Excel)", lambda: vers_excel(resultat), f"{nom}.xlsx", on_click="ignore",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       icon=":material/download:", width="stretch")


def afficher_resultats(resultats: dict, df):
    st.divider()
    section_verdict(resultats)

    cles = [m["cle"] for m in resultats["modeles"]]
    cle = st.selectbox("Modèle à examiner et à utiliser pour prédire", cles, index=cles.index(resultats["meilleur"]),
                       format_func=lambda c: modele_par_cle(resultats, c)["nom"]
                       + (" (meilleur)" if c == resultats["meilleur"] else ""))
    libelles = [":material/analytics: Résultats détaillés", ":material/leaderboard: Importance des variables",
                ":material/functions: Équations et schémas", ":material/tune: Et si ?",
                ":material/edit_note: Prédire un cas", ":material/upload_file: Prédire un fichier"]
    # Avec une clé, l'onglet ouvert est conservé après un clic sur « Prédire ». Pendant l'autopilote, une autre
    # clé (donc de nouveaux onglets) ouvre l'onglet choisi par l'autopilote.
    impose = commun.onglet_impose("ml.onglet", libelles)
    onglets = st.tabs(libelles, key=f"ml_onglets_autopilote_{impose}" if impose else "ml_onglets", default=impose)
    with onglets[0]:
        section_details(resultats, cle)
    with onglets[1]:
        section_importances(resultats, cle)
    with onglets[2]:
        section_equations(resultats, cle, df)
    with onglets[3]:
        section_simulation(resultats, cle, df)
    with onglets[4]:
        formulaire_un_cas(resultats, cle, df)
    with onglets[5]:
        prediction_fichier(resultats, cle)


# ---------------------------------------------------------------------------
# Contenu de la page
# ---------------------------------------------------------------------------

st.title("Machine Learning")
commun.exiger_donnees()
df = commun.obtenir_donnees()
st.caption("Prédire une colonne à partir des autres, en trois étapes. Les données préparées sont utilisées.")

cible, tache, cible_valide = etape_cible(df)
colonnes = etape_explicatives(df, cible, tache)
resultats = etape_entrainement(df, cible, colonnes, tache, cible_valide)
if resultats is not None:
    # Le formulaire de prédiction utilise les données sur lesquelles le modèle a été entraîné
    if all(c in df.columns for c in resultats["colonnes"]):
        afficher_resultats(resultats, df)
    else:
        st.warning("Les colonnes du dernier modèle n'existent plus dans les données : entraînez-le à nouveau.",
                   icon=":material/warning:")
