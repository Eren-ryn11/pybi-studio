"""
Mode Autopilote : l'application fait toute l'analyse elle-même, étape par étape, comme une vidéo.

Ce module ne dépend PAS de Streamlit.

1. objectif_depuis_but   : le but écrit par l'utilisateur -> un objectif (ou None si le but est trop vague)
2. construire_scenario   : la liste des étapes, par l'IA (réponse validée) ou par des règles Python
3. le lecteur            : position, lecture / pause, vitesse (de simples valeurs dans un dictionnaire)
4. resultat_etape        : ce que l'étape a produit, en phrases, avec les chiffres de pandas / scikit-learn

Une ÉTAPE du scénario est un dictionnaire :
    {"titre": "Supprimer les doublons",
     "page": "preparation",                         # la page affichée pendant l'étape
     "action": {"nom": "appliquer_etape_preparation", "parametres": {...}}   # liste blanche, ou None
     "explication": {"quoi": "...", "pourquoi": "...", "lecture": "..."},
     "terme": "Doublon",                            # mini-cours affiché avec l'étape (ou None)
     "micro": [...]}                                # la mise en scène : les gestes de l'étape (voir 2 ter)
L'action est exécutée par les MÊMES fonctions que les boutons des pages (vues/guide.py).

Une MICRO-ÉTAPE est un geste montré à l'écran par une flèche (assets/autopilote.js) :
    {"page": "preparation",                    # page où se trouve l'élément (None = menu, visible partout)
     "cible": {"genre": "liste", "libelle": "Colonne", "option": "Région"},   # comment la flèche le retrouve
     "type": "choisir",                         # regarder, cliquer, choisir ou saisir
     "valeur": "Région",                        # ce qui est choisi ou écrit (None pour regarder / cliquer)
     "bulle": "La colonne à corriger…",         # explication affichée automatiquement dans la bulle
     "geste": "Je choisis : Région",            # texte de la bulle au moment du clic (None pour regarder)
     "duree": 1.0,                              # multiplie la durée de base de la vitesse choisie
     "imposer": {"preparation.colonne": "Région"},  # EFFET RÉEL, fait par Python : valeurs des widgets
     "aller": None,                             # page ouverte par le clic (lien du menu)
     "action": False}                           # True : ce clic exécute l'action de l'étape (liste blanche)
"""

import re

import pandas as pd

from modules import correlations
from modules.guide import guidage, mode_scripte
from modules.guide.actions import ErreurAction, valider_action
from modules.guide.llm_groq import construire_messages
from modules.guide.mode_scripte import contient
from modules.guide.plan import (
    PAGES, TYPES_OBJECTIF, action_suggeree, colonnes_mentionnees, dashboard_pour_objectif, graphique_pour_objectif,
    nombre, proposer_objectifs, resumer_dataset, suggestion_preparation, valider_objectif,
)
from modules.graphiques import titre_automatique
from modules.ml import detecter_tache, modele_par_cle, probleme_cible
from modules.preparation import ErreurPreparation, appliquer_etape, decrire_etape
from modules.qualite import calculer_score, detecter_problemes
from modules.types_colonnes import role_colonne

# Durées en secondes selon la vitesse : un geste (viser, laisser lire, cliquer) et la fin d'une étape
# (le temps de lire le résultat). Assez longues en « lent » pour lire la bulle tranquillement.
VITESSES = ["lent", "normal", "rapide"]
DUREES_MICRO = {"lent": 7.0, "normal": 4.5, "rapide": 2.5}
DUREES_FIN = {"lent": 9.0, "normal": 6.0, "rapide": 3.0}
MAX_ETAPES_PREPARATION = 4      # au-delà, l'autopilote s'arrête de nettoyer (le reste peut se faire à la main)
MAX_ETAPES_IA = 10              # l'IA ne peut pas proposer un scénario plus long

# « Quels facteurs influencent X ? » : on cherche ce qui permet de PRÉDIRE X, puis les colonnes importantes
MOTS_FACTEURS = ["facteur", "influen", "explique", "pourquoi", "cause", "determin", "depend", "jouent sur"]

# Actions que l'IA peut mettre dans un scénario (charger un autre fichier ou filtrer n'en font pas partie)
ACTIONS_SCENARIO = {"aller_a_la_page", "appliquer_etape_preparation", "definir_graphique", "ajouter_kpi",
                    "construire_dashboard", "entrainer_modele", "analyser_correlations"}

# Page où l'on voit le résultat de chaque action (la même que celle qu'ouvre « Fais-le pour moi »)
PAGE_DE_L_ACTION = {"appliquer_etape_preparation": "preparation", "definir_graphique": "dashboard",
                    "ajouter_kpi": "dashboard", "construire_dashboard": "dashboard",
                    "entrainer_modele": "machine_learning", "analyser_correlations": "visualisation"}


# ---------------------------------------------------------------------------
# 1) Le but
# ---------------------------------------------------------------------------

def objectif_depuis_but(texte: str, df: pd.DataFrame) -> dict | None:
    """
    Transforme le but en objectif (même format que le guide). None = but trop vague :
    aucune colonne citée et aucun mot qui dit ce qu'on cherche (prédire, comparer, évolution...).
    """
    texte = (texte or "").strip()
    mentionnees = colonnes_mentionnees(texte, df)
    intention = contient(texte, MOTS_FACTEURS) or any(contient(texte, mots) for mots in mode_scripte.MOTS_BUT.values())
    if not mentionnees and not intention:
        return None
    # « Quels facteurs influencent la panne ? » : prédire la colonne citée, puis lire l'importance des autres
    if contient(texte, MOTS_FACTEURS):
        cible = next((c for c in mentionnees if role_colonne(df[c]) != "date"
                      and probleme_cible(df[c], detecter_tache(df[c])[0]) is None), None)
        if cible:
            return valider_objectif({"type": "prediction", "texte": texte, "colonnes": [cible], "cible": cible,
                                     "pourquoi": "Pour savoir ce qui influence une colonne, on cherche ce qui permet "
                                                 "de la prédire, puis quelles colonnes le modèle utilise le plus."}, df)
        if mentionnees:
            # La colonne citée ne peut pas être prédite (texte libre, identifiant...) : on ne prédit pas EN
            # SILENCE une autre colonne que l'utilisateur n'a pas demandée, on la décrit simplement
            probleme = probleme_cible(df[mentionnees[0]], detecter_tache(df[mentionnees[0]])[0])
            return valider_objectif({"type": "exploration", "texte": texte, "colonnes": mentionnees[:2], "cible": None,
                                     "pourquoi": probleme or ""}, df)
    objectif = mode_scripte.interpreter_but(texte, df)
    # Une « exploration » sans aucune colonne citée ne répond à rien de précis : on proposera plutôt des buts
    if objectif["type"] == "exploration" and not mentionnees:
        return None
    return objectif


def buts_proposes(df: pd.DataFrame) -> list[dict]:
    """But vague : trois objectifs adaptés au fichier (les mêmes que ceux du guide)."""
    return proposer_objectifs(df)


# ---------------------------------------------------------------------------
# 2) Le scénario par règles (sans IA)
# ---------------------------------------------------------------------------

def etape(titre: str, page: str, action: dict | None, quoi: str, pourquoi: str, lecture: str,
          terme: str | None = None, micro: list | None = None) -> dict:
    """micro : gestes de l'étape ; None = calculés à partir de l'action (voir micro_etapes_de)."""
    return {"titre": titre, "page": page, "action": action,
            "explication": {"quoi": quoi, "pourquoi": pourquoi, "lecture": lecture}, "terme": terme, "micro": micro}


def terme_du_probleme(action: str) -> str | None:
    return {"supprimer_doublons": "Doublon", "valeurs_manquantes": "Valeur manquante",
            "valeurs_aberrantes": "Valeur aberrante"}.get(action)


def etapes_preparation(df: pd.DataFrame, objectif: dict) -> tuple[list[dict], pd.DataFrame]:
    """
    Les corrections utiles, choisies une par une sur une copie simulée des données
    (chaque correction change ce qui reste à corriger). Renvoie (étapes, données simulées à la fin).
    """
    etapes, simulees = [], df
    for _ in range(MAX_ETAPES_PREPARATION):
        correction = suggestion_preparation(simulees, objectif)
        if correction is None:
            break
        try:
            apres = appliquer_etape(simulees, correction)
        except ErreurPreparation:
            break
        perdues = len(simulees) - len(apres)
        effet = f" ({perdues} ligne(s) retirée(s))" if perdues else ""
        etapes.append(etape(
            decrire_etape(correction), "preparation",
            {"nom": "appliquer_etape_preparation", "parametres": {"etape": correction}},
            quoi=f"Je corrige : {decrire_etape(correction)}{effet}.",
            pourquoi="Un problème de qualité fausse les moyennes, les graphiques et le modèle : on le corrige "
                     "AVANT d'analyser. L'étape est enregistrée dans l'historique et peut être annulée.",
            lecture="Regarde l'historique de la page Préparation : chaque ligne est une étape rejouable sur les "
                    "données originales, qui ne sont jamais modifiées.",
            terme=terme_du_probleme(correction["action"])))
        simulees = apres
    return etapes, simulees


def valider_etapes(etapes: list[dict], df: pd.DataFrame) -> list[dict]:
    """
    Même les actions des règles passent par la liste blanche (sur les données simulées au fil des corrections) :
    elle complète les paramètres (ex. titre du graphique) exactement comme pour « Fais-le pour moi ».
    Une action refusée devient une simple étape d'explication.
    """
    simulees = df
    for e in etapes:
        if e["action"] is None:
            continue
        try:
            e["action"] = valider_action(e["action"], simulees, [], mode_scripte.TERMES)
        except ErreurAction:
            e["action"] = None
            continue
        if e["action"]["nom"] == "appliquer_etape_preparation":
            simulees = appliquer_etape(simulees, e["action"]["parametres"]["etape"])
    return etapes


def scenario_regles(objectif: dict, df: pd.DataFrame) -> list[dict]:
    """Le scénario complet sans IA : données, qualité, nettoyage, graphique, puis ML ou dashboard, et bilan."""
    score = calculer_score(df, detecter_problemes(df))["score"]
    scenario = [
        etape("Découvrir les données", "donnees", None,
              quoi=f"Le fichier contient {len(df)} lignes et {df.shape[1]} colonnes.",
              pourquoi=f"Avant tout, on regarde ce qu'on a. Ton but : « {objectif['texte']} ».",
              lecture="Chaque ligne est une observation, chaque colonne une information. Le type détecté (nombre, "
                      "catégorie, date) décide des calculs possibles.",
              micro=[regarder("donnees", "Aperçu", "Les premières lignes du fichier, telles qu'elles ont été lues."),
                     regarder("donnees", "Types des colonnes", "Pour chaque colonne, le type détecté : il décide "
                              "des calculs et des graphiques possibles.")]),
        etape("Examiner la qualité", "qualite", None,
              quoi=f"Score de qualité : {score}/100.",
              pourquoi="Des cellules vides, des doublons ou des incohérences peuvent fausser toute la suite.",
              lecture="Le score combine complétude, unicité et cohérence. La liste « Problèmes détectés » va du "
                      "plus grave au moins grave.", terme="Score qualité",
              micro=[depuis_guidage(m) for m in guidage.etapes_qualite()]),
    ]
    corrections, simulees = etapes_preparation(df, objectif)
    scenario += corrections

    definition = graphique_pour_objectif(objectif, simulees)
    scenario.append(etape(
        "Visualiser", "dashboard", {"nom": "definir_graphique", "parametres": {"definition": definition}},
        quoi=f"Je crée le graphique « {titre_automatique(definition)} » et je l'ajoute au dashboard.",
        pourquoi="Un graphique bien choisi répond au but d'un coup d'œil : le type dépend des colonnes "
                 "(barres pour comparer, lignes pour une évolution, nuage pour un lien entre deux nombres).",
        lecture="Survole le graphique pour lire les valeurs exactes."))

    if objectif["type"] == "prediction":
        cible = objectif["cible"]
        scenario.append(etape(
            "Corrélations avec la cible", "visualisation",
            {"nom": "analyser_correlations", "parametres": {"cible": cible}},
            quoi=f"Je mesure le lien entre chaque colonne et « {cible} » (onglet « Corrélations »).",
            pourquoi="Avant d'entraîner un modèle, on repère les colonnes qui varient avec la cible, celles qui sont "
                     "redondantes entre elles, et une éventuelle fuite de données (lien presque parfait).",
            lecture="0,1 = lien faible, 0,3 = moyen, 0,6 = fort. Un lien n'est pas une cause.", terme="Corrélation"))
        action = action_suggeree("machine_learning", simulees, objectif, [])
        fuites = action["parametres"].get("fuites_ecartees") or []
        quoi = f"J'entraîne et je compare plusieurs modèles qui prédisent « {cible} »."
        if fuites:
            quoi += " J'écarte " + ", ".join(f"« {c} »" for c in fuites) + " : elle donne directement la réponse."
        scenario.append(etape(
            "Entraîner les modèles", "machine_learning", action, quoi=quoi,
            pourquoi="Si un modèle arrive à prédire la cible sur des lignes qu'il n'a jamais vues, c'est que les "
                     "autres colonnes contiennent de l'information sur elle.",
            lecture="Le verdict compare le meilleur modèle à la référence naïve (qui ne regarde rien). Seul le "
                    "score sur des données jamais vues compte.", terme="Validation croisée"))
        scenario.append(etape(
            "Facteurs les plus importants", "machine_learning", None,
            quoi="Je regarde quelles colonnes le meilleur modèle utilise le plus (onglet « Importance des variables »).",
            pourquoi="C'est la réponse à « qu'est-ce qui influence » : les colonnes dont le mélange fait chuter le "
                     "score sont celles dont le modèle a besoin.",
            lecture="Importance n'est pas causalité : une colonne importante aide à prédire, sans forcément être "
                    "la cause.", terme="Importance par permutation",
            micro=[geste("machine_learning", "onglet", "Importance des variables", "cliquer", "Cet onglet classe les "
                         "colonnes selon ce qu'elles apportent au meilleur modèle.", {"ml.onglet": "Importance des variables"}),
                   regarder("machine_learning", "Importance des variables", "Plus la barre est longue, plus le score "
                            "chute quand on mélange cette colonne : le modèle en a besoin.", genre="onglet")]))
    else:
        parametres = dashboard_pour_objectif(objectif, simulees, [{"genre": "graphique", "definition": definition}])
        if parametres["kpis"] or parametres["graphiques"]:
            scenario.append(etape(
                "Construire le dashboard", "dashboard", {"nom": "construire_dashboard", "parametres": parametres},
                quoi=f"J'ajoute {len(parametres['kpis'])} indicateur(s) et {len(parametres['graphiques'])} "
                     "graphique(s) au dashboard.",
                pourquoi="Le dashboard rassemble les résultats sur une seule page, prête à présenter ou à exporter.",
                lecture="Les KPI en haut résument la situation ; les filtres globaux s'appliquent à tout.", terme="KPI"))

    scenario.append(etape(
        "Bilan", "machine_learning" if objectif["type"] == "prediction" else "dashboard", None,
        quoi="Voici ce que l'autopilote a fait, et ce que l'on peut en conclure.",
        pourquoi="Tu peux revenir sur n'importe quelle étape avec la barre de lecture.",
        lecture="« Adopter ce résultat » garde tout ; « Annuler tout » remet l'application comme avant.", micro=[]))
    return valider_etapes(scenario, df)


# ---------------------------------------------------------------------------
# 2 bis) Le scénario proposé par l'IA, puis VALIDÉ par Python
# ---------------------------------------------------------------------------

TACHE_IA = ("autopilote : construis le scénario d'analyse qui répond au but, avec 3 à 8 actions de la liste "
            "autorisée. Réponds avec {\"message\": \"...\", \"objectif\": {\"type\": \"" + "|".join(TYPES_OBJECTIF)
            + "\", \"colonnes\": [...], \"cible\": \"colonne ou null\", \"texte\": \"...\"}, \"scenario\": "
            "[{\"titre\": \"...\", \"action\": {\"nom\": \"...\", \"parametres\": {...}}, \"pourquoi\": \"...\", "
            "\"lecture\": \"comment lire le résultat\"}]}. Aucun chiffre dans les textes : l'application calcule "
            "elle-même les chiffres.")


def sans_chiffres(texte) -> str:
    """
    Les chiffres viennent de pandas, jamais de l'IA : on retire toute phrase de l'IA qui contient un chiffre
    (elle pourrait être inventée). Le texte est aussi raccourci.
    """
    phrases = re.split(r"(?<=[.!?])\s+", str(texte or "")[:400])
    return " ".join(p for p in phrases if not re.search(r"\d", p)).strip()


def contexte_ia(but: str, df: pd.DataFrame) -> dict:
    """Ce qui est envoyé : le but et le résumé du fichier (noms, types, statistiques), jamais ses lignes."""
    return {"but": but[:300], "dataset": resumer_dataset(df)}


def valider_scenario_ia(reponse: dict, but: str, df: pd.DataFrame) -> tuple[dict | None, list[dict], list[str]]:
    """
    Vérifie chaque action proposée par l'IA avec la liste blanche, sur une copie SIMULÉE des données
    (une correction change les colonnes suivantes). Renvoie (objectif, étapes valides, refus en phrases).
    Les étapes « Découvrir », « Qualité » et « Bilan » sont toujours celles des règles (chiffres pandas).
    """
    objectif = valider_objectif(reponse.get("objectif"), df) or objectif_depuis_but(but, df)
    if objectif is None:
        return None, [], ["L'IA n'a pas donné d'objectif utilisable."]
    regles = scenario_regles(objectif, df)
    etapes, refus, simulees = regles[:2], [], df
    for proposition in (reponse.get("scenario") or [])[:MAX_ETAPES_IA]:
        if not isinstance(proposition, dict) or not isinstance(proposition.get("action"), dict):
            continue
        try:
            if proposition["action"].get("nom") not in ACTIONS_SCENARIO:
                raise ErreurAction(f"action « {proposition['action'].get('nom')} » non prévue dans un scénario")
            action = valider_action(proposition["action"], simulees, [], mode_scripte.TERMES)
        except ErreurAction as erreur:
            refus.append(f"Étape « {sans_chiffres(proposition.get('titre')) or '?'} » refusée : {erreur}")
            continue
        if action["nom"] == "appliquer_etape_preparation":
            simulees = appliquer_etape(simulees, action["parametres"]["etape"])
        page = action["parametres"]["page"] if action["nom"] == "aller_a_la_page" else PAGE_DE_L_ACTION[action["nom"]]
        titre = sans_chiffres(proposition.get("titre")) or PAGES[page]["titre"]
        etapes.append(etape(titre, page, None if action["nom"] == "aller_a_la_page" else action,
                            quoi=f"{titre}.", pourquoi=sans_chiffres(proposition.get("pourquoi")),
                            lecture=sans_chiffres(proposition.get("lecture"))))
    if len(etapes) == 2:  # aucune action valide : le scénario par règles prend le relais
        return objectif, [], refus + ["Aucune étape de l'IA n'était utilisable."]
    return objectif, etapes + [regles[-1]], refus


def construire_scenario(but: str, df: pd.DataFrame, llm=None, objectif: dict | None = None) -> dict:
    """
    Le scénario à jouer : {"objectif", "etapes", "source" ("ia" ou "regles"), "messages"}.
    Avec une IA : sa proposition est validée ; si elle échoue (réseau, JSON, actions refusées), on passe
    aux règles. Sans IA, ou si l'objectif est déjà connu (but proposé choisi par l'utilisateur) : règles.
    Renvoie objectif None si le but est trop vague (il faut alors proposer des buts).
    """
    messages = []
    if objectif is None and llm is not None:
        try:
            reponse = llm(construire_messages(TACHE_IA, contexte_ia(but, df), []))
            objectif_ia, etapes, refus = valider_scenario_ia(reponse, but, df)
            messages += refus
            if etapes:
                return {"objectif": objectif_ia, "etapes": avec_micro_etapes(etapes), "source": "ia",
                        "messages": messages}
        except Exception as erreur:  # IA indisponible ou réponse inattendue : l'autopilote continue sans elle
            messages.append(f"IA indisponible ({erreur}) : scénario construit par les règles.")
    objectif = objectif or objectif_depuis_but(but, df)
    if objectif is None:
        return {"objectif": None, "etapes": [], "source": "regles", "messages": messages}
    if objectif["type"] != "prediction" and (contient(but, MOTS_FACTEURS) or contient(but, mode_scripte.MOTS_BUT["prediction"])):
        messages.append("Je n'ai pas trouvé de colonne à prédire évidente dans ton but : je fais une analyse "
                        f"descriptive (« {TYPES_OBJECTIF[objectif['type']]} »). {objectif.get('pourquoi') or ''}".strip())
    return {"objectif": objectif, "etapes": avec_micro_etapes(scenario_regles(objectif, df)), "source": "regles",
            "messages": messages}


# ---------------------------------------------------------------------------
# 2 ter) Les micro-étapes : la mise en scène de chaque étape
# ---------------------------------------------------------------------------
# Elles réutilisent les micro-étapes de « Montre-moi » (modules/guide/guidage.py) : mêmes cibles, mêmes
# explications. On y ajoute ce que l'autopilote FAIT lui-même : le geste montré et son effet réel.

TYPES_DE_GESTE = {"liste": "choisir", "choix": "choisir", "texte": "saisir", "bouton": "cliquer",
                  "onglet": "cliquer", "page": "cliquer", "titre": "regarder", "deroulant": "regarder"}
PREFIXE_ONGLETS = {"visualisation": "visualisation", "machine_learning": "ml"}  # page -> nom des onglets imposés


def geste(page, genre: str, libelle: str, type_geste: str, bulle: str, imposer: dict | None = None,
          valeur=None, aller: str | None = None, action: bool = False, duree: float = 1.0, **precisions) -> dict:
    """Une micro-étape. Le texte du geste (« Je choisis : X ») est écrit ici une fois pour toutes."""
    textes = {"choisir": f"Je choisis : {valeur}", "saisir": f"J'écris : {valeur}", "cliquer": f"Je clique sur « {libelle} »",
              "regarder": None}
    texte_geste = textes[type_geste]
    if precisions.get("retirer"):
        texte_geste = f"Je retire : {precisions['retirer']}"
    elif type_geste == "choisir" and valeur is None:
        texte_geste = "Je garde les valeurs proposées"
    return {"page": page, "cible": {"genre": genre, "libelle": libelle, **precisions}, "type": type_geste,
            "valeur": valeur, "bulle": bulle, "geste": texte_geste, "duree": duree, "imposer": imposer or {},
            "aller": aller, "action": action}


def regarder(page, libelle: str, bulle: str, genre: str = "titre") -> dict:
    return geste(page, genre, libelle, "regarder", bulle)


def valeurs_a_imposer(reussite: dict) -> dict:
    """
    Ce que Python règle pour que l'écran montre le choix : la condition de réussite de « Montre-moi »
    dit déjà quelle valeur doit prendre quel widget. Les graphiques et KPI y sont décrits par un
    dictionnaire (x, y, type...) : chaque champ devient un widget (« visualisation.x », « kpi.calcul »...).
    """
    if reussite["genre"] != "widget":
        return {}
    nom, valeur = reussite["nom"], reussite["valeur"]
    if nom in ("visualisation.graphique", "visualisation.kpi"):
        prefixe = "visualisation" if nom == "visualisation.graphique" else "kpi"
        return {f"{prefixe}.{champ}": v for champ, v in valeur.items()}
    return {nom: valeur}


def depuis_guidage(m: dict, duree: float = 1.0) -> dict:
    """Une micro-étape de « Montre-moi » (l'utilisateur agit) -> un geste de l'autopilote (il agit lui-même)."""
    cible = dict(m["cible"])
    genre, type_geste = cible.pop("genre"), TYPES_DE_GESTE[m["cible"]["genre"]]
    libelle = cible.pop("libelle")
    imposer = valeurs_a_imposer(m["reussite"])
    if genre == "onglet" and m["page"] in PREFIXE_ONGLETS:
        imposer = {f"{PREFIXE_ONGLETS[m['page']]}.onglet": libelle}
    elif genre == "onglet":
        type_geste = "regarder"  # onglet que Python ne sait pas ouvrir : on le montre seulement
    valeur = None
    if type_geste in ("choisir", "saisir") and not cible.get("retirer"):
        valeur = cible.get("option") or next(iter(imposer.values()), None)
        if isinstance(valeur, list):  # liste à choix multiples gardée telle quelle
            valeur = None
    aller = m["reussite"]["page"] if m["reussite"]["genre"] == "page" else None
    return geste(m["page"], genre, libelle, type_geste, m["explication"], imposer, valeur, aller,
                 duree=0.8 if type_geste == "cliquer" else duree, **cible)


def micro_etapes_de(etape_scenario: dict) -> list[dict]:
    """Les gestes d'une étape qui a une action. Le dernier clic qui « produit » quelque chose exécute l'action."""
    action = etape_scenario["action"]
    if action is None:
        page = etape_scenario["page"]
        if page in ("qualite", "dashboard"):  # étape « aller à la page » proposée par l'IA
            return [depuis_guidage(m) for m in guidage.micro_etapes({"nom": "aller_a_la_page", "parametres": {"page": page}})]
        return []
    nom, p = action["nom"], action["parametres"]
    if nom == "construire_dashboard":
        # Un seul élément est montré geste par geste ; le clic final ajoute TOUS les éléments prévus
        if p["kpis"]:
            montres, total = guidage.etapes_kpi(p["kpis"][0]), len(p["kpis"]) + len(p["graphiques"])
        else:
            montres, total = guidage.etapes_graphique(p["graphiques"][0]), len(p["graphiques"])
        liste = [depuis_guidage(m) for m in montres]
        if total > 1:
            liste[-1]["bulle"] = (f"J'ajoute cet élément au dashboard, puis les {total - 1} autre(s) prévu(s) de la même "
                                  "façon : je ne te montre le geste qu'une fois.")
    else:
        liste = [depuis_guidage(m) for m in guidage.micro_etapes(action)]
    # Le clic qui exécute l'action : le dernier dont la réussite est un événement (Appliquer, Ajouter, Entraîner)
    evenements = [i for i, m in enumerate(guidage.micro_etapes(action) if nom != "construire_dashboard" else montres)
                  if m["reussite"]["genre"] == "evenement"]
    if evenements:
        liste[evenements[-1]]["action"] = True
        liste = liste[:evenements[-1] + 1]  # après l'action : seulement l'ouverture de la page du résultat
    elif nom == "analyser_correlations":
        # Pas de bouton : c'est le dernier choix (la cible, ou l'onglet) qui affiche le résultat ; on le lit ensuite
        liste[max(i for i, m in enumerate(liste) if m["type"] != "regarder")]["action"] = True
    # Fin : ouvrir la page où l'on voit le résultat (ex. le dashboard après « Ajouter au dashboard »)
    page_resultat = etape_scenario["page"]
    if liste and liste[-1]["page"] not in (None, page_resultat):
        liste.append(depuis_guidage(guidage.etape_ouvrir_page(page_resultat)))
    return liste


def avec_micro_etapes(etapes: list[dict]) -> list[dict]:
    """Ajoute les gestes aux étapes qui n'en ont pas encore. Une erreur = pas de gestes (l'étape se joue quand même)."""
    for e in etapes:
        if e.get("micro") is None:
            try:
                e["micro"] = micro_etapes_de(e)
            except (KeyError, TypeError, ValueError, IndexError):
                e["micro"] = []
    return etapes


# ---------------------------------------------------------------------------
# 3) Le lecteur (un simple dictionnaire dans la mémoire de la session)
# ---------------------------------------------------------------------------
# Une étape se joue geste par geste : micro = 0, 1, ... len(gestes). Quand micro == len(gestes), c'est
# la FIN de l'étape (résultat affiché, question de compréhension). Les effets des gestes sont notés dans
# « a_faire » et appliqués par l'interface au début de la relance suivante (vues/autopilote.py).

def nouvel_autopilote(but: str, scenario: dict) -> dict:
    """
    position : étape affichée ; micro : geste en cours ; etats[i] : instantané APRÈS l'étape i ;
    lecture : True = les gestes s'enchaînent seuls ; ecoule / debut : temps passé sur le geste en cours ;
    rejeu : augmente à chaque (re)départ d'une étape, pour que la flèche reparte de zéro.
    """
    auto = {"but": but, "objectif": scenario["objectif"], "etapes": scenario["etapes"], "source": scenario["source"],
            "messages": scenario["messages"], "etats": {}, "lecture": True, "vitesse": "normal", "questions": True,
            "rejeu": 0}
    commencer_etape(auto, 0)
    return auto


def commencer_etape(auto: dict, position: int):
    """(Re)démarre une étape à son DÉBUT : l'interface rechargera l'état d'avant l'étape, puis rejouera les gestes."""
    if auto.get("question"):
        auto["lecture"] = True  # la pause venait de la question de fin d'étape : on la quitte avec l'étape
    auto["position"] = max(0, min(position, len(auto["etapes"]) - 1))
    auto.update(micro=0, ecoule=0.0, debut=None, question=None, question_posee=False, avis=None, action_faite=False,
                a_faire=["debut"])
    auto["rejeu"] += 1


def aller_a(auto: dict, position: int):
    commencer_etape(auto, position)


def gestes(auto: dict) -> list[dict]:
    return auto["etapes"][auto["position"]]["micro"]


def en_fin_d_etape(auto: dict) -> bool:
    return auto["micro"] >= len(gestes(auto))


def derniere(auto: dict) -> bool:
    return auto["position"] == len(auto["etapes"]) - 1


def duree_actuelle(auto: dict) -> float:
    """Durée du geste en cours (ou de la fin d'étape), selon la vitesse."""
    if en_fin_d_etape(auto):
        return DUREES_FIN[auto["vitesse"]]
    return DUREES_MICRO[auto["vitesse"]] * gestes(auto)[auto["micro"]]["duree"]


def temps_ecoule(auto: dict, maintenant: float) -> float:
    return auto["ecoule"] + (maintenant - auto["debut"] if auto["debut"] else 0.0)


def temps_restant(auto: dict, maintenant: float) -> float:
    return duree_actuelle(auto) - temps_ecoule(auto, maintenant)


def avancer(auto: dict) -> str:
    """
    Le temps du geste est écoulé : son effet est noté (appliqué par l'interface), on passe au suivant.
    Renvoie « geste » ou, si l'on était déjà à la fin de l'étape, « fin_etape ».
    """
    if en_fin_d_etape(auto):
        return "fin_etape"
    auto["a_faire"].append(("geste", auto["micro"]))
    auto["micro"] += 1
    auto["ecoule"], auto["debut"] = 0.0, None
    return "geste"


def etape_suivante(auto: dict) -> bool:
    """Passe à l'étape suivante. À la dernière, la lecture s'arrête (Adopter / Annuler). Renvoie False si fini."""
    if derniere(auto):
        auto["lecture"], auto["debut"] = False, None
        return False
    commencer_etape(auto, auto["position"] + 1)
    return True


def mettre_en_pause(auto: dict, maintenant: float):
    """Fige le geste en cours : le temps déjà passé est gardé, la reprise continue de là."""
    if auto["lecture"] and auto["debut"]:
        auto["ecoule"] += maintenant - auto["debut"]
    auto["lecture"], auto["debut"] = False, None


def reprendre(auto: dict, maintenant: float):
    if derniere(auto) and en_fin_d_etape(auto) and auto["action_faite"]:  # tout est fini : on repart du début
        commencer_etape(auto, 0)
    auto["lecture"], auto["debut"] = True, maintenant


def config_fleche(auto: dict, maintenant: float, exclure: str) -> dict | None:
    """
    Ce que le navigateur doit montrer (assets/autopilote.js), ou None (pas de flèche).
    « cle » change à chaque geste et à chaque rejeu : la flèche repart alors de zéro. « ecoule » dit où en est
    le geste : après une relance de Streamlit, l'animation reprend au bon moment au lieu de recommencer.
    """
    if en_fin_d_etape(auto) or auto["question"]:
        return None
    m = gestes(auto)[auto["micro"]]
    return {"cle": f"{auto['rejeu']}-{auto['position']}-{auto['micro']}", "cible": m["cible"], "type": m["type"],
            "bulle": m["bulle"], "geste": m["geste"], "duree": duree_actuelle(auto),
            "ecoule": round(temps_ecoule(auto, maintenant), 2), "pause": not auto["lecture"], "exclure": exclure}


# ---------------------------------------------------------------------------
# 4) Ce que l'étape a produit (chiffres de pandas et de scikit-learn)
# ---------------------------------------------------------------------------

def resultat_etape(etape_jouee: dict, df_avant: pd.DataFrame, df_apres: pd.DataFrame, dashboard: dict,
                   resultats_ml: dict | None, erreur: str | None) -> str:
    """Une ou deux phrases sur le résultat réel de l'étape."""
    if erreur:
        return f"Cette étape n'a pas pu être faite : {erreur} L'autopilote continue avec la suite."
    action = etape_jouee["action"]
    nom = action["nom"] if action else None
    if nom == "appliquer_etape_preparation":
        vides_avant, vides_apres = int(df_avant.isna().sum().sum()), int(df_apres.isna().sum().sum())
        return (f"Résultat : {len(df_avant)} → {len(df_apres)} lignes, {vides_avant} → {vides_apres} cellules vides "
                f"dans tout le fichier.")
    if nom in ("definir_graphique", "ajouter_kpi", "construire_dashboard"):
        elements = dashboard["elements"]
        kpis = sum(e["genre"] == "kpi" for e in elements)
        return f"Résultat : le dashboard contient {kpis} KPI et {len(elements) - kpis} graphique(s)."
    if nom == "entrainer_modele" and resultats_ml:
        meilleur = modele_par_cle(resultats_ml, resultats_ml["meilleur"])
        return f"Verdict : {resultats_ml['verdict']['niveau']}. {resultats_ml['verdict']['explication']} " \
               f"({len(resultats_ml['modeles']) - 1} modèles comparés, le meilleur est « {meilleur['nom']} ».)"
    if etape_jouee["titre"] == "Facteurs les plus importants" and resultats_ml:
        importances = resultats_ml["importances"]
        utiles = importances[importances["Importance"] > 0].head(3)
        if utiles.empty:
            return "Aucune colonne n'aide vraiment le modèle : il ne fait pas mieux que deviner."
        return "Les colonnes qui comptent le plus pour le modèle : " + ", ".join(
            f"« {ligne.Colonne} » (baisse du score de {nombre(ligne.Importance)} quand on la mélange)"
            for ligne in utiles.itertuples()) + "."
    if nom == "analyser_correlations":
        cible = action["parametres"]["cible"]
        if not cible:
            return "Résultat : la matrice des corrélations est affichée."
        gardees, _ = correlations.colonnes_analysables(df_apres)
        classement = correlations.lien_avec_cible(correlations.analyser(df_apres, gardees[:correlations.MAX_COLONNES],
                                                                        cible, action["parametres"]["methode"]))
        meilleures = classement.dropna(subset=["Force du lien"]).head(3)
        return f"Les colonnes les plus liées à « {cible} » : " + ", ".join(
            f"« {l['Variable']} » ({l['Mesure']} = {nombre(l['Force du lien'])}, lien {l['Niveau']})"
            for l in meilleures.to_dict("records")) + "."
    if etape_jouee["page"] == "qualite":
        problemes = detecter_problemes(df_apres)
        if not problemes:
            return "Aucun problème détecté."
        return "Problèmes principaux : " + " ; ".join(f"{p['type']} ({p['colonne']})" for p in problemes[:3]) + "."
    return ""


def bilan(auto: dict, df: pd.DataFrame, historique_depart: int, historique: list, dashboard: dict,
          resultats_ml: dict | None) -> str:
    """Résumé final, calculé sur l'état réel (pas de chiffre venant de l'IA)."""
    lignes = [f"- **But** : {auto['objectif']['texte']}",
              f"- **Nettoyage** : {len(historique) - historique_depart} correction(s) ; il reste {len(df)} lignes."]
    lignes.append(f"- **Dashboard** : {len(dashboard['elements'])} élément(s).")
    if resultats_ml:
        lignes.append(f"- **Modèle** : verdict « {resultats_ml['verdict']['niveau']} » pour prédire "
                      f"« {resultats_ml['cible']} ».")
    return "\n".join(lignes)
