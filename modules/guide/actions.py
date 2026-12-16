"""
Actions que le guide (ou l'IA) peut demander : la LISTE BLANCHE.

Ce module ne dépend PAS de Streamlit.

Le guide ne reçoit et n'exécute JAMAIS de code. Il demande une action sous la forme :
    {"nom": "appliquer_etape_preparation",
     "parametres": {"etape": {"action": "valeurs_manquantes", "colonne": "Âge", "methode": "mediane"}}}

valider_action vérifie TOUT avec Python avant exécution :
- le nom doit être dans ACTIONS_AUTORISEES (sinon : refus) ;
- les colonnes doivent exister, les options être valides pour le type de la colonne ;
- l'action est « essayée à blanc » avec les fonctions existantes de modules/
  (apercu_effet, creer_figure, calculer_kpi, appliquer_filtres...).
Elle renvoie une action « propre » (seulement les paramètres connus) ou lève ErreurAction.
L'exécution réelle (modifier la mémoire de l'application) est faite par vues/guide.py,
avec les MÊMES fonctions que les boutons des pages.
"""

import pandas as pd

from modules.graphiques import (
    AGREGATIONS, PERIODES, TRIS, TYPES_GRAPHIQUES, ErreurGraphique, creer_figure, definition_par_defaut,
    titre_automatique,
    types_compatibles,
)
from modules import correlations, graphiques_avances
from modules.filtres import appliquer_filtres, decrire_filtre, type_filtre, valeurs_possibles
from modules.guide.plan import PAGES, normaliser
from modules.kpi import calculer_kpi, calculs_possibles, libelle_par_defaut
from modules.ml import analyser_explicatives, avertissement_forcage, detecter_tache, probleme_cible, taches_possibles
from modules.preparation import (
    ACTIONS as ACTIONS_PREPARATION, CASSES, METHODES_ABERRANTES, ErreurPreparation, apercu_effet, decrire_etape,
    effet_nul, methodes_manquants_possibles, types_possibles,
)
from modules.types_colonnes import role_colonne


# La liste blanche. « parametres » est la description donnée à l'IA ;
# « modifie » = l'action change les données, le dashboard ou le modèle (sinon : simple navigation ou explication).
ACTIONS_AUTORISEES = {
    "aller_a_la_page": {
        "description": "Ouvrir une page de l'application.",
        "parametres": '{"page": "' + " | ".join(PAGES) + '"}',
        "modifie": False,
    },
    "choisir_exemple": {
        "description": "Charger un des fichiers d'exemple.",
        "parametres": '{"fichier": "nom exact d\'un fichier d\'exemple"}',
        "modifie": True,
    },
    "appliquer_etape_preparation": {
        "description": "Appliquer une étape de nettoyage (comme le bouton Appliquer de la page Préparation).",
        "parametres": '{"etape": {"action": "supprimer_doublons"} ou {"action": "valeurs_manquantes", "colonne": "...", '
                      '"methode": "supprimer|moyenne|mediane|plus_frequente|valeur", "valeur": "si methode=valeur"} ou '
                      '{"action": "harmoniser_texte", "colonne": "...", "casse": "plus_frequente|minuscules|majuscules|titre"} ou '
                      '{"action": "valeurs_aberrantes", "colonne": "...", "methode": "plafonner|supprimer"} ou '
                      '{"action": "changer_type", "colonne": "...", "nouveau_type": "nombre|entier|texte|date"} ou '
                      '{"action": "renommer", "colonne": "...", "nouveau_nom": "..."} ou '
                      '{"action": "supprimer_colonne", "colonne": "..."}}',
        "modifie": True,
    },
    "definir_graphique": {
        "description": "Créer un graphique et l'ajouter au dashboard.",
        "parametres": '{"definition": {"type": "' + "|".join(TYPES_GRAPHIQUES) + '", "x": "colonne", '
                      '"y": "colonne de nombres ou null", "agregation": "' + "|".join(AGREGATIONS) + '", '
                      '"couleur": "colonne ou null", "periode": "jour|mois|annee ou null", "titre": "facultatif"}} '
                      'ou, pour un graphique 3D / multi-variables : {"definition": {"type": "'
                      + "|".join(graphiques_avances.TYPES_AVANCES) + '", "x", "y", "z", "couleur", "taille", "temps": '
                      '"colonne ou null", "colonnes": ["colonnes"], "methode": "cases|interpolation", "finesse": 5-60}}',
        "modifie": True,
    },
    "ajouter_kpi": {
        "description": "Ajouter un indicateur chiffré au dashboard.",
        "parametres": '{"colonne": "colonne ou null (= nombre de lignes)", '
                      '"calcul": "somme|moyenne|mediane|min|max|nombre|distinct", "libelle": "facultatif"}',
        "modifie": True,
    },
    "definir_filtre": {
        "description": "Ajouter un filtre global au dashboard (remplace un filtre existant sur la même colonne).",
        "parametres": '{"filtre": {"colonne": "...", "type": "categories", "valeurs": [...]} ou '
                      '{"colonne": "...", "type": "plage", "min": nombre, "max": nombre} ou '
                      '{"colonne": "...", "type": "periode", "debut": "AAAA-MM-JJ", "fin": "AAAA-MM-JJ"}}',
        "modifie": True,
    },
    "construire_dashboard": {
        "description": "Construire un dashboard complet à partir d'une demande en une phrase.",
        "parametres": '{"titre": "...", "kpis": [paramètres de ajouter_kpi, 4 au maximum], '
                      '"graphiques": [définitions comme dans definir_graphique, 4 au maximum]}',
        "modifie": True,
    },
    "entrainer_modele": {
        "description": "Entraîner et comparer les modèles de Machine Learning.",
        "parametres": '{"cible": "colonne à prédire", "tache": "classification|regression (facultatif)", '
                      '"colonnes": ["facultatif : colonnes explicatives"]}',
        "modifie": True,
    },
    "analyser_correlations": {
        "description": "Ouvrir l'onglet Corrélations (page Visualisation) : force du lien entre les colonnes, "
                       "et classement des variables selon leur lien avec une cible.",
        "parametres": '{"cible": "colonne à expliquer, ou null", "methode": "pearson|spearman (facultatif)"}',
        "modifie": False,
    },
    "expliquer_terme": {
        "description": "Afficher un mini-cours sur un terme (R², IQR, médiane...), avec les chiffres réels.",
        "parametres": '{"terme": "le terme à expliquer"}',
        "modifie": False,
    },
}

MAX_ELEMENTS_DASHBOARD = 4  # par genre (KPI / graphiques) dans construire_dashboard


class ErreurAction(Exception):
    """Action refusée : le message est destiné directement à l'utilisateur."""


# ---------------------------------------------------------------------------
# Petits contrôles réutilisés
# ---------------------------------------------------------------------------

def exiger_donnees(df):
    if df is None:
        raise ErreurAction("Aucune donnée chargée : charge d'abord un fichier.")


def exiger_colonne(df: pd.DataFrame, colonne, nom_parametre: str = "colonne") -> str:
    if not isinstance(colonne, str) or colonne not in df.columns:
        raise ErreurAction(f"La colonne « {colonne} » ({nom_parametre}) n'existe pas dans les données.")
    return colonne


def exiger_choix(valeur, choix, nom_parametre: str):
    if valeur not in choix:
        raise ErreurAction(f"Valeur « {valeur} » impossible pour « {nom_parametre} ». "
                           f"Choix possibles : {', '.join(map(str, choix))}.")
    return valeur


def exiger_dict(valeur, nom_parametre: str) -> dict:
    if not isinstance(valeur, dict):
        raise ErreurAction(f"Le paramètre « {nom_parametre} » doit être un objet JSON.")
    return valeur


# ---------------------------------------------------------------------------
# Validation de chaque action
# ---------------------------------------------------------------------------

def valider_etape(df: pd.DataFrame, etape) -> dict:
    """Une étape de préparation : seulement les clés connues, options adaptées au type, effet réel."""
    etape = exiger_dict(etape, "etape")
    action = exiger_choix(etape.get("action"), list(ACTIONS_PREPARATION), "etape.action")
    propre = {"action": action}
    if action != "supprimer_doublons":
        colonne = propre["colonne"] = exiger_colonne(df, etape.get("colonne"))
        serie = df[colonne]
        if action == "valeurs_manquantes":
            propre["methode"] = exiger_choix(etape.get("methode"), methodes_manquants_possibles(serie), "methode")
            if propre["methode"] == "valeur":
                if etape.get("valeur") in (None, ""):
                    raise ErreurAction("La méthode « valeur » demande une valeur de remplacement.")
                propre["valeur"] = str(etape["valeur"])
        elif action == "harmoniser_texte":
            propre["casse"] = exiger_choix(etape.get("casse", "plus_frequente"), list(CASSES), "casse")
        elif action == "valeurs_aberrantes":
            methodes = [m for m in METHODES_ABERRANTES if m != "garder"]
            propre["methode"] = exiger_choix(etape.get("methode"), methodes, "methode")
        elif action == "changer_type":
            propre["nouveau_type"] = exiger_choix(etape.get("nouveau_type"), types_possibles(serie), "nouveau_type")
        elif action == "renommer":
            nom = str(etape.get("nouveau_nom") or "").strip()
            if not nom:
                raise ErreurAction("Le nouveau nom est vide.")
            propre["nouveau_nom"] = nom

    # Essai à blanc avec les fonctions de la page Préparation
    try:
        apercu = apercu_effet(df, propre)
    except (ErreurPreparation, ValueError, TypeError) as erreur:
        raise ErreurAction(f"Étape impossible : {erreur}")
    if effet_nul(apercu):
        raise ErreurAction("Cette étape ne changerait rien aux données : elle n'est pas appliquée.")
    return propre


def valider_definition(df: pd.DataFrame, definition) -> dict:
    """Une définition de graphique : colonnes existantes, type compatible, graphique réellement traçable."""
    definition = exiger_dict(definition, "definition")
    if definition.get("type") in graphiques_avances.TYPES_AVANCES:
        # Graphiques 3D et multi-variables : chaque champ est vérifié (colonne existante, bon rôle, sans doublon)
        try:
            propre = graphiques_avances.valider(df, definition)
        except ErreurGraphique as erreur:
            raise ErreurAction(f"Graphique refusé : {erreur}")
        figure, messages = creer_figure(df, propre)
        if figure is None:
            raise ErreurAction("Graphique impossible : " + " ".join(messages))
        return propre
    type_g = exiger_choix(definition.get("type"), list(TYPES_GRAPHIQUES), "type")
    propre = {"type": type_g}
    if type_g != "chaleur":
        propre["x"] = exiger_colonne(df, definition.get("x"), "x")
        propre["y"] = exiger_colonne(df, definition["y"], "y") if definition.get("y") else None
        if propre["y"] and role_colonne(df[propre["y"]]) != "nombre":
            raise ErreurAction(f"L'axe Y doit être une colonne de nombres : « {propre['y']} » n'en est pas une.")
        exiger_choix(type_g, types_compatibles(df, propre["x"], propre["y"]), "type (pour ces colonnes)")
        if definition.get("couleur"):
            propre["couleur"] = exiger_colonne(df, definition["couleur"], "couleur")
        if definition.get("agregation"):
            propre["agregation"] = exiger_choix(definition["agregation"], list(AGREGATIONS), "agregation")
        if definition.get("periode"):
            if role_colonne(df[propre["x"]]) != "date":
                raise ErreurAction("Le regroupement par période demande une colonne de dates en X.")
            propre["periode"] = exiger_choix(definition["periode"], list(PERIODES), "periode")
        if definition.get("tri"):
            propre["tri"] = exiger_choix(definition["tri"], list(TRIS), "tri")
    propre = definition_par_defaut(**propre)
    propre["titre"] = str(definition.get("titre") or "")[:100]

    # Essai à blanc avec la fonction qui dessine les graphiques
    figure, messages = creer_figure(df, propre)
    if figure is None:
        raise ErreurAction("Graphique impossible : " + " ".join(messages))
    return propre


def valider_kpi(df: pd.DataFrame, parametres: dict) -> dict:
    colonne = parametres.get("colonne")
    if colonne is not None:
        exiger_colonne(df, colonne)
    kpi = {"colonne": colonne, "calcul": exiger_choix(parametres.get("calcul"), calculs_possibles(df, colonne), "calcul")}
    kpi["libelle"] = str(parametres.get("libelle") or libelle_par_defaut(kpi))[:60]
    resultat = calculer_kpi(df, kpi)
    if resultat["valeur"] is None:
        raise ErreurAction(f"KPI impossible : {resultat['message']}")
    return kpi


def valider_filtre(df: pd.DataFrame, filtre) -> dict:
    filtre = exiger_dict(filtre, "filtre")
    colonne = exiger_colonne(df, filtre.get("colonne"))
    genre = exiger_choix(filtre.get("type"), [type_filtre(df[colonne])], "type de filtre")
    if genre == "categories":
        possibles = {str(v): v for v in valeurs_possibles(df[colonne])}  # l'IA envoie souvent des textes
        demandees = filtre.get("valeurs")
        if not isinstance(demandees, list) or not demandees:
            raise ErreurAction("Le filtre doit contenir une liste de valeurs à garder.")
        inconnues = [v for v in demandees if str(v) not in possibles]
        if inconnues:
            raise ErreurAction(f"Valeur(s) absente(s) de « {colonne} » : {', '.join(map(str, inconnues))}.")
        propre = {"colonne": colonne, "type": genre, "valeurs": [possibles[str(v)] for v in demandees]}
    elif genre == "plage":
        try:
            bas, haut = float(filtre["min"]), float(filtre["max"])
        except (KeyError, TypeError, ValueError):
            raise ErreurAction("Une plage demande deux nombres : « min » et « max ».")
        if bas > haut:
            raise ErreurAction("Le minimum de la plage est plus grand que le maximum.")
        propre = {"colonne": colonne, "type": genre, "min": bas, "max": haut}
    else:
        try:
            debut, fin = pd.Timestamp(filtre["debut"]), pd.Timestamp(filtre["fin"])
        except (KeyError, TypeError, ValueError):
            raise ErreurAction("Une période demande deux dates « debut » et « fin » (AAAA-MM-JJ).")
        if debut > fin:
            raise ErreurAction("La date de début est après la date de fin.")
        propre = {"colonne": colonne, "type": genre, "debut": debut.date().isoformat(), "fin": fin.date().isoformat()}

    if appliquer_filtres(df, [propre])[0].empty:
        raise ErreurAction("Ce filtre ne garderait aucune ligne : il n'est pas appliqué.")
    return propre


def valider_dashboard(df: pd.DataFrame, parametres: dict) -> dict:
    """Chaque élément est validé séparément : les éléments invalides sont écartés (avec la raison)."""
    kpis, graphiques, refus = [], [], []
    for kpi in (parametres.get("kpis") or [])[:MAX_ELEMENTS_DASHBOARD]:
        try:
            kpis.append(valider_kpi(df, exiger_dict(kpi, "kpi")))
        except ErreurAction as erreur:
            refus.append(f"KPI écarté : {erreur}")
    for definition in (parametres.get("graphiques") or [])[:MAX_ELEMENTS_DASHBOARD]:
        try:
            graphiques.append(valider_definition(df, definition))
        except ErreurAction as erreur:
            refus.append(f"Graphique écarté : {erreur}")
    if not kpis and not graphiques:
        raise ErreurAction("Aucun élément valide pour le dashboard. " + " ".join(refus))
    titre = str(parametres.get("titre") or "Mon dashboard")[:100]
    return {"titre": titre, "kpis": kpis, "graphiques": graphiques, "refus": refus}


def valider_modele(df: pd.DataFrame, parametres: dict) -> dict:
    cible = exiger_colonne(df, parametres.get("cible"), "cible")
    tache = parametres.get("tache") or detecter_tache(df[cible])[0]
    exiger_choix(tache, taches_possibles(df[cible]), "tache")
    # L'IA ne peut pas imposer un type contraire à la nature de la cible (ex. régression sur une cible 0/1)
    if avertissement_forcage(df[cible], tache):
        raise ErreurAction(f"Type « {tache} » refusé. {avertissement_forcage(df[cible], tache)}")
    probleme = probleme_cible(df[cible], tache)
    if probleme:
        raise ErreurAction(probleme)
    colonnes = parametres.get("colonnes")
    if colonnes:
        if not isinstance(colonnes, list):
            raise ErreurAction("« colonnes » doit être une liste.")
        colonnes = [exiger_colonne(df, c, "colonnes") for c in colonnes if c != cible]
    else:  # mêmes colonnes que celles cochées par défaut dans la page Machine Learning
        colonnes = [a["colonne"] for a in analyser_explicatives(df, cible) if a["inclure"]]
    if not colonnes:
        raise ErreurAction("Aucune colonne explicative utilisable.")
    fuites = [c for c in parametres.get("fuites_ecartees") or [] if c in df.columns]  # pour l'explication
    return {"cible": cible, "tache": tache, "colonnes": colonnes, "fuites_ecartees": fuites}


def valider_correlations(df: pd.DataFrame, parametres: dict) -> dict:
    """Cible facultative (colonne analysable : ni date, ni constante, ni identifiant) et mesure entre deux nombres."""
    if len(df) < correlations.MIN_LIGNES:
        raise ErreurAction(f"Seulement {len(df)} ligne(s) : il en faut au moins {correlations.MIN_LIGNES} pour "
                           "mesurer des corrélations.")
    gardees, exclues = correlations.colonnes_analysables(df)
    if len(gardees) < 2:
        raise ErreurAction("Il faut au moins deux colonnes analysables (nombres ou catégories).")
    cible = parametres.get("cible")
    if cible:
        cible = exiger_colonne(df, cible, "cible")
        if cible in exclues:
            raise ErreurAction(f"« {cible} » ne peut pas servir de cible : {exclues[cible]}.")
    methode = exiger_choix(parametres.get("methode") or "pearson", list(correlations.METHODES), "methode")
    return {"cible": cible or None, "methode": methode}


def valider_action(action, df: pd.DataFrame | None, exemples: list[str], termes: list[str]) -> dict:
    """
    Point d'entrée unique : renvoie {"nom", "parametres"} propres, ou lève ErreurAction.
    exemples : noms des fichiers d'exemple ; termes : termes du mini-cours.
    """
    if not isinstance(action, dict):
        raise ErreurAction("Action mal formée (un objet JSON est attendu).")
    nom = action.get("nom")
    if nom not in ACTIONS_AUTORISEES:
        raise ErreurAction(f"Action « {nom} » refusée : elle ne fait pas partie de la liste autorisée.")
    parametres = action.get("parametres") or {}
    if not isinstance(parametres, dict):
        raise ErreurAction("Les paramètres de l'action doivent être un objet JSON.")

    if nom == "aller_a_la_page":
        propres = {"page": exiger_choix(parametres.get("page"), list(PAGES), "page")}
    elif nom == "choisir_exemple":
        propres = {"fichier": exiger_choix(parametres.get("fichier"), exemples, "fichier")}
    elif nom == "expliquer_terme":
        demande = normaliser(parametres.get("terme") or "")
        terme = next((t for t in termes if normaliser(t) == demande), None)
        if terme is None:
            raise ErreurAction(f"Je n'ai pas de mini-cours sur « {parametres.get('terme')} ». "
                               f"Termes disponibles : {', '.join(termes)}.")
        propres = {"terme": terme}
    else:
        exiger_donnees(df)
        if nom == "appliquer_etape_preparation":
            propres = {"etape": valider_etape(df, parametres.get("etape"))}
        elif nom == "definir_graphique":
            propres = {"definition": valider_definition(df, parametres.get("definition"))}
        elif nom == "ajouter_kpi":
            propres = valider_kpi(df, parametres)
        elif nom == "definir_filtre":
            propres = {"filtre": valider_filtre(df, parametres.get("filtre"))}
        elif nom == "analyser_correlations":
            propres = valider_correlations(df, parametres)
        elif nom == "construire_dashboard":
            propres = valider_dashboard(df, parametres)
        else:  # entrainer_modele
            propres = valider_modele(df, parametres)
    return {"nom": nom, "parametres": propres}


def decrire_action(action: dict) -> str:
    """Phrase courte, pour les boutons de confirmation."""
    nom, p = action["nom"], action["parametres"]
    if nom == "aller_a_la_page":
        return f"Ouvrir la page {PAGES[p['page']]['titre']}"
    if nom == "choisir_exemple":
        return f"Charger « {p['fichier']} »"
    if nom == "appliquer_etape_preparation":
        return decrire_etape(p["etape"])
    if nom == "definir_graphique":
        return f"Ajouter le graphique « {p['definition']['titre'] or titre_automatique(p['definition'])} »"
    if nom == "ajouter_kpi":
        return f"Ajouter le KPI « {p['libelle']} »"
    if nom == "definir_filtre":
        return f"Filtrer le dashboard ({decrire_filtre(p['filtre'])})"
    if nom == "construire_dashboard":
        return f"Construire le dashboard « {p['titre']} » ({len(p['kpis'])} KPI, {len(p['graphiques'])} graphique(s))"
    if nom == "entrainer_modele":
        texte = f"Entraîner les modèles pour prédire « {p['cible']} »"
        if p.get("fuites_ecartees"):
            texte += " sans " + ", ".join(f"« {c} »" for c in p["fuites_ecartees"]) + " (fuite de données)"
        return texte
    if nom == "analyser_correlations":
        if p["cible"]:
            return f"Mesurer le lien de chaque colonne avec « {p['cible']} » (onglet Corrélations)"
        return "Afficher la matrice des corrélations"
    return f"Expliquer « {p['terme']} »"
