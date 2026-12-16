"""
« Montre-moi » : guidage pas à pas avec des flèches.

Ce module ne dépend PAS de Streamlit.

Une action du guide (format liste blanche, ex. appliquer_etape_preparation) est découpée en
MICRO-ÉTAPES. Une micro-étape est un simple dictionnaire :

    {"page": "preparation",                                  # page où se trouve l'élément (None = partout)
     "cible": {"genre": "liste", "libelle": "Opération",     # comment la flèche retrouve l'élément
               "option": "Valeurs manquantes"},              #   option à désigner dans la liste ouverte
     "explication": "Choisit le type de correction…",       # bulle affichée au survol de la flèche
     "consigne": "Dans la liste **Opération**, choisis « Valeurs manquantes ».",  # plan B : instruction écrite
     "reussite": {"genre": "widget", "nom": "preparation.operation",              # condition de réussite
                  "valeur": "Valeurs manquantes"}}

Genres de cible (le script assets/guidage.js sait les retrouver par leur texte visible) :
    page (lien du menu), onglet, deroulant (st.expander), liste (selectbox / multiselect),
    choix (bouton radio), texte (champ de saisie), bouton, titre (texte à lire).

Genres de réussite. Tous sont vérifiés par PYTHON (changement d'état), sauf « ecran » :
    widget    : la page a déclaré cette valeur pour ce widget (vues/commun.noter_widget)
    evenement : au moins N événements de ce type dans le journal depuis le début du guidage
    page      : la page ouverte est celle-ci
    lu        : l'utilisateur a cliqué « C'est vu, suivant » dans le guide (élément à lire)
    ecran     : visible seulement dans le navigateur (onglet ouvert, panneau déplié) : la flèche passe
                à la suite toute seule, et Python la considère faite dès qu'une étape suivante l'est.
"""

import re

from modules import graphiques_avances
from modules.graphiques import AGREGATIONS, PERIODES, TYPES_AGREGES, TYPES_GRAPHIQUES
from modules.guide.evenements import depuis
from modules.guide.plan import ETAPES, OPERATIONS_PREPARATION, PAGES
from modules.kpi import CALCULS
from modules.preparation import CASSES, METHODES_ABERRANTES, METHODES_MANQUANTS, TYPES


# Libellés de l'interface que le guide peut citer (ils s'affichent en bleu néon dans la conversation).
# Ils doivent rester identiques à ceux des pages : tests/verifier_guidage.py le vérifie.
ELEMENTS_INTERFACE = (
    # Données
    "Utiliser un exemple", "Importer un fichier", "Dataset d'exemple", "Charger cet exemple",
    # Qualité
    "Score de qualité", "Comment le score est-il calculé ?", "Problèmes détectés",
    # Préparation
    "Nouvelle action", "Opération", "Colonne", "Que faire des cellules vides ?", "Que faire des valeurs aberrantes ?",
    "Écriture à appliquer", "Nouveau type", "Nouveau nom", "Aperçu de l'effet", "Appliquer",
    # Visualisation
    "Graphique", "Indicateur (KPI)", "Famille de graphiques", "Axe X", "Axe Y (valeur)", "Type de graphique", "Calcul",
    "Regrouper les dates par", "Ajouter au dashboard", "Colonne du KPI", "Calcul du KPI", "Ajouter le KPI au dashboard",
    "Corrélations", "Variable cible (facultatif)", "Force du lien avec la cible",
    # Dashboard
    "Filtres globaux",
    # Machine Learning
    "Colonne à prédire", "Colonnes explicatives", "Entraîner les modèles",
    # Boutons du guide
    "Montre-moi", "Remontre-moi cette étape", "Fais-le pour moi", "Étape suivante", "Arrêter le guidage",
    "Passer cette indication", "C'est vu, suivant", "Revenir à l'étape en cours",
)

# Ce que fait chaque opération de la page Préparation (bulle de la liste « Opération »)
BUTS_OPERATIONS = {
    "supprimer_doublons": "retire les lignes recopiées deux fois, qui compteraient double dans les totaux",
    "valeurs_manquantes": "décide quoi faire des cellules vides : les remplir ou retirer les lignes",
    "harmoniser_texte": "écrit de la même façon les valeurs identiques (« paris », « Paris ») pour en faire un seul groupe",
    "valeurs_aberrantes": "traite les valeurs extrêmes qui écrasent les moyennes et les graphiques",
    "changer_type": "dit à l'application comment lire la colonne (nombre, date…) pour pouvoir calculer avec",
    "renommer": "donne un nom plus clair à la colonne",
    "supprimer_colonne": "retire une colonne inutile (vide, constante ou hors sujet)",
}

# Le paramètre de chaque opération : (libellé du bouton radio, champ de l'étape, textes des choix)
CHOIX_PREPARATION = {
    "valeurs_manquantes": ("Que faire des cellules vides ?", "methode", METHODES_MANQUANTS),
    "valeurs_aberrantes": ("Que faire des valeurs aberrantes ?", "methode", METHODES_ABERRANTES),
    "harmoniser_texte": ("Écriture à appliquer", "casse", CASSES),
    "changer_type": ("Nouveau type", "nouveau_type", TYPES),
}

SANS_Y = "(aucune : compter les lignes)"  # texte affiché par la liste « Axe Y (valeur) » pour « aucune colonne »
TOUTES_LES_LIGNES = "(toutes les lignes)"  # idem pour « Colonne du KPI »


# ---------------------------------------------------------------------------
# Construction des micro-étapes
# ---------------------------------------------------------------------------

def micro(page, genre: str, libelle: str, explication: str, consigne: str, reussite: dict, **precisions) -> dict:
    return {"page": page, "cible": {"genre": genre, "libelle": libelle, **precisions},
            "explication": explication, "consigne": consigne, "reussite": reussite}


def widget(nom: str, valeur) -> dict:
    return {"genre": "widget", "nom": nom, "valeur": valeur}


def evenement(type_evenement: str, nombre: int = 1) -> dict:
    return {"genre": "evenement", "type": type_evenement, "nombre": nombre}


ECRAN = {"genre": "ecran"}
LU = {"genre": "lu"}


def etapes_exemple(fichier: str) -> list[dict]:
    return [
        micro("donnees", "onglet", "Utiliser un exemple", "Les fichiers d'exemple fournis avec l'application sont ici.",
              "Ouvre l'onglet **Utiliser un exemple**.", ECRAN),
        micro("donnees", "liste", "Dataset d'exemple", "Choisis le fichier à analyser : chaque exemple est un vrai jeu "
              "de données, avec ses défauts.", f"Dans **Dataset d'exemple**, choisis « {fichier} ».",
              widget("donnees.exemple", fichier), option=fichier),
        micro("donnees", "bouton", "Charger cet exemple", "Lit le fichier : il devient le dataset utilisé par toutes "
              "les pages.", "Clique sur **Charger cet exemple**.", evenement("donnees_chargees")),
    ]


def etapes_qualite() -> list[dict]:
    return [
        micro("qualite", "titre", "Score de qualité", "Une note sur 100 qui résume l'état du fichier : cellules "
              "remplies, lignes uniques, contenu cohérent.", "Regarde le **Score de qualité** en haut de la page.", LU),
        micro("qualite", "deroulant", "Comment le score est-il calculé ?", "Ouvre ce panneau pour voir comment la "
              "note est calculée.", "Ouvre **Comment le score est-il calculé ?**.", ECRAN),
        micro("qualite", "titre", "Problèmes détectés", "La liste des défauts, du plus grave au moins grave : ce sont "
              "eux que l'on corrigera à l'étape « Préparer les données ».",
              "Descends jusqu'à **Problèmes détectés** et lis-les.", LU),
    ]


def etapes_preparation(etape: dict) -> list[dict]:
    """Opération, colonne, paramètre, puis « Appliquer ». La page déclare chaque widget (preparation.xxx)."""
    action = etape["action"]
    operation = OPERATIONS_PREPARATION[action]
    liste = [micro("preparation", "liste", "Opération", f"Choisit le type de correction. « {operation} » "
                   f"{BUTS_OPERATIONS[action]}.", f"Descends jusqu'à **Nouvelle action** ; dans la liste **Opération**, "
                   f"choisis « {operation} ».", widget("preparation.operation", operation), option=operation)]
    if etape.get("colonne"):
        liste.append(micro("preparation", "liste", "Colonne", "La colonne à corriger (entre parenthèses : combien de "
                           "cellules sont concernées).", f"Dans la liste **Colonne**, choisis « {etape['colonne']} ».",
                           widget("preparation.colonne", etape["colonne"]), option=etape["colonne"]))
    if action in CHOIX_PREPARATION:
        libelle, champ, textes = CHOIX_PREPARATION[action]
        liste.append(micro("preparation", "choix", libelle, "La façon de corriger. Regarde l'Aperçu de l'effet juste "
                           "en dessous : il montre ce qui va changer avant d'appliquer.",
                           f"Dans **{libelle}**, coche « {textes[etape[champ]]} ».",
                           widget("preparation.choix", etape[champ]), option=textes[etape[champ]]))
    elif action == "renommer":
        liste.append(micro("preparation", "texte", "Nouveau nom", "Le nouveau nom de la colonne.",
                           f"Écris « {etape['nouveau_nom']} » dans **Nouveau nom**.",
                           widget("preparation.nouveau_nom", etape["nouveau_nom"])))
    liste.append(micro("preparation", "bouton", "Appliquer", "Applique la correction. Elle s'ajoute à l'historique : "
                       "tu pourras l'annuler.", "Vérifie l'**Aperçu de l'effet**, puis clique sur **Appliquer**.",
                       evenement("etape_preparation")))
    return liste


def etapes_graphique_avance(definition: dict, nombre: int = 1) -> list[dict]:
    """Graphique 3D / multi-variables : famille, type, puis un geste par champ rempli, puis « Ajouter au dashboard »."""
    d = graphiques_avances.definition_avancee(**definition)
    nom = "visualisation.avance"
    texte_type = graphiques_avances.TYPES_AVANCES[d["type"]]
    attendu = {"type": d["type"]}
    liste = [
        micro("visualisation", "onglet", "Graphique", "L'atelier pour construire un graphique.",
              "Ouvre l'onglet **Graphique**.", ECRAN),
        micro("visualisation", "titre", "Famille de graphiques", "Les graphiques 3D et multi-variables montrent plus "
              "de deux colonnes à la fois.", "Dans **Famille de graphiques**, choisis « 3D et multi-variables ».",
              widget("visualisation.famille", "avances")),
        micro("visualisation", "liste", "Type de graphique", graphiques_avances.COURS[d["type"]][0],
              f"Dans **Type de graphique**, choisis « {texte_type} ».", widget(nom, dict(attendu)), option=texte_type),
    ]
    for champ in graphiques_avances.CHAMPS[d["type"]]:
        valeur = d.get(champ)
        if not valeur:
            continue
        attendu[champ] = valeur
        libelle = graphiques_avances.libelle_champ(d["type"], champ)
        texte = ", ".join(valeur) if isinstance(valeur, list) else valeur
        liste.append(micro("visualisation", "liste", libelle, f"{libelle} du graphique : seules les colonnes "
                           "compatibles sont proposées.", f"Dans **{libelle}**, choisis « {texte} ».",
                           widget(nom, dict(attendu)), **({} if isinstance(valeur, list) else {"option": valeur})))
    if d["type"] == "surface":
        attendu["methode"] = d["methode"]
        texte = graphiques_avances.METHODES[d["methode"]]
        liste.append(micro("visualisation", "choix", "Construction de la grille", "Moyenne par case (honnête, avec des "
                           "trous) ou interpolation (lisse, mais elle invente entre les points).",
                           f"Dans **Construction de la grille**, coche « {texte} ».", widget(nom, dict(attendu)),
                           option=texte))
    liste.append(micro("visualisation", "bouton", "Ajouter au dashboard", "Range ce graphique dans le dashboard, "
                       "la page qui rassemble tes résultats.", "Clique sur **Ajouter au dashboard**.",
                       evenement("graphique_ajoute", nombre)))
    return liste


def etapes_graphique(definition: dict, nombre: int = 1) -> list[dict]:
    """nombre : combien de graphiques auront été ajoutés à la fin de ces micro-étapes (dashboard en plusieurs fois)."""
    if definition["type"] in graphiques_avances.TYPES_AVANCES:
        return etapes_graphique_avance(definition, nombre)
    d = definition
    nom = "visualisation.graphique"
    texte_y = d["y"] if d.get("y") else SANS_Y
    texte_type = TYPES_GRAPHIQUES[d["type"]]
    liste = [
        micro("visualisation", "onglet", "Graphique", "L'atelier pour construire un graphique.",
              "Ouvre l'onglet **Graphique**.", ECRAN),
        micro("visualisation", "liste", "Axe X", "La colonne placée en bas du graphique : les groupes (ou les dates) "
              "que l'on compare.", f"Dans **Axe X**, choisis « {d['x']} ».", widget(nom, {"x": d["x"]}), option=d["x"]),
        micro("visualisation", "liste", "Axe Y (valeur)", "Le nombre que l'on mesure pour chaque groupe. « Aucune » "
              "compte simplement les lignes.", f"Dans **Axe Y (valeur)**, choisis « {texte_y} ».",
              widget(nom, {"x": d["x"], "y": d.get("y")}), option=texte_y),
        micro("visualisation", "liste", "Type de graphique", "La forme du graphique ; l'application propose celle qui "
              "convient le mieux à tes colonnes.", f"Dans **Type de graphique**, choisis « {texte_type} ».",
              widget(nom, {"x": d["x"], "y": d.get("y"), "type": d["type"]}), option=texte_type),
    ]
    attendu = {"x": d["x"], "y": d.get("y"), "type": d["type"]}
    if d["type"] in TYPES_AGREGES and d.get("y"):
        attendu["agregation"] = d.get("agregation", "somme")
        texte = AGREGATIONS[attendu["agregation"]]
        liste.append(micro("visualisation", "liste", "Calcul", "Comment résumer les valeurs d'un même groupe : "
                           "somme, moyenne…", f"Dans **Calcul**, choisis « {texte} ».", widget(nom, dict(attendu)),
                           option=texte))
    if d.get("periode") and d["type"] in ("barres", "lignes"):
        attendu["periode"] = d["periode"]
        texte = PERIODES[d["periode"]]
        liste.append(micro("visualisation", "liste", "Regrouper les dates par", "Regroupe les dates pour lire une "
                           "tendance plutôt qu'un point par jour.", f"Dans **Regrouper les dates par**, choisis "
                           f"« {texte} ».", widget(nom, dict(attendu)), option=texte))
    liste.append(micro("visualisation", "bouton", "Ajouter au dashboard", "Range ce graphique dans le dashboard, "
                       "la page qui rassemble tes résultats.", "Clique sur **Ajouter au dashboard**.",
                       evenement("graphique_ajoute", nombre)))
    return liste


def etapes_kpi(kpi: dict, nombre: int = 1) -> list[dict]:
    texte_colonne = kpi.get("colonne") or TOUTES_LES_LIGNES
    texte_calcul = CALCULS[kpi["calcul"]]
    nom = "visualisation.kpi"
    return [
        micro("visualisation", "onglet", "Indicateur (KPI)", "Un KPI est un seul chiffre clé, affiché en grand dans "
              "le dashboard.", "Ouvre l'onglet **Indicateur (KPI)**.", ECRAN),
        micro("visualisation", "liste", "Colonne du KPI", "La colonne dont on calcule le chiffre clé.",
              f"Dans **Colonne du KPI**, choisis « {texte_colonne} ».", widget(nom, {"colonne": kpi.get("colonne")}),
              option=texte_colonne),
        micro("visualisation", "liste", "Calcul du KPI", "Le calcul qui produit le chiffre : nombre, somme, moyenne…",
              f"Dans **Calcul du KPI**, choisis « {texte_calcul} ».",
              widget(nom, {"colonne": kpi.get("colonne"), "calcul": kpi["calcul"]}), option=texte_calcul),
        micro("visualisation", "bouton", "Ajouter le KPI au dashboard", "Range ce chiffre clé dans le dashboard.",
              "Clique sur **Ajouter le KPI au dashboard**.", evenement("kpi_ajoute", nombre)),
    ]


def etapes_correlations(cible: str | None) -> list[dict]:
    """Onglet Corrélations, choix de la cible, puis lecture du classement."""
    liste = [micro("visualisation", "onglet", "Corrélations", "La force du lien entre les colonnes, avec une mesure "
                   "adaptée à chaque type de paire (nombres, catégories).", "Ouvre l'onglet **Corrélations**.", ECRAN)]
    if cible:
        liste += [
            micro("visualisation", "liste", "Variable cible (facultatif)", "La colonne que l'on cherche à expliquer : "
                  "les autres sont classées selon leur lien avec elle.",
                  f"Dans **Variable cible (facultatif)**, choisis « {cible} ».", widget("correlations.cible", cible),
                  option=cible),
            micro("visualisation", "titre", "Force du lien avec la cible", "Les barres les plus longues sont les "
                  "colonnes les plus liées à la cible : 0,1 faible, 0,3 moyen, 0,6 fort.",
                  "Lis le classement **Force du lien avec la cible**.", LU),
        ]
    return liste


def etape_ouvrir_page(page: str) -> dict:
    """Clic sur un lien du menu de gauche (visible depuis toutes les pages)."""
    titre = PAGES[page]["titre"]
    return micro(None, "page", titre, f"Ouvre la page {titre} : c'est là que se trouve la suite.",
                 f"Dans le menu de gauche, clique sur **{titre}**.", {"genre": "page", "page": page})


def etapes_dashboard_existant() -> list[dict]:
    return [micro("dashboard", "deroulant", "Filtres globaux", "Les filtres globaux s'appliquent à tous les "
                  "graphiques du dashboard en même temps.",
                  "Regarde ton dashboard, puis ouvre **Filtres globaux** pour filtrer tous les graphiques d'un coup.", LU)]


def etapes_modele(p: dict) -> list[dict]:
    liste = [micro("machine_learning", "liste", "Colonne à prédire", "La colonne que le modèle doit apprendre à "
                   "deviner à partir des autres.", f"Dans **Colonne à prédire**, choisis « {p['cible']} ».",
                   widget("ml.cible", p["cible"]), option=p["cible"])]
    fuites = p.get("fuites_ecartees") or []
    consigne = "Dans **Colonnes explicatives**, garde les colonnes proposées"
    if fuites:
        consigne += " mais retire " + ", ".join(f"« {c} »" for c in fuites) + " (elle donne directement la réponse)"
    liste.append(micro("machine_learning", "liste", "Colonnes explicatives", "Les informations que le modèle utilise "
                       "pour prédire. Une colonne qui contient déjà la réponse fausserait le résultat.", consigne + ".",
                       widget("ml.colonnes", list(p["colonnes"])), **({"retirer": fuites[0]} if fuites else {})))
    liste.append(micro("machine_learning", "bouton", "Entraîner les modèles", "Entraîne les modèles cochés sur 80 % des "
                       "lignes et les note sur les 20 % qu'ils n'ont jamais vues.",
                       "Clique sur **Entraîner les modèles**.", evenement("modele_entraine")))
    return liste


def micro_etapes(action: dict) -> list[dict]:
    """Les micro-étapes d'une action validée (liste vide si l'action ne se montre pas avec des flèches)."""
    nom, p = action["nom"], action["parametres"]
    if nom == "choisir_exemple":
        return etapes_exemple(p["fichier"])
    if nom == "aller_a_la_page" and p["page"] == "qualite":
        return etapes_qualite()
    if nom == "aller_a_la_page" and p["page"] == "dashboard":
        return etapes_dashboard_existant()
    if nom == "appliquer_etape_preparation":
        return etapes_preparation(p["etape"])
    if nom == "definir_graphique":
        return etapes_graphique(p["definition"])
    if nom == "ajouter_kpi":
        return etapes_kpi(p)
    if nom == "analyser_correlations":
        return etapes_correlations(p.get("cible"))
    if nom == "entrainer_modele":
        return etapes_modele(p)
    if nom == "construire_dashboard":
        liste = []
        for numero, kpi in enumerate(p["kpis"], start=1):
            liste += etapes_kpi(kpi, numero)
        for numero, definition in enumerate(p["graphiques"], start=1):
            liste += etapes_graphique(definition, numero)
        return liste + [etape_ouvrir_page("dashboard")] + etapes_dashboard_existant()
    return []


def micro_etapes_par_defaut(cle_etape: str) -> list[dict]:
    """Sans action précise : une seule flèche sur le repère de la page de l'étape (élément à lire)."""
    etape = ETAPES[cle_etape]
    return [micro(etape["page"], "titre", etape["repere"], f"C'est ici que se passe l'étape « {etape['titre']} ».",
                  f"Sur la page **{PAGES[etape['page']]['titre']}**, repère **{etape['repere']}**.", LU)]


def nouveau_guidage(cle_etape: str, action: dict | None, debut: int, numero: int) -> dict | None:
    """
    Le guidage d'une étape : ses micro-étapes et la position atteinte.
    Renvoie None si rien ne peut être montré (le guide donne alors seulement des instructions écrites).
    """
    try:
        liste = micro_etapes(action) if action else []
    except (KeyError, TypeError, ValueError):
        liste = []  # action incomplète : on se rabat sur le repère de la page
    if not liste and cle_etape in ETAPES:
        liste = micro_etapes_par_defaut(cle_etape)
    if not liste:
        return None
    return {"etape": cle_etape, "micro": liste, "position": 0, "debut": debut, "numero": numero}


# ---------------------------------------------------------------------------
# Réussite : vérifiée par Python
# ---------------------------------------------------------------------------

def valeur_correspond(actuelle, attendue) -> bool:
    """Un dictionnaire attendu est comparé champ par champ ; une liste, sans tenir compte de l'ordre."""
    if isinstance(attendue, dict):
        return isinstance(actuelle, dict) and all(actuelle.get(cle) == valeur for cle, valeur in attendue.items())
    if isinstance(attendue, list):
        return isinstance(actuelle, (list, tuple)) and set(actuelle) == set(attendue)
    return actuelle == attendue


def reussie(etape: dict, etat: dict, guidage: dict) -> bool:
    """
    etat : {"widgets": {nom: valeur déclarée par la page}, "page": clé de la page ouverte, "journal": [...]}
    """
    r = etape["reussite"]
    if r["genre"] == "widget":
        return r["nom"] in etat["widgets"] and valeur_correspond(etat["widgets"][r["nom"]], r["valeur"])
    if r["genre"] == "evenement":
        return sum(e["type"] == r["type"] for e in depuis(etat["journal"], guidage["debut"])) >= r["nombre"]
    if r["genre"] == "page":
        return etat["page"] == r["page"]
    return False  # « lu » (bouton du guide) et « ecran » (navigateur)


def avancer(guidage: dict, etat: dict) -> bool:
    """Fait avancer la position tant que les conditions sont remplies. Renvoie True si elle a bougé."""
    liste, avant = guidage["micro"], guidage["position"]

    # 1) Un événement attendu plus loin est déjà arrivé (l'utilisateur a cliqué « Appliquer » sans suivre
    #    toutes les flèches, ou « Fais-le pour moi ») : tout ce qui le précède est fait.
    for numero in range(len(liste) - 1, guidage["position"] - 1, -1):
        if liste[numero]["reussite"]["genre"] == "evenement" and reussie(liste[numero], etat, guidage):
            guidage["position"] = numero + 1
            break

    # 2) Puis dans l'ordre
    while guidage["position"] < len(liste):
        etape = liste[guidage["position"]]
        if etape["reussite"]["genre"] == "ecran":
            # Faite à l'écran : Python le sait seulement quand l'étape suivante est réussie
            suivante = prochaine_verifiable(guidage)
            if suivante is None or not reussie(liste[suivante], etat, guidage):
                break
            guidage["position"] = suivante
        elif reussie(etape, etat, guidage):
            guidage["position"] += 1
        else:
            break
    return guidage["position"] != avant


def prochaine_verifiable(guidage: dict) -> int | None:
    """Numéro de la première micro-étape (à partir de la position) qui n'est pas « ecran »."""
    return next((n for n in range(guidage["position"], len(guidage["micro"]))
                 if guidage["micro"][n]["reussite"]["genre"] != "ecran"), None)


def passer(guidage: dict):
    """« Passer cette indication » ou « C'est vu, suivant » : on saute l'élément désigné."""
    suivante = prochaine_verifiable(guidage)
    guidage["position"] = len(guidage["micro"]) if suivante is None else suivante + 1


def termine(guidage: dict) -> bool:
    return guidage["position"] >= len(guidage["micro"])


# ---------------------------------------------------------------------------
# Ce que l'on montre maintenant
# ---------------------------------------------------------------------------

def indications(guidage: dict, page_actuelle: str | None) -> list[dict]:
    """
    Les micro-étapes à montrer maintenant : à partir de la position, jusqu'à la première qui n'est pas
    « ecran » (comprise). Si elles sont sur une autre page, on montre d'abord le lien du menu.
    Le navigateur désigne la première de la liste qui n'est pas déjà faite à l'écran.
    """
    liste, debut = guidage["micro"], guidage["position"]
    if debut >= len(liste):
        return []
    # Les étapes « ecran » dépassées depuis la dernière action (bouton, page...) sont remises : Python a pu
    # les dépasser parce que les widgets suivants avaient déjà la bonne valeur, alors que l'onglet est
    # peut-être encore fermé à l'écran. Le navigateur les saute s'il voit qu'elles sont faites.
    while debut > 0 and liste[debut - 1]["reussite"]["genre"] in ("ecran", "widget"):
        debut -= 1
    ecrans = [e for e in liste[debut:guidage["position"]] if e["reussite"]["genre"] == "ecran"]
    restantes = ecrans + liste[guidage["position"]:]
    if restantes[0]["page"] not in (None, page_actuelle):
        return [etape_ouvrir_page(restantes[0]["page"])]
    liste = []
    for etape in restantes:
        if etape["page"] not in (None, page_actuelle):
            break
        liste.append(etape)
        if etape["reussite"]["genre"] != "ecran":
            break
    return liste


def sans_markdown(texte: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", texte)


def pour_le_navigateur(guidage: dict | None, page_actuelle: str | None) -> dict | None:
    """La configuration lue par assets/guidage.js (None = aucune flèche)."""
    if not guidage or termine(guidage):
        return None
    return {
        "cle": f"{guidage['numero']}-{guidage['position']}",  # change à chaque nouvelle indication
        "etapes": [{"cible": e["cible"], "explication": e["explication"], "consigne": sans_markdown(e["consigne"]),
                    "ecran": e["reussite"]["genre"] == "ecran"} for e in indications(guidage, page_actuelle)],
    }
