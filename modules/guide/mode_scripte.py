"""
Le guide SANS IA : tout ce qu'il sait faire avec des règles écrites à l'avance.

Ce module ne dépend PAS de Streamlit.

Il sert quand l'IA est absente (pas de clé, pas d'internet, limite atteinte),
et il fournit les chiffres (toujours calculés par pandas) même quand l'IA est là.
- interpreter_but       : comprendre le but écrit par l'utilisateur (mots-clés)
- commenter             : commenter une action par rapport au but
- question_comprehension: question à choix multiples après une action
- cours                 : mini-cours sur un terme, avec la valeur réelle dans les données
- dashboard_depuis_phrase : construire un dashboard à partir d'une demande en une phrase
- detecter_intention    : que demande l'utilisateur dans le chat ?
"""

import re

import pandas as pd

from modules import graphiques_avances
from modules.guide.plan import (
    colonnes_categories, colonnes_mentionnees, colonnes_quantites, normaliser, nombre, valider_objectif,
)
from modules.ml import cible_par_defaut, detecter_tache, modele_par_cle, phrases_matrice_confusion, probleme_cible
from modules.qualite import bornes_iqr, calculer_score, detecter_problemes, masque_aberrantes
from modules.types_colonnes import role_colonne


# ---------------------------------------------------------------------------
# Comprendre une phrase
# ---------------------------------------------------------------------------

def contient(texte: str, mots: list[str]) -> bool:
    """Vrai si un des mots (ou début de mot) est dans le texte, sans tenir compte des accents."""
    texte = normaliser(texte)
    return any(re.search(r"(?<!\w)" + re.escape(mot), texte) for mot in mots)


MOTS_BUT = {
    "prediction": ["predi", "prevoi", "prevision", "deviner", "estimer", "anticiper"],
    "evolution": ["evolu", "au fil du temps", "dans le temps", "tendance", "par mois", "par an", "mensuel",
                  "annuel", "saison", "progression"],
    "relation": ["lien", "relation", "correl", "influence", "impact", "depend", "effet de"],
    "comparaison": ["compar", "par ", "selon", "meilleur", "pire", "classement", "difference", "entre les",
                    "quel", "quelle", "plus eleve", "moins"],
}

MOTS_INTENTION = {
    "explication": ["explique", "c'est quoi", "cest quoi", "qu'est-ce", "qu est ce", "que veut dire", "signifie",
                    "definition", "comprends pas", "comprend pas", "veut dire"],
    "dashboard": ["dashboard", "tableau de bord"],
    "faire": ["fais-le", "fais le", "vas-y", "vas y", "fais-le pour moi", "fais pour moi", "fais à ma place",
              "fais a ma place"],
    "montrer": ["montre", "ou est", "ou se trouve", "ou cliquer", "comment faire"],
    "suivant": ["etape suivante", "suivant", "on continue", "passer"],
}


def detecter_intention(texte: str) -> str:
    """explication | dashboard | faire | montrer | suivant | autre"""
    if contient(texte, MOTS_INTENTION["explication"]) and trouver_terme(texte):
        return "explication"
    for intention in ("dashboard", "faire", "montrer", "suivant"):
        if contient(texte, MOTS_INTENTION[intention]):
            return intention
    return "autre"


def interpreter_but(texte: str, df: pd.DataFrame) -> dict:
    """Transforme un but écrit librement en objectif (type + colonnes), par mots-clés."""
    mentionnees = colonnes_mentionnees(texte, df)
    quantites = [c for c in mentionnees if role_colonne(df[c]) == "nombre"]
    categories = [c for c in mentionnees if role_colonne(df[c]) == "categorie"]
    dates = [c for c in mentionnees if role_colonne(df[c]) == "date"]

    if contient(texte, MOTS_BUT["prediction"]):
        cible = next((c for c in mentionnees if role_colonne(df[c]) != "date"
                      and probleme_cible(df[c], detecter_tache(df[c])[0]) is None), None)
        if cible is None:
            cible = cible_par_defaut(df, [c for c in df.columns if role_colonne(df[c]) != "date"])
        objectif = {"type": "prediction", "colonnes": [cible], "cible": cible}
    elif contient(texte, MOTS_BUT["evolution"]):
        date = (dates or [c for c in df.columns if role_colonne(df[c]) == "date"] or [None])[0]
        quantite = (quantites or colonnes_quantites(df) or [None])[0]
        objectif = {"type": "evolution", "colonnes": [c for c in (date, quantite) if c]}
        if date is None:  # pas encore de colonne date (peut-être une date écrite en texte)
            objectif = {"type": "exploration", "colonnes": [c for c in (quantite,) if c] or mentionnees}
    elif contient(texte, MOTS_BUT["relation"]) and len(quantites) >= 2:
        objectif = {"type": "relation", "colonnes": quantites[:2]}
    elif contient(texte, MOTS_BUT["comparaison"]) and (categories or quantites):
        categorie = (categories or colonnes_categories(df) or [None])[0]
        quantite = (quantites or colonnes_quantites(df) or [None])[0]
        objectif = {"type": "comparaison", "colonnes": [c for c in (categorie, quantite) if c]}
    else:
        objectif = {"type": "exploration", "colonnes": mentionnees or list(df.columns[:1])}

    objectif.update(texte=texte.strip(), pourquoi="")
    return valider_objectif(objectif, df) or valider_objectif(
        {"type": "exploration", "texte": texte.strip(), "colonnes": list(df.columns[:1])}, df)


# ---------------------------------------------------------------------------
# Commentaires (chiffres venant du journal, donc de pandas)
# ---------------------------------------------------------------------------

def commenter(evenement: dict, objectif: dict | None, df: pd.DataFrame | None) -> str:
    """Pourquoi ce choix est bon ou discutable pour le but."""
    d, genre = evenement["details"], evenement["type"]
    colonnes_but = objectif["colonnes"] if objectif else []

    if genre == "donnees_chargees":
        texte = f"{d['lignes']} lignes et {d['colonnes']} colonnes."
        if d["cellules_vides"] or d["doublons"]:
            texte += (f" J'y vois déjà {d['cellules_vides']} cellule(s) vide(s) et {d['doublons']} doublon(s) : "
                      "la page Qualité nous dira si c'est grave.")
        return texte

    if genre == "etape_preparation":
        etape = d["etape"]
        action, colonne = etape["action"], etape.get("colonne")
        perdues = d["lignes_avant"] - d["lignes_apres"]
        pourcentage = 100 * perdues / max(d["lignes_avant"], 1)
        if action == "supprimer_doublons":
            return (f"Bon réflexe : {perdues} copie(s) supprimée(s). Une même ligne comptée deux fois "
                    "fausse les totaux et les moyennes.")
        if colonne and colonne in colonnes_but and action == "supprimer_colonne":
            return f"Discutable : « {colonne} » fait partie de ton but. Tu peux annuler dans la page Préparation."
        if action == "valeurs_manquantes":
            if objectif and colonne == objectif.get("cible") and etape["methode"] != "supprimer":
                return (f"Attention : « {colonne} » est la colonne à prédire. La remplir revient à inventer des "
                        "réponses que le modèle apprendrait. Mieux vaut supprimer ces lignes.")
            if etape["methode"] == "supprimer":
                avis = "Discutable" if pourcentage > 10 else "Raisonnable"
                return (f"{avis} : {perdues} ligne(s) supprimée(s), soit {nombre(pourcentage)} % des données. "
                        + ("C'est beaucoup : remplacer les vides aurait gardé plus d'information."
                           if pourcentage > 10 else "La perte est faible."))
            if etape["methode"] == "moyenne" and d.get("aberrantes_avant"):
                return (f"Discutable : « {colonne} » contient {d['aberrantes_avant']} valeur(s) aberrante(s) qui "
                        "tirent la moyenne. La médiane serait plus sûre.")
            if etape["methode"] == "mediane":
                return f"Bon choix : la médiane n'est pas influencée par les valeurs extrêmes de « {colonne} »."
            return f"Les {d['vides_avant'] - d['vides_apres']} cellule(s) vide(s) de « {colonne} » sont remplies."
        if action == "harmoniser_texte" and "valeurs_differentes_apres" in d:
            return (f"Bien : « {colonne} » passe de {d['valeurs_differentes_avant']} à "
                    f"{d['valeurs_differentes_apres']} catégories. Les variantes d'une même valeur sont regroupées.")
        if action == "valeurs_aberrantes":
            if etape["methode"] == "supprimer":
                return (f"{perdues} ligne(s) supprimée(s). Prudence : une valeur extrême peut être un vrai cas ; "
                        "plafonner garde la ligne.")
            return "Bon compromis : les valeurs extrêmes sont ramenées aux bornes, aucune ligne n'est perdue."
        if action == "changer_type":
            vides = d["vides_apres"] - d["vides_avant"]
            texte = f"« {colonne} » est maintenant du bon type : calculs et regroupements deviennent possibles."
            if vides > 0:
                texte += f" Attention : {vides} valeur(s) n'ont pas pu être converties et sont devenues vides."
            return texte
        return "C'est noté."

    if genre in ("graphique_ajoute", "kpi_ajoute"):
        utilisees = d["colonnes"]
        if genre == "kpi_ajoute":
            debut = f"Le KPI vaut {d['valeur']}. "
        else:
            debut = ""
        if not colonnes_but or set(utilisees) & set(colonnes_but) or not utilisees:
            texte = debut + "Bon choix : il porte sur les colonnes de ton but."
        else:
            texte = (debut + f"Il n'utilise pas les colonnes de ton but ({', '.join(colonnes_but)}). "
                     "Utile pour explorer, mais pense à revenir à ta question.")
        definition = d["definition"]
        if objectif and objectif["type"] == "evolution" and genre == "graphique_ajoute" \
                and definition.get("type") != "lignes":
            texte += " Pour montrer une évolution, une courbe (Lignes) avec la date en X est souvent plus parlante."
        if genre == "graphique_ajoute" and definition.get("type") == "camembert" and df is not None \
                and definition.get("x") in df.columns and df[definition["x"]].nunique() > 6:
            texte += " Un camembert devient illisible au-delà de 6 parts : les barres seraient plus claires."
        return texte

    if genre == "dashboard_construit":
        return f"Ton dashboard est prêt : {d['nb_kpis']} KPI et {d['nb_graphiques']} graphique(s)."

    if genre == "filtre_modifie":
        if d["lignes_restantes"] < 30:
            return (f"Attention : il ne reste que {d['lignes_restantes']} ligne(s). Les conclusions tirées sur si "
                    "peu de données sont fragiles.")
        return (f"Il reste {d['lignes_restantes']} ligne(s) sur {d['lignes_total']}. Les données ne sont pas "
                "supprimées : elles sont seulement mises de côté pour l'affichage.")

    if genre == "modele_entraine":
        avis = {"fiable": "Le modèle fait nettement mieux que deviner.",
                "moyen": "Le modèle apporte une information réelle mais imparfaite.",
                "peu fiable": "Le modèle ne fait pas beaucoup mieux que deviner : ne te fie pas à ses prédictions."}
        texte = avis[d["verdict"]]
        if objectif and objectif.get("cible") and d["cible"] != objectif["cible"]:
            texte += f" Remarque : ton but portait sur « {objectif['cible']} », pas sur « {d['cible']} »."
        if d["nb_alertes"]:
            texte += f" Lis bien les {d['nb_alertes']} alerte(s) affichée(s) dans la page."
        return texte
    return ""


# ---------------------------------------------------------------------------
# Questions de compréhension (mode sans IA : choix multiples)
# ---------------------------------------------------------------------------

# Pour chaque action : la bonne réponse, deux réponses fausses, l'explication et des mots-clés
# (les mots-clés servent à évaluer une réponse libre si l'IA ne répond pas).
QUESTIONS = {
    "donnees_chargees": ("Mettre les données dans l'application pour pouvoir les analyser",
                         ["Corriger automatiquement les erreurs du fichier", "Créer un graphique"],
                         "Charger, c'est seulement lire le fichier : rien n'est encore corrigé ni analysé.",
                         ["lire", "importer", "charger", "analyser", "donnees"]),
    "supprimer_doublons": ("Éviter de compter deux fois la même information",
                           ["Supprimer les valeurs extrêmes", "Remplir les cellules vides"],
                           "Une ligne en double est comptée deux fois : totaux et moyennes sont faussés.",
                           ["deux fois", "double", "copie", "repet", "compter"]),
    "valeurs_manquantes": ("Traiter les cellules vides pour que les calculs restent justes",
                           ["Supprimer les colonnes inutiles", "Corriger les fautes de frappe"],
                           "Les cellules vides gênent les calculs et le Machine Learning : on les remplit "
                           "(médiane, valeur fréquente) ou on retire les lignes.",
                           ["vide", "manqu", "rempl", "absent"]),
    "harmoniser_texte": ("Regrouper une même catégorie écrite de plusieurs façons",
                         ["Traduire les textes", "Trier les lignes par ordre alphabétique"],
                         "« paris » et « Paris » seraient comptées comme deux catégories différentes.",
                         ["meme", "ecrit", "majuscule", "regroup", "variante", "orthographe", "harmonis"]),
    "valeurs_aberrantes": ("Limiter l'effet de valeurs très éloignées des autres, souvent des erreurs",
                           ["Supprimer les doublons", "Arrondir tous les nombres"],
                           "Une seule valeur extrême (ex. un âge de 120 ans) peut déformer moyenne et graphiques.",
                           ["extreme", "aberrant", "erreur", "eloign", "bizarre", "anormal"]),
    "changer_type": ("Permettre les calculs ou les regroupements par date sur cette colonne",
                     ["Changer le nom de la colonne", "Supprimer les cellules vides"],
                     "Un nombre écrit comme du texte ne peut pas être additionné ; une date en texte ne peut "
                     "pas être triée par mois.",
                     ["calcul", "type", "nombre", "date", "texte", "convert"]),
    "renommer": ("Rendre la colonne plus claire à lire",
                 ["Modifier les valeurs de la colonne", "Trier la colonne"],
                 "Renommer ne change aucune valeur : c'est pour la lisibilité.",
                 ["nom", "clair", "lisib", "comprendre"]),
    "supprimer_colonne": ("Retirer une information inutile ou gênante pour l'analyse",
                          ["Supprimer les lignes vides", "Cacher la colonne seulement dans les graphiques"],
                          "Une colonne vide, constante ou sans rapport avec le but n'apporte rien.",
                          ["inutile", "retir", "enlev", "supprim", "sert a rien"]),
    "graphique_ajoute": ("Rendre visible une comparaison ou une tendance qui répond au but",
                         ["Modifier les données", "Corriger les valeurs manquantes"],
                         "Un graphique ne change pas les données : il aide à voir ce que les chiffres disent.",
                         ["voir", "visual", "compar", "tendance", "montrer"]),
    "kpi_ajoute": ("Résumer un chiffre clé en un coup d'œil",
                   ["Prédire une valeur future", "Nettoyer une colonne"],
                   "Un KPI condense une colonne en un seul chiffre (total, moyenne...) facile à suivre.",
                   ["chiffre", "resum", "indicateur", "total", "moyenne"]),
    "dashboard_construit": ("Rassembler les résultats importants sur une seule page",
                            ["Nettoyer les données automatiquement", "Entraîner un modèle"],
                            "Le dashboard sert à présenter et partager les résultats de l'analyse.",
                            ["rassembl", "present", "resum", "une page", "partag"]),
    "filtre_modifie": ("Se concentrer sur une partie des données sans les supprimer",
                       ["Supprimer définitivement des lignes", "Corriger les données"],
                       "Un filtre met des lignes de côté pour l'affichage ; elles ne sont pas effacées.",
                       ["partie", "concentr", "selection", "garder", "sans supprim", "focus"]),
    "correlations_analysees": ("Repérer les colonnes qui varient avec la cible, sans prouver qu'elles la causent",
                               ["Prouver quelle colonne est la cause du résultat", "Supprimer les colonnes liées entre elles"],
                               "Une corrélation mesure un lien (0 = aucun, 1 = parfait), pas une cause : deux colonnes "
                               "peuvent varier ensemble parce qu'elles dépendent d'une troisième.",
                               ["lien", "varie", "ensemble", "relation", "correl", "associ", "pas une cause"]),
    "modele_entraine": ("Vérifier si les autres colonnes permettent de prédire la cible, sur des cas jamais vus",
                        ["Trouver la cause exacte du résultat", "Remplir automatiquement les cellules vides"],
                        "Le modèle apprend sur 80 % des lignes et est jugé sur les 20 % qu'il n'a jamais vues.",
                        ["predi", "apprend", "jamais vu", "test", "fiable", "deviner"]),
}

QUESTION = "Qu'as-tu compris du but de cette action ?"


def cle_question(evenement: dict) -> str | None:
    if evenement["type"] == "etape_preparation":
        return evenement["details"]["etape"]["action"]
    return evenement["type"] if evenement["type"] in QUESTIONS else None


def question_comprehension(evenement: dict) -> dict | None:
    """Question à choix multiples ; l'ordre des réponses change d'une action à l'autre."""
    cle = cle_question(evenement)
    if cle is None:
        return None
    bonne, fausses, explication, mots_cles = QUESTIONS[cle]
    decalage = evenement["numero"] % 3
    choix = [bonne] + fausses
    choix = choix[decalage:] + choix[:decalage]
    return {"question": QUESTION, "choix": choix, "bonne": choix.index(bonne), "explication": explication,
            "mots_cles": mots_cles, "evenement": evenement}


def evaluer_choix(question: dict, index: int) -> tuple[bool, str]:
    if index == question["bonne"]:
        return True, f"Bravo, c'est exactement ça ! {question['explication']}"
    return False, (f"Pas tout à fait. La bonne réponse : « {question['choix'][question['bonne']]} ». "
                   f"{question['explication']}")


def evaluer_libre(question: dict, reponse: str) -> tuple[bool, str]:
    """Évaluation d'une réponse écrite, par mots-clés (utilisée si l'IA ne répond pas)."""
    if contient(reponse, question["mots_cles"]):
        return True, f"Bien vu ! {question['explication']}"
    return False, (f"Je ne suis pas sûr que ce soit ça. L'idée : « {question['choix'][question['bonne']]} ». "
                   f"{question['explication']}")


# ---------------------------------------------------------------------------
# Mode professeur : mini-cours
# ---------------------------------------------------------------------------

# terme -> (autres façons de le dire, définition, exemple)
LEXIQUE = {
    "Moyenne": (["moyenne"], "La somme des valeurs divisée par leur nombre.",
                "Notes 8, 10 et 18 : moyenne = 36 / 3 = 12."),
    "Médiane": (["mediane"], "La valeur du milieu quand on range les valeurs dans l'ordre : la moitié est en "
                "dessous, la moitié au-dessus. Elle ne bouge presque pas si une valeur est extrême.",
                "Salaires 1 500, 1 600, 1 700 et 50 000 : médiane = 1 650, moyenne = 13 700."),
    "IQR": (["iqr", "interquartile", "ecart interquartile", "quartile"],
            "L'écart entre le 1er quartile (25 % des valeurs sont en dessous) et le 3e (75 %). Une valeur est "
            "dite aberrante si elle sort de [Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR].",
            "Q1 = 20, Q3 = 30 : IQR = 10, valeurs normales entre 5 et 45."),
    "Valeur aberrante": (["aberrant", "outlier", "valeur extreme", "valeurs extremes"],
                         "Une valeur très éloignée des autres : erreur de saisie ou cas réel exceptionnel.",
                         "Un âge de 120 ans parmi des étudiants."),
    "Valeur manquante": (["manquant", "cellule vide", "cellules vides", "valeur vide"],
                         "Une cellule vide : l'information n'a pas été saisie.",
                         "Un étudiant dont l'âge n'est pas renseigné."),
    "Doublon": (["doublon", "en double"], "Une ligne qui est la copie exacte d'une autre.",
                "La même vente enregistrée deux fois."),
    "Score qualité": (["score qualite", "score de qualite", "qualite"],
                      "La moyenne de trois notes sur 100 : complétude (cellules remplies), unicité (pas de "
                      "doublons) et cohérence (colonnes sans anomalie).", "Score 90 = données plutôt propres."),
    "Corrélation": (["correlation", "correle"],
                    "Un nombre entre -1 et 1 qui dit si deux colonnes varient ensemble en ligne droite "
                    "(1 : montent ensemble, -1 : l'une monte quand l'autre baisse, 0 : pas de lien linéaire).",
                    "Taille et poids : corrélation positive. Corrélation n'est pas causalité !"),
    "KPI": (["kpi", "indicateur"], "Un chiffre clé qui résume une situation (total, moyenne, nombre...).",
            "Chiffre d'affaires total du mois."),
    "R²": (["r²", "r2", "r carre", "coefficient de determination"],
           "La part des variations de la cible expliquée par le modèle : 1 = parfait, 0 = pas mieux que "
           "prédire toujours la moyenne, négatif = pire.", "R² = 0,8 : le modèle explique 80 % des variations."),
    "MAE": (["mae", "erreur absolue"], "Erreur absolue moyenne : de combien la prédiction se trompe en "
            "moyenne, dans l'unité de la cible.", "MAE = 3 € : on se trompe de 3 € en moyenne."),
    "RMSE": (["rmse", "erreur quadratique"], "Comme la MAE, mais les grosses erreurs comptent davantage.",
             "Si RMSE est bien plus grand que MAE, il y a quelques très grosses erreurs."),
    "Exactitude": (["exactitude", "accuracy"], "La part de prédictions correctes. Trompeuse si une catégorie "
                   "est très majoritaire.", "95 % de « Oui » : prédire toujours « Oui » donne 95 %."),
    "Précision": (["precision"], "Quand le modèle annonce une catégorie, à quelle fréquence a-t-il raison ?",
                  "Il annonce 10 pannes, 8 sont réelles : précision = 80 %."),
    "Rappel": (["rappel", "recall"], "Parmi les vrais cas d'une catégorie, combien le modèle en retrouve-t-il ?",
               "20 vraies pannes, il en trouve 15 : rappel = 75 %."),
    "F1": (["f1", "f-score", "f score"], "L'équilibre entre précision et rappel (0 = nul, 1 = parfait).",
           "Précision 0,8 et rappel 0,6 donnent F1 ≈ 0,69."),
    "Matrice de confusion": (["matrice de confusion", "confusion"],
                             "Un tableau qui croise la vraie catégorie (lignes) et la catégorie prédite (colonnes). "
                             "La diagonale = les bonnes réponses.", "Combien de vraies pannes ont été ratées ?"),
    "Surapprentissage": (["surapprentissage", "sur-apprentissage", "overfitting", "par coeur"],
                         "Le modèle apprend « par cœur » ses données d'entraînement et se trompe sur les nouvelles.",
                         "98 % sur ce qu'il a appris, 70 % sur des cas nouveaux."),
    "Fuite de données": (["fuite"], "Une colonne qui contient déjà la réponse : le modèle paraît excellent mais "
                         "serait inutile en pratique.", "Prédire « Admis » avec la moyenne qui sert à le décider."),
    "Validation croisée": (["validation croisee", "cross validation", "pli"],
                           "On découpe les données d'entraînement en 5 parts ; on apprend sur 4 et on teste sur la "
                           "5e, cinq fois. Le score est plus stable qu'avec un seul essai.",
                           "F1 = 0,80 ± 0,05 sur les 5 essais."),
    "Importance par permutation": (["importance", "permutation"],
                                   "On mélange une colonne au hasard et on mesure la baisse du score : grosse "
                                   "baisse = colonne importante pour le modèle. Ce n'est pas une causalité.",
                                   "Mélanger « Vibration » fait chuter le F1 de 0,2."),
    "Classification": (["classification"], "Prédire une catégorie (Oui/Non, type de client...).",
                       "Prédire si une machine tombera en panne."),
    "Régression": (["regression"], "Prédire un nombre (prix, consommation...).", "Prédire le chiffre d'affaires."),
    "Régularisation": (["regularisation", "ridge", "lasso", "penalite"],
                       "Une pénalité ajoutée pendant l'apprentissage pour garder des coefficients petits : le modèle "
                       "colle moins aux détails des données d'entraînement et se trompe moins sur des données nouvelles. "
                       "Plus alpha est grand, plus la pénalité est forte (Lasso peut mettre des coefficients à 0).",
                       "Ridge avec alpha = 10 : coefficients plus petits, un peu moins bon à l'entraînement, meilleur "
                       "en validation croisée."),
    "Descente de gradient": (["descente de gradient", "gradient", "pas d'apprentissage", "taux d'apprentissage"],
                             "Une méthode qui trouve les coefficients pas à pas : à chaque itération, on les déplace un "
                             "peu dans la direction qui fait baisser l'erreur. Un pas trop grand fait diverger "
                             "l'erreur, un pas trop petit rend l'apprentissage très lent.",
                             "Pas = 0,1 : l'erreur baisse à chaque itération puis se stabilise au minimum."),
    "Référence naïve": (["reference naive", "naive", "baseline"],
                        "Un « modèle » qui ne regarde rien : il répond toujours la catégorie la plus fréquente ou "
                        "la moyenne. Un vrai modèle doit faire mieux.", "Toujours répondre « Oui »."),
}

# Les graphiques 3D et multi-variables ont aussi leur mini-cours (textes dans modules/graphiques_avances.py)
SYNONYMES_GRAPHIQUES = {
    "nuage3d": ["nuage 3d", "nuage de points 3d", "scatter 3d"], "surface": ["graphique en surface", "tapis 3d"],
    "bulles": ["bulles animees", "graphique a bulles"], "matrice": ["matrice de nuages", "scatter matrix"],
    "paralleles": ["coordonnees paralleles"], "densite": ["densite 2d", "carte de densite"], "radar": ["radar"],
    "treemap": ["treemap"], "sunburst": ["sunburst"], "sankey": ["sankey", "diagramme de flux"],
}
LEXIQUE.update({graphiques_avances.TYPES_AVANCES[t]: (synonymes, " ".join(graphiques_avances.COURS[t][:2]),
                                                     f"Piège : {graphiques_avances.COURS[t][2]}")
                for t, synonymes in SYNONYMES_GRAPHIQUES.items()})

TERMES = list(LEXIQUE)


def trouver_terme(texte: str) -> str | None:
    """Le terme du lexique cité dans la phrase (la façon de le dire la plus longue l'emporte)."""
    phrase = normaliser(texte)
    trouves = [(len(alias), terme) for terme, (alias_liste, _, _) in LEXIQUE.items() for alias in alias_liste
               if re.search(r"(?<!\w)" + re.escape(alias), phrase)]
    return max(trouves)[1] if trouves else None


def colonne_numerique(texte: str, df: pd.DataFrame, objectif: dict | None) -> str | None:
    """La colonne de nombres dont parle l'utilisateur, sinon celle du but, sinon la première."""
    candidates = [c for c in colonnes_mentionnees(texte, df) if role_colonne(df[c]) == "nombre"]
    if objectif:
        candidates += [c for c in objectif["colonnes"] if c in df.columns and role_colonne(df[c]) == "nombre"]
    candidates += [c for c in df.columns if role_colonne(df[c]) == "nombre"]
    return candidates[0] if candidates else None


def valeur_dans_les_donnees(terme: str, texte: str, df: pd.DataFrame | None, objectif: dict | None,
                            resultats: dict | None) -> str | None:
    """La valeur réelle du terme dans TES données, calculée par pandas ou scikit-learn."""
    if df is not None:
        colonne = colonne_numerique(texte, df, objectif)
        if terme in ("Moyenne", "Médiane") and colonne:
            serie = df[colonne]
            return (f"« {colonne} » : médiane = {nombre(serie.median())}, moyenne = {nombre(serie.mean())}. "
                    + ("Elles sont proches : peu de valeurs extrêmes." if abs(serie.mean() - serie.median())
                       <= 0.1 * serie.std() else "Elles diffèrent : des valeurs extrêmes tirent la moyenne."))
        if terme in ("IQR", "Valeur aberrante") and colonne:
            # On préfère une colonne qui contient vraiment des valeurs aberrantes
            avec = [c for c in df.columns if bornes_iqr(df[c]) is not None and masque_aberrantes(df[c]).any()]
            if colonne not in colonnes_mentionnees(texte, df) and avec:
                colonne = avec[0]
            bornes = bornes_iqr(df[colonne])
            if bornes:
                q1, q3 = df[colonne].quantile([0.25, 0.75])
                return (f"« {colonne} » : Q1 = {nombre(q1)}, Q3 = {nombre(q3)}, IQR = {nombre(q3 - q1)}. Valeurs "
                        f"normales entre {nombre(bornes[0])} et {nombre(bornes[1])} : "
                        f"{int(masque_aberrantes(df[colonne]).sum())} valeur(s) aberrante(s).")
        if terme == "Valeur manquante":
            vides = df.isna().sum()
            if vides.sum() == 0:
                return "Aucune cellule vide dans tes données actuelles."
            return f"{int(vides.sum())} cellule(s) vide(s), surtout dans « {vides.idxmax()} » ({int(vides.max())})."
        if terme == "Doublon":
            return f"{int(df.duplicated().sum())} ligne(s) en double dans tes données actuelles."
        if terme == "Score qualité":
            score = calculer_score(df, detecter_problemes(df))
            return (f"Score = {score['score']}/100 (complétude {nombre(score['completude'])}, unicité "
                    f"{nombre(score['unicite'])}, cohérence {nombre(score['coherence'])}).")
        if terme == "Corrélation":
            nombres = [c for c in colonnes_mentionnees(texte, df) if role_colonne(df[c]) == "nombre"]
            if objectif and objectif["type"] == "relation":
                nombres += objectif["colonnes"]
            nombres += colonnes_quantites(df)
            nombres = list(dict.fromkeys(nombres))
            if len(nombres) >= 2:
                a, b = nombres[:2]
                return f"Corrélation entre « {a} » et « {b} » : {nombre(df[a].corr(df[b]))}."
    if resultats is not None:
        meilleur = modele_par_cle(resultats, resultats["meilleur"])
        reference = modele_par_cle(resultats, "reference")
        if terme in meilleur["metriques"]:
            return (f"Ton modèle « {meilleur['nom']} » obtient {terme} = {nombre(meilleur['metriques'][terme])} "
                    f"(référence naïve : {nombre(reference['metriques'][terme])}).")
        if terme == "Surapprentissage":
            return (f"« {meilleur['nom']} » : {nombre(meilleur['score_entrainement'])} sur ce qu'il a appris, "
                    f"{nombre(meilleur['cv_moyenne'])} sur des données nouvelles (validation croisée).")
        if terme == "Validation croisée":
            return f"« {meilleur['nom']} » : {nombre(meilleur['cv_moyenne'])} ± {nombre(meilleur['cv_ecart'])}."
        if terme == "Matrice de confusion" and resultats["tache"] == "classification":
            return " ".join(phrases_matrice_confusion(resultats["y_test"], meilleur["predictions_test"],
                                                      resultats["classes"]))
        if terme == "Importance par permutation":
            top = resultats["importances"].head(3)
            return "Colonnes les plus importantes : " + ", ".join(
                f"« {c} » ({nombre(v)})" for c, v in zip(top["Colonne"], top["Importance"])) + "."
    return None


def cours(terme: str, texte: str = "", df: pd.DataFrame | None = None, objectif: dict | None = None,
          resultats: dict | None = None) -> str:
    """Mini-cours en Markdown : définition, exemple, et la valeur dans tes données."""
    _, definition, exemple = LEXIQUE[terme]
    texte_cours = f"**{terme}** — {definition}\n\n*Exemple :* {exemple}"
    valeur = valeur_dans_les_donnees(terme, texte, df, objectif, resultats)
    if valeur:
        texte_cours += f"\n\n*Dans tes données :* {valeur}"
    elif terme in ("R²", "MAE", "RMSE", "Exactitude", "Précision", "Rappel", "F1", "Surapprentissage"):
        texte_cours += "\n\n*Entraîne un modèle (page Machine Learning) pour voir ta propre valeur.*"
    return texte_cours


# ---------------------------------------------------------------------------
# Dashboard en une phrase
# ---------------------------------------------------------------------------

def dashboard_depuis_phrase(phrase: str, df: pd.DataFrame, objectif: dict | None) -> dict:
    """
    Paramètres de l'action construire_dashboard, à partir d'une phrase comme
    « un dashboard du chiffre d'affaires par région et son évolution par mois ».
    """
    mentionnees = colonnes_mentionnees(phrase, df)
    nombres = [c for c in mentionnees if role_colonne(df[c]) == "nombre"]
    categories = [c for c in mentionnees if role_colonne(df[c]) == "categorie"]
    dates = [c for c in mentionnees if role_colonne(df[c]) == "date"]
    if not nombres:
        nombres = [c for c in (objectif["colonnes"] if objectif else []) if c in colonnes_quantites(df)] \
            or colonnes_quantites(df)[:1]
    if not categories and not dates:
        categories = [c for c in (objectif["colonnes"] if objectif else []) if c in colonnes_categories(df)] \
            or colonnes_categories(df)[:1]

    calcul = "moyenne" if contient(phrase, ["moyen"]) else "nombre" if contient(phrase, ["nombre", "combien"]) \
        else "somme"
    valeur = nombres[0] if nombres else None
    agregation = calcul if valeur else "nombre"

    kpis = [{"colonne": None, "calcul": "nombre", "libelle": "Nombre de lignes"}]
    for colonne in nombres[:2]:
        kpis.append({"colonne": colonne, "calcul": "somme" if calcul == "nombre" else calcul})

    graphiques = []
    for categorie in categories[:2]:
        repartition = contient(phrase, ["repartition", "part", "camembert", "proportion"])
        genre = "camembert" if repartition and df[categorie].nunique() <= 6 else "barres"
        graphiques.append({"type": genre, "x": categorie, "y": valeur, "agregation": agregation, "tri": "decroissant"})
    if dates or contient(phrase, MOTS_BUT["evolution"]):
        date = (dates or [c for c in df.columns if role_colonne(df[c]) == "date"] or [None])[0]
        if date:
            periode = "annee" if contient(phrase, ["annee", "annuel", "par an"]) else \
                "jour" if contient(phrase, ["jour", "quotidien"]) else "mois"
            graphiques.append({"type": "lignes", "x": date, "y": valeur, "agregation": agregation, "periode": periode})
    if len(nombres) >= 2 and contient(phrase, MOTS_BUT["relation"]):
        graphiques.append({"type": "nuage", "x": nombres[0], "y": nombres[1]})
    if not graphiques and valeur:
        graphiques.append({"type": "histogramme", "x": valeur, "y": None})

    titre = phrase.strip().rstrip(".")[:80] or "Mon dashboard"
    return {"titre": titre[0].upper() + titre[1:], "kpis": kpis, "graphiques": graphiques}


AIDE_SANS_IA = ("Je suis en **mode sans IA** : je ne comprends pas encore les questions libres, mais je sais :\n"
                "- expliquer un terme : « explique-moi la médiane », « c'est quoi le R² ? »\n"
                "- construire un dashboard : « un dashboard du chiffre d'affaires par région »\n"
                "- te guider avec les boutons **Montre-moi** et **Fais-le pour moi**.")
