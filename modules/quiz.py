"""
Mode Quiz : des questions générées à partir des données de l'utilisateur, corrigées automatiquement.
Ce module ne dépend PAS de Streamlit.

Règle d'or : chaque bonne réponse est CALCULÉE ici, par pandas ou scikit-learn. L'IA (facultative) peut
seulement reformuler l'énoncé et l'explication ; un texte reformulé qui change un chiffre est refusé.

Une question est un simple dictionnaire :
    {"id": "moyenne_max|Région|CA", "theme": "chiffres", "niveau": "debutant", "format": "qcm",
     "enonce": "...", "options": ["Nord", "Sud", "Est"], "bonne": "Nord",     # qcm et vrai / faux
     "tolerance": None,                                                       # format « nombre » : écart accepté
     "explication": "Moyenne par région (pandas) : Nord 12,5 ; Sud 10 ...",  # le calcul expliqué
     "terme": "Moyenne",                     # mini-cours affiché si la réponse est fausse (ou None)
     "graphique": None,                      # définition de graphique à afficher avec la question (ou None)
     "montrer": {"etape": "visualisation", "action": {...}},   # « Montre-moi comment trouver la réponse »
     "parametres": {...}}                    # les colonnes et valeurs utilisées (pour vérifier le calcul)

Formats : « qcm » (une seule bonne réponse), « nombre » (réponse numérique, avec tolérance), « vrai_faux ».
Règles des QCM, contrôlées par verifier_question : la bonne réponse est dans les options, une seule fois ;
elle n'est JAMAIS plus longue que les autres options ; les options sont mélangées ; les mauvaises réponses
viennent des vraies données (autres catégories, autres colonnes) ; pas d'égalité (sinon la question est écartée).
"""

import json
import random
import re

import numpy as np
import pandas as pd

from modules.graphiques import TYPES_GRAPHIQUES, suggerer_graphique
from modules.ml import NOM_SCORE, alerte_surapprentissage, cible_par_defaut, detecter_fuites, detecter_tache, modele_par_cle
from modules.qualite import detecter_problemes
from modules.types_colonnes import role_colonne

NIVEAUX = {"debutant": "Débutant", "intermediaire": "Intermédiaire", "avance": "Avancé"}
THEMES = {"chiffres": "Lecture de chiffres", "graphique": "Lecture de graphiques", "methode": "Méthode",
          "ml": "Machine Learning", "concept": "Concepts"}
FORMATS = {"qcm": "Choix multiple", "nombre": "Réponse numérique", "vrai_faux": "Vrai ou faux"}
VRAI_FAUX = ["Vrai", "Faux"]
MAX_CATEGORIES = 12        # au-delà, une colonne n'est pas utilisée pour un QCM sur ses catégories
MAX_PAR_GENERATEUR = 3     # questions d'un même générateur (avec des colonnes différentes)
NB_OPTIONS = 4


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------

def nb(valeur: float, decimales: int = 2) -> str:
    """12345.678 -> « 12 345,68 » (zéros inutiles retirés)."""
    valeur = round(float(valeur), decimales) + 0.0   # + 0.0 : évite d'écrire « -0 »
    texte = f"{valeur:,.{decimales}f}".replace(",", " ").replace(".", ",")
    return texte.rstrip("0").rstrip(",") if "," in texte else texte


def lire_nombre(texte) -> float | None:
    """« 12,5 », « 1 234.5 » ou « 75 % » -> nombre ; None si ce n'est pas un nombre."""
    if isinstance(texte, (int, float)) and not isinstance(texte, bool):
        return float(texte)
    try:
        return float(str(texte).replace(" ", "").replace(" ", "").replace(" ", "").replace("%", "")
                     .replace(",", "."))
    except ValueError:
        return None


def ecart_net(a: float, b: float) -> bool:
    """Deux valeurs assez différentes pour qu'il n'y ait pas de doute (pas d'égalité ni de quasi-égalité)."""
    return abs(a - b) > max(1e-9, 0.01 * max(abs(a), abs(b)))


def colonnes_nombres(df: pd.DataFrame, roles: dict) -> list[str]:
    return [c for c in df.columns if roles[c] == "nombre" and df[c].nunique() > 1]


def colonnes_categories(df: pd.DataFrame, roles: dict) -> list[str]:
    """Catégories utilisables dans un QCM : de 2 à 12 valeurs (non vides)."""
    return [c for c in df.columns if roles[c] == "categorie" and 2 <= df[c].nunique() <= MAX_CATEGORIES]


def options_qcm(bonne: str, candidats: list[str], rng: random.Random, nombre: int = NB_OPTIONS) -> list[str] | None:
    """
    Les options d'un QCM : la bonne réponse et des mauvaises réponses tirées des vraies données (candidats,
    du plus plausible au moins plausible). On ne garde que des mauvaises réponses AU MOINS aussi longues que
    la bonne : la longueur ne trahit jamais la réponse. Renvoie None s'il y en a moins de 2.
    """
    autres, vus = [], {bonne.strip().casefold()}
    for candidat in candidats:
        texte = str(candidat).strip()
        # Écartée si elle ne diffère de la bonne réponse (ou d'une autre option) que par les espaces ou les majuscules
        if texte and texte.casefold() not in vus and len(texte) >= len(bonne):
            autres.append(texte)
            vus.add(texte.casefold())
    if len(autres) < 2:
        return None
    options = [bonne] + autres[:nombre - 1]
    rng.shuffle(options)
    return options


def question(id_, theme, niveau, format_, enonce, bonne, explication, options=None, tolerance=None, terme=None,
             graphique=None, montrer=None, parametres=None) -> dict:
    return {"id": id_, "theme": theme, "niveau": niveau, "format": format_, "enonce": enonce,
            "options": options if format_ != "vrai_faux" else list(VRAI_FAUX), "bonne": bonne, "tolerance": tolerance,
            "explication": explication, "terme": terme, "graphique": graphique, "montrer": montrer,
            "parametres": parametres or {}}


def montrer_graphique(definition: dict) -> dict:
    return {"etape": "visualisation", "action": {"nom": "definir_graphique", "parametres": {"definition": definition}}}


def couples(liste_a: list, liste_b: list, rng: random.Random) -> list[tuple]:
    """Toutes les paires (a, b), mélangées : chaque quiz utilise des colonnes différentes."""
    paires = [(a, b) for a in liste_a for b in liste_b if a != b]
    rng.shuffle(paires)
    return paires


# ---------------------------------------------------------------------------
# Lecture de chiffres
# ---------------------------------------------------------------------------

def q_moyenne_max(df, ctx):
    for categorie, valeur in couples(ctx["categories"], ctx["nombres"], ctx["rng"]):
        moyennes = df.groupby(categorie)[valeur].mean().dropna().sort_values(ascending=False)
        if len(moyennes) < 3 or not ecart_net(moyennes.iloc[0], moyennes.iloc[1]):
            continue   # égalité (ou presque) en tête : question ambiguë
        bonne = str(moyennes.index[0])
        options = options_qcm(bonne, [str(c) for c in moyennes.index[1:]], ctx["rng"])
        if options:
            detail = " ; ".join(f"{c} : {nb(v)}" for c, v in moyennes.head(5).items())
            yield question(f"moyenne_max|{categorie}|{valeur}", "chiffres", "debutant", "qcm",
                           f"Quelle valeur de « {categorie} » a la MOYENNE de « {valeur} » la plus élevée ? "
                           "(les cellules vides sont ignorées)", bonne,
                           f"Moyenne de « {valeur} » pour chaque « {categorie} », calculée par pandas "
                           f"(groupby puis mean) : {detail}. La plus élevée : « {bonne} ».", options, terme="Moyenne",
                           montrer=montrer_graphique({"type": "barres", "x": categorie, "y": valeur,
                                                      "agregation": "moyenne", "tri": "decroissant"}),
                           parametres={"categorie": categorie, "valeur": valeur})


def q_lignes_seuil(df, ctx):
    for valeur in ctx["rng"].sample(ctx["nombres"], len(ctx["nombres"])):
        serie = df[valeur].dropna()
        mediane = float(serie.median())
        # Un seuil « rond » proche de la médiane (2 chiffres significatifs) ; s'il est égal à une valeur,
        # on prend le milieu entre deux valeurs voisines : « strictement supérieur » ne laisse alors aucun doute
        seuil = float(f"{mediane:.2g}")
        if (serie == seuil).any():
            uniques = np.sort(serie.unique())
            plus_grandes = uniques[uniques > seuil]
            if not len(plus_grandes):
                continue
            seuil = round((seuil + plus_grandes[0]) / 2, 4)
            if (serie == seuil).any():
                continue
        compte = int((serie > seuil).sum())
        if 0 < compte < len(serie):
            yield question(f"lignes_seuil|{valeur}", "chiffres", "debutant", "nombre",
                           f"Combien de lignes ont « {valeur} » STRICTEMENT supérieur à {nb(seuil, 4)} ? "
                           "(les cellules vides ne comptent pas)", compte,
                           f"pandas compte les lignes où « {valeur} » > {nb(seuil, 4)} : (df[colonne] > seuil).sum() "
                           f"= {compte} ligne(s), sur {len(serie)} lignes remplies.", tolerance=0,
                           montrer=montrer_graphique({"type": "histogramme", "x": valeur}),
                           parametres={"valeur": valeur, "seuil": seuil})


def q_plus_manquants(df, ctx):
    manquants = df.isna().sum().sort_values(ascending=False)
    if manquants.iloc[0] == 0 or (len(manquants) > 1 and manquants.iloc[0] == manquants.iloc[1]):
        return   # aucune cellule vide, ou égalité en tête
    bonne = str(manquants.index[0])
    options = options_qcm(bonne, [str(c) for c in manquants.index[1:]], ctx["rng"])
    if options:
        detail = " ; ".join(f"{c} : {int(v)}" for c, v in manquants.head(4).items())
        yield question("plus_manquants", "chiffres", "debutant", "qcm",
                       "Quelle colonne contient le PLUS de cellules vides ?", bonne,
                       f"Cellules vides par colonne (pandas : df.isna().sum()) : {detail}.", options,
                       terme="Valeur manquante", montrer={"etape": "qualite", "action": {
                           "nom": "aller_a_la_page", "parametres": {"page": "qualite"}}})


def q_doublons(df, ctx):
    nombre = int(df.duplicated().sum())
    yield question("doublons", "chiffres", "debutant", "vrai_faux",
                   "Vrai ou faux : le fichier contient au moins une ligne en double (copie exacte d'une autre ligne).",
                   "Vrai" if nombre else "Faux",
                   f"pandas compte les lignes identiques à une ligne précédente (df.duplicated().sum()) : {nombre}.",
                   terme="Doublon", montrer={"etape": "qualite", "action": {
                       "nom": "aller_a_la_page", "parametres": {"page": "qualite"}}}, parametres={"nombre": nombre})


def q_mediane(df, ctx):
    for valeur in ctx["rng"].sample(ctx["nombres"], len(ctx["nombres"])):
        mediane = float(df[valeur].median())
        etendue = float(df[valeur].max() - df[valeur].min())
        yield question(f"mediane|{valeur}", "chiffres", "intermediaire", "nombre",
                       f"Quelle est la MÉDIANE de « {valeur} » ? (arrondis à 2 décimales ; cellules vides ignorées)",
                       round(mediane, 2), f"pandas range les {df[valeur].notna().sum()} valeurs remplies et prend celle "
                       f"du milieu (df[colonne].median()) : {nb(mediane, 4)}.",
                       tolerance=max(0.01, round(0.005 * etendue, 4)), terme="Médiane",
                       montrer=montrer_graphique({"type": "boite", "x": valeur}), parametres={"valeur": valeur})


def q_moyenne_mediane(df, ctx):
    for valeur in ctx["rng"].sample(ctx["nombres"], len(ctx["nombres"])):
        moyenne, mediane, ecart_type = df[valeur].mean(), df[valeur].median(), df[valeur].std()
        if not ecart_type or abs(moyenne - mediane) < 0.05 * ecart_type:
            continue   # trop proches : la réponse serait discutable
        yield question(f"moyenne_mediane|{valeur}", "chiffres", "intermediaire", "vrai_faux",
                       f"Vrai ou faux : la moyenne de « {valeur} » est plus grande que sa médiane.",
                       "Vrai" if moyenne > mediane else "Faux",
                       f"pandas : moyenne = {nb(moyenne)}, médiane = {nb(mediane)}. "
                       + ("Quelques grandes valeurs tirent la moyenne vers le haut." if moyenne > mediane else
                          "Quelques petites valeurs tirent la moyenne vers le bas."),
                       terme="Médiane", montrer=montrer_graphique({"type": "boite", "x": valeur}),
                       parametres={"valeur": valeur})


def q_aberrantes(df, ctx):
    for valeur in ctx["rng"].sample(ctx["nombres"], len(ctx["nombres"])):
        serie = df[valeur].dropna()
        q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        compte = int(((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).sum())
        yield question(f"aberrantes|{valeur}", "chiffres", "avance", "nombre",
                       f"Avec la règle de l'IQR (en dehors de [Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR]), combien de valeurs "
                       f"de « {valeur} » sont aberrantes ?", compte,
                       f"pandas : Q1 = {nb(q1)}, Q3 = {nb(q3)}, IQR = {nb(iqr)} ; bornes [{nb(q1 - 1.5 * iqr)} ; "
                       f"{nb(q3 + 1.5 * iqr)}] ; {compte} valeur(s) en dehors.", tolerance=0, terme="IQR",
                       montrer=montrer_graphique({"type": "boite", "x": valeur}), parametres={"valeur": valeur})


def q_correlation(df, ctx):
    nombres = ctx["nombres"]
    if len(nombres) < 3:
        return
    paires = []
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            r = df[[a, b]].dropna().corr().iloc[0, 1]
            if not np.isnan(r):
                paires.append((abs(r), r, a, b))
    paires.sort(reverse=True)
    if len(paires) < 3 or not ecart_net(paires[0][0], paires[1][0]) or paires[0][0] - paires[1][0] < 0.03:
        return
    textes = [f"{a} et {b}" for _, _, a, b in paires]
    options = options_qcm(textes[0], textes[1:], ctx["rng"])
    if options:
        detail = " ; ".join(f"{a} / {b} : {nb(r)}" for _, r, a, b in paires[:4])
        yield question("correlation", "chiffres", "avance", "qcm",
                       "Quelle paire de colonnes est la plus CORRÉLÉE (corrélation la plus éloignée de 0, en positif "
                       "ou en négatif) ?", textes[0],
                       f"Corrélations calculées par pandas (df.corr()) : {detail}.", options, terme="Corrélation",
                       montrer=montrer_graphique({"type": "chaleur"}),
                       parametres={"paire": [paires[0][2], paires[0][3]]})


# ---------------------------------------------------------------------------
# Lecture de graphiques
# ---------------------------------------------------------------------------

def q_graphique_barres(df, ctx):
    """Barres = nombre de lignes par catégorie : toujours pertinent (additionner des % ou des notes ne le serait pas)."""
    for categorie in ctx["rng"].sample(ctx["categories"], len(ctx["categories"])):
        comptes = df[categorie].value_counts()          # les cellules vides ne forment pas de barre
        if len(comptes) < 3 or comptes.iloc[0] == comptes.iloc[1]:
            continue
        bonne = str(comptes.index[0])
        options = options_qcm(bonne, [str(c) for c in comptes.index[1:]], ctx["rng"])
        if options:
            definition = {"type": "barres", "x": categorie, "y": None, "tri": "aucun"}
            yield question(f"graphique_barres|{categorie}", "graphique", "debutant", "qcm",
                           "Sur ce graphique, quelle barre est la plus HAUTE ?", bonne,
                           f"Chaque barre compte les lignes de sa catégorie de « {categorie} » (pandas : "
                           f"value_counts). La plus haute : « {bonne} » ({comptes.iloc[0]} lignes), devant "
                           f"« {comptes.index[1]} » ({comptes.iloc[1]} lignes).", options, graphique=definition,
                           montrer=montrer_graphique(definition), parametres={"categorie": categorie})


def q_graphique_boites(df, ctx):
    for categorie, valeur in couples(ctx["categories"], ctx["nombres"], ctx["rng"]):
        medianes = df.groupby(categorie)[valeur].median().dropna().sort_values(ascending=False)
        if len(medianes) < 3 or not ecart_net(medianes.iloc[0], medianes.iloc[1]):
            continue
        bonne = str(medianes.index[0])
        options = options_qcm(bonne, [str(c) for c in medianes.index[1:]], ctx["rng"])
        if options:
            definition = {"type": "boite", "x": categorie, "y": valeur}
            yield question(f"graphique_boites|{categorie}|{valeur}", "graphique", "intermediaire", "qcm",
                           "Sur ce graphique (boîtes à moustaches), quelle boîte a la MÉDIANE la plus élevée ? "
                           "(le trait à l'intérieur de la boîte)", bonne,
                           f"Le trait de chaque boîte est la médiane de « {valeur} » (pandas : groupby puis median) : "
                           + " ; ".join(f"{c} : {nb(v)}" for c, v in medianes.head(4).items()) + ".",
                           options, terme="Médiane", graphique=definition, montrer=montrer_graphique(definition),
                           parametres={"categorie": categorie, "valeur": valeur})


def q_graphique_nuage(df, ctx):
    for a, b in couples(ctx["nombres"], ctx["nombres"], ctx["rng"]):
        r = df[[a, b]].dropna().corr().iloc[0, 1]
        if np.isnan(r) or abs(r) < 0.3:
            continue   # pas de tendance nette : la réponse serait discutable
        definition = {"type": "nuage", "x": a, "y": b}
        yield question(f"graphique_nuage|{a}|{b}", "graphique", "avance", "vrai_faux",
                       f"Vrai ou faux : sur ce nuage de points, « {b} » a tendance à AUGMENTER quand « {a} » augmente.",
                       "Vrai" if r > 0 else "Faux",
                       f"La corrélation entre les deux colonnes (pandas) vaut {nb(r)} : "
                       + ("positive, les points montent vers la droite." if r > 0 else
                          "négative, les points descendent vers la droite."),
                       terme="Corrélation", graphique=definition, montrer=montrer_graphique(definition),
                       parametres={"x": a, "y": b})
        return


# ---------------------------------------------------------------------------
# Méthode
# ---------------------------------------------------------------------------

def q_quel_graphique(df, ctx):
    paires = couples(ctx["categories"] + ctx["dates"], ctx["nombres"], ctx["rng"]) + \
        couples(ctx["nombres"], ctx["nombres"], ctx["rng"])[:2]
    for x, y in paires:
        type_g, raison = suggerer_graphique(df, x, y)
        bonne = TYPES_GRAPHIQUES[type_g]
        autres = [TYPES_GRAPHIQUES[t] for t in ("barres", "lignes", "nuage", "histogramme", "boite", "camembert",
                                                "chaleur") if t != type_g]
        options = options_qcm(bonne, ctx["rng"].sample(autres, len(autres)), ctx["rng"])
        if options:
            yield question(f"quel_graphique|{x}|{y}", "methode", "debutant", "qcm",
                           f"Quel graphique convient le mieux pour montrer « {y} » selon « {x} » ?", bonne,
                           f"« {x} » est une {'date' if ctx['roles'][x] == 'date' else 'catégorie' if ctx['roles'][x] == 'categorie' else 'colonne de nombres'} "
                           f"et « {y} » une colonne de nombres. {raison}", options,
                           montrer=montrer_graphique({"type": type_g, "x": x, "y": y}), parametres={"x": x, "y": y})


# Problème détecté par la page Qualité (son type) -> opération de la page Préparation qui le corrige
OPERATIONS = {"Lignes en double": "Supprimer les doublons", "Valeurs manquantes": "Valeurs manquantes",
              "Textes incohérents": "Harmoniser les textes", "Valeurs aberrantes": "Valeurs aberrantes",
              "Nombres écrits en texte": "Changer le type d'une colonne",
              "Colonne constante": "Supprimer une colonne"}
TERMES_PROBLEMES = {"Lignes en double": "Doublon", "Valeurs manquantes": "Valeur manquante",
                    "Valeurs aberrantes": "Valeur aberrante"}


def etape_pour(probleme: dict) -> dict:
    """L'étape de préparation qui corrige ce problème (pour les flèches de « Montre-moi »)."""
    colonne = probleme["colonne"]
    return {"Lignes en double": {"action": "supprimer_doublons"},
            "Valeurs manquantes": {"action": "valeurs_manquantes", "colonne": colonne, "methode": "supprimer"},
            "Textes incohérents": {"action": "harmoniser_texte", "colonne": colonne, "casse": "plus_frequente"},
            "Valeurs aberrantes": {"action": "valeurs_aberrantes", "colonne": colonne, "methode": "plafonner"},
            "Nombres écrits en texte": {"action": "changer_type", "colonne": colonne, "nouveau_type": "nombre"},
            "Colonne constante": {"action": "supprimer_colonne", "colonne": colonne},
            }[probleme["type"]]


def q_preparation(df, ctx):
    problemes = [p for p in detecter_problemes(df) if p["type"] in OPERATIONS]
    ctx["rng"].shuffle(problemes)
    vus = set()
    for probleme in problemes:
        if probleme["type"] in vus:
            continue   # un seul exemple par type de problème
        vus.add(probleme["type"])
        bonne = OPERATIONS[probleme["type"]]
        autres = sorted(set(OPERATIONS.values()) - {bonne})
        options = options_qcm(bonne, ctx["rng"].sample(autres, len(autres)), ctx["rng"])
        if options:
            ou = f" dans « {probleme['colonne']} »" if probleme["colonne"] else ""
            yield question(f"preparation|{probleme['type']}|{probleme['colonne']}", "methode", "intermediaire",
                           "qcm", f"La page Qualité signale : « {probleme['type']} »{ou}. Quelle opération de la page "
                           "Préparation corrige ce problème ?", bonne,
                           f"Détecté par pandas : {probleme['explication']} Correction : « {bonne} ».", options,
                           terme=TERMES_PROBLEMES.get(probleme["type"]),
                           montrer={"etape": "preparation", "action": {"nom": "appliquer_etape_preparation",
                                                                       "parametres": {"etape": etape_pour(probleme)}}},
                           parametres={"probleme": probleme["type"], "colonne": probleme["colonne"]})


def q_tache(df, ctx):
    for colonne in ctx["rng"].sample(list(df.columns), len(df.columns)):
        if df[colonne].nunique() < 2 or df[colonne].isna().all():
            continue
        tache, raison = detecter_tache(df[colonne].dropna())
        yield question(f"tache|{colonne}", "methode", "avance", "vrai_faux",
                       f"Vrai ou faux : prédire « {colonne} » est une tâche de RÉGRESSION (prédire un nombre).",
                       "Vrai" if tache == "regression" else "Faux", f"{raison} C'est donc une "
                       f"{'régression' if tache == 'regression' else 'classification'}.",
                       terme="Régression" if tache == "regression" else "Classification",
                       montrer={"etape": "machine_learning", "action": None}, parametres={"colonne": colonne})
        return


# ---------------------------------------------------------------------------
# Machine Learning (sur le modèle entraîné, s'il y en a un)
# ---------------------------------------------------------------------------

# Trois verdicts écrits avec exactement la MÊME longueur (38 caractères) : la longueur ne trahit pas la réponse
VERDICTS = {"fiable": "Fiable : nettement mieux que le hasard",
            "moyen": "Moyen : légèrement mieux que le hasard",
            "peu fiable": "Peu fiable : guère mieux que le hasard"}


def q_modele_fiable(df, ctx):
    resultats = ctx["resultats"]
    if not resultats:
        return
    textes = VERDICTS
    verdict = resultats["verdict"]
    meilleur = modele_par_cle(resultats, resultats["meilleur"])
    nom_score = NOM_SCORE[resultats["tache"]]
    options = list(textes.values())
    ctx["rng"].shuffle(options)
    yield question("modele_fiable", "ml", "avance", "qcm",
                   f"Ton modèle (« {meilleur['nom']} », pour prédire « {resultats['cible']} ») est-il fiable, et "
                   "pourquoi ?", textes[verdict["niveau"]],
                   f"Calcul de scikit-learn (le {nom_score} est mesuré sur des données que le modèle n'a pas vues). "
                   f"{verdict['explication']}", options, terme="Référence naïve",
                   montrer={"etape": "machine_learning", "action": None}, parametres={"niveau": verdict["niveau"]})


def q_importance(df, ctx):
    resultats = ctx["resultats"]
    if not resultats or resultats["importances"].empty:
        return
    importances = resultats["importances"].sort_values("Importance", ascending=False)
    if len(importances) < 3:
        return
    premiere, seconde = importances.iloc[0], importances.iloc[1]
    if premiere["Importance"] - seconde["Importance"] <= max(premiere["Écart"], 0.01):
        return   # les deux premières ne sont pas nettement séparées : ambigu
    bonne = str(premiere["Colonne"])
    options = options_qcm(bonne, [str(c) for c in importances["Colonne"].iloc[1:]], ctx["rng"])
    if options:
        yield question("importance", "ml", "avance", "qcm",
                       f"Pour ton modèle, quelle colonne est la plus IMPORTANTE (importance par permutation) ?", bonne,
                       "scikit-learn mélange chaque colonne et mesure la baisse du score : "
                       + " ; ".join(f"{c} : {nb(v, 3)}" for c, v in zip(importances["Colonne"].head(4),
                                                                        importances["Importance"].head(4))) + ".",
                       options, terme="Importance par permutation",
                       montrer={"etape": "machine_learning", "action": None}, parametres={"colonne": bonne})


def q_surapprentissage_modele(df, ctx):
    resultats = ctx["resultats"]
    if not resultats:
        return
    meilleur = modele_par_cle(resultats, resultats["meilleur"])
    ecart = meilleur["score_entrainement"] - meilleur["cv_moyenne"]
    if abs(ecart - 0.15) < 0.03:
        return   # trop près du seuil : discutable
    sur = alerte_surapprentissage(meilleur) is not None
    yield question("surapprentissage_modele", "ml", "avance", "vrai_faux",
                   f"Vrai ou faux : ton meilleur modèle (« {meilleur['nom']} ») est en SURAPPRENTISSAGE.",
                   "Vrai" if sur else "Faux",
                   f"Score sur les données apprises : {nb(meilleur['score_entrainement'])} ; en validation croisée : "
                   f"{nb(meilleur['cv_moyenne'])} (écart {nb(ecart)}). L'application parle de surapprentissage au-delà "
                   "d'un écart de 0,15.", terme="Surapprentissage",
                   montrer={"etape": "machine_learning", "action": None}, parametres={"ecart": ecart})


def q_fuite(df, ctx):
    roles = ctx["roles"]
    candidates = [c for c in df.columns if df[c].nunique() >= 2 and roles[c] in ("nombre", "categorie")]
    if len(candidates) < 3:
        return
    cible = cible_par_defaut(df, candidates)
    tache, _ = detecter_tache(df[cible].dropna())
    autres = [c for c in candidates if c != cible and not (roles[c] == "categorie" and df[c].nunique() > len(df) / 2)]
    fuites = detecter_fuites(df, cible, autres, tache)
    noms = [f["colonne"] for f in fuites]
    if len(noms) != 1:
        return   # aucune fuite, ou plusieurs : pas de bonne réponse unique
    bonne = noms[0]
    options = options_qcm(bonne, [c for c in autres if c not in noms], ctx["rng"])
    if options:
        yield question(f"fuite|{cible}", "ml", "avance", "qcm",
                       f"Pour prédire « {cible} », quelle colonne est une FUITE DE DONNÉES (elle donne presque "
                       "directement la réponse) ?", bonne,
                       f"Test de scikit-learn : un arbre très simple qui n'utilise QUE cette colonne. "
                       f"{fuites[0]['message']}",
                       options, terme="Fuite de données",
                       montrer={"etape": "machine_learning", "action": {"nom": "entrainer_modele",
                                                                        "parametres": {"cible": cible}}},
                       parametres={"cible": cible, "colonne": bonne})


# ---------------------------------------------------------------------------
# Concepts (avec un mini-cours si la réponse est fausse)
# ---------------------------------------------------------------------------

def q_concept_mediane(df, ctx):
    rng = ctx["rng"]
    valeurs = None
    for colonne in rng.sample(ctx["nombres"], len(ctx["nombres"])):
        uniques = df[colonne].dropna().round(1).unique()
        if len(uniques) >= 5:
            valeurs = [float(v) for v in rng.sample(list(uniques), 5)]
            break
    valeurs = valeurs or [12.0, 7.0, 15.0, 9.0, 20.0]   # fichier sans colonne de nombres : un exemple simple
    mediane = float(pd.Series(valeurs).median())
    yield question("concept_mediane", "concept", "debutant", "nombre",
                   "Quelle est la médiane de ces valeurs : " + " ; ".join(nb(v, 1) for v in valeurs) + " ?",
                   mediane, f"On range les valeurs : {' ; '.join(nb(v, 1) for v in sorted(valeurs))}. La médiane est "
                   f"celle du milieu (la 3e sur 5) : {nb(mediane, 1)} (pandas : Series.median()).",
                   tolerance=0.001, terme="Médiane", parametres={"valeurs": valeurs})


def q_concept_iqr(df, ctx):
    serie = df[ctx["nombres"][0]].dropna() if ctx["nombres"] else pd.Series([20.0, 22, 25, 28, 30, 31, 35])
    q1, q3 = round(float(serie.quantile(0.25)), 2), round(float(serie.quantile(0.75)), 2)
    if q3 == q1:
        q1, q3 = 20.0, 30.0
    borne = q3 + 1.5 * (q3 - q1)
    yield question("concept_iqr", "concept", "intermediaire", "nombre",
                   f"Q1 = {nb(q1)} et Q3 = {nb(q3)}. Au-dessus de quelle valeur une donnée est-elle aberrante "
                   "(règle de l'IQR) ?", round(borne, 4),
                   f"IQR = Q3 − Q1 = {nb(q3 - q1)}. Borne haute = Q3 + 1,5 × IQR = {nb(q3)} + 1,5 × {nb(q3 - q1)} "
                   f"= {nb(borne)}.", tolerance=max(0.01, abs(borne) * 0.005), terme="IQR",
                   parametres={"q1": q1, "q3": q3})


def q_concept_r2(df, ctx):
    options = ["Pas mieux que prédire la moyenne", "Le modèle ne fait aucune erreur de prédiction",
               "Aucune colonne n'est liée à la cible, c'est prouvé", "Le modèle prédit toujours zéro pour chaque ligne"]
    bonne = options[0]
    ctx["rng"].shuffle(options)
    yield question("concept_r2", "concept", "intermediaire", "qcm", "Un modèle de régression obtient un R² de 0. "
                   "Qu'est-ce que cela signifie ?", bonne,
                   "R² = 1 − (erreurs du modèle / erreurs d'un modèle qui prédit toujours la moyenne). R² = 0 : le "
                   "modèle se trompe autant que la moyenne, il n'apporte rien.", options, terme="R²")


def q_concept_rappel(df, ctx):
    vrais = ctx["rng"].randint(12, 40)
    trouves = ctx["rng"].randint(4, vrais - 2)
    rappel = round(100 * trouves / vrais, 1)
    yield question("concept_rappel", "concept", "intermediaire", "nombre",
                   f"Il y a {vrais} vraies pannes ; le modèle en retrouve {trouves}. Quel est son RAPPEL, en % ? "
                   "(arrondis à 0,1)", rappel,
                   f"Rappel = cas retrouvés / vrais cas = {trouves} / {vrais} = {nb(rappel, 1)} %.", tolerance=0.1,
                   terme="Rappel", parametres={"vrais": vrais, "trouves": trouves})


def q_concept_surapprentissage(df, ctx):
    rng = ctx["rng"]
    appris = rng.randint(92, 99)
    nouveau = rng.choice([rng.randint(58, 72), appris - rng.randint(1, 4)])
    sur = appris - nouveau > 15
    yield question("concept_surapprentissage", "concept", "avance", "vrai_faux",
                   f"Vrai ou faux : un modèle qui obtient {appris} % de bonnes réponses sur ses données d'entraînement "
                   f"et {nouveau} % sur des données nouvelles est en surapprentissage.", "Vrai" if sur else "Faux",
                   f"Écart = {appris} − {nouveau} = {appris - nouveau} points. "
                   + ("Il a appris « par cœur » : il se trompe beaucoup plus sur les cas nouveaux." if sur else
                      "Les deux scores sont proches : il généralise bien."),
                   terme="Surapprentissage", parametres={"appris": appris, "nouveau": nouveau})


def q_concept_regularisation(df, ctx):
    options = ["Limiter le surapprentissage", "Remplir les cellules vides automatiquement",
               "Rendre le calcul plus rapide sur les gros fichiers", "Supprimer les lignes en double du fichier"]
    bonne = options[0]
    ctx["rng"].shuffle(options)
    yield question("concept_regularisation", "concept", "avance", "qcm",
                   "À quoi sert la régularisation (Ridge, Lasso) ?", bonne,
                   "Elle pénalise les gros coefficients : le modèle colle moins aux détails des données d'entraînement "
                   "et se trompe moins sur des données nouvelles.", options, terme="Régularisation")


def q_concept_gradient(df, ctx):
    options = ["L'erreur augmente au lieu de baisser", "Le modèle trouve le minimum en une seule itération",
               "Les coefficients restent tous exactement à zéro", "Le calcul s'arrête car il manque des données"]
    bonne = options[0]
    ctx["rng"].shuffle(options)
    yield question("concept_gradient", "concept", "avance", "qcm",
                   "Descente de gradient : que se passe-t-il si le pas d'apprentissage est beaucoup trop grand ?", bonne,
                   "Chaque pas dépasse le minimum, de plus en plus loin : l'erreur grandit (la descente diverge).",
                   options, terme="Descente de gradient")


# ---------------------------------------------------------------------------
# Génération du quiz
# ---------------------------------------------------------------------------

GENERATEURS = {
    "debutant": [q_moyenne_max, q_plus_manquants, q_lignes_seuil, q_doublons, q_graphique_barres, q_quel_graphique,
                 q_concept_mediane],
    "intermediaire": [q_mediane, q_moyenne_mediane, q_graphique_boites, q_preparation, q_concept_iqr, q_concept_r2,
                      q_concept_rappel],
    "avance": [q_correlation, q_aberrantes, q_graphique_nuage, q_tache, q_modele_fiable, q_importance,
               q_surapprentissage_modele, q_fuite, q_concept_surapprentissage, q_concept_regularisation,
               q_concept_gradient],
}
ORDRE_DE_RECHANGE = {"debutant": ["intermediaire"], "intermediaire": ["debutant", "avance"],
                     "avance": ["intermediaire", "debutant"]}


def verifier_question(q: dict) -> list[str]:
    """Les défauts d'une question (liste vide = question valide). Une question avec un défaut est écartée."""
    defauts = []
    if q["format"] in ("qcm", "vrai_faux"):
        options = q["options"] or []
        if q["bonne"] not in options:
            defauts.append("la bonne réponse n'est pas dans les options")
        if len(options) != len(set(options)) or options.count(q["bonne"]) != 1:
            defauts.append("options en double")
        if q["format"] == "qcm":
            if not 3 <= len(options) <= NB_OPTIONS:
                defauts.append("un QCM a de 3 à 4 options")
            autres = [o for o in options if o != q["bonne"]]
            if autres and len(q["bonne"]) > min(len(o) for o in autres):
                defauts.append("la bonne réponse est plus longue qu'une autre option")
    else:
        if lire_nombre(q["bonne"]) is None or not np.isfinite(float(q["bonne"])) or q["tolerance"] is None:
            defauts.append("réponse numérique invalide")
    if not q["enonce"] or not q["explication"]:
        defauts.append("énoncé ou explication vide")
    return defauts


def contexte(df: pd.DataFrame, resultats: dict | None, graine: int) -> dict:
    roles = {c: role_colonne(df[c]) for c in df.columns}
    return {"roles": roles, "nombres": colonnes_nombres(df, roles), "categories": colonnes_categories(df, roles),
            "dates": [c for c in df.columns if roles[c] == "date"], "resultats": resultats,
            "rng": random.Random(graine)}


def candidates(df: pd.DataFrame, niveau: str, ctx: dict) -> list[list[dict]]:
    """Pour chaque générateur du niveau, ses questions valides (au plus MAX_PAR_GENERATEUR)."""
    groupes = []
    for generateur in GENERATEURS[niveau]:
        trouvees = []
        try:
            for q in generateur(df, ctx):
                if not verifier_question(q):
                    trouvees.append(q)
                if len(trouvees) >= MAX_PAR_GENERATEUR:
                    break
        except Exception:   # une donnée imprévue ne doit jamais empêcher le quiz : ce générateur est ignoré
            continue
        if trouvees:
            groupes.append(trouvees)
    return groupes


def generer_quiz(df: pd.DataFrame, niveau: str, nombre: int, resultats: dict | None = None, graine: int = 0) -> dict:
    """
    Renvoie {"questions": [...], "message": texte ou None}. Les questions sont prises à tour de rôle dans chaque
    générateur (variété des thèmes) ; s'il en manque, on complète avec les niveaux voisins (et on le dit).
    """
    ctx = contexte(df, resultats, graine)
    choisies, message = [], None
    for niveau_pris in [niveau] + ORDRE_DE_RECHANGE[niveau]:
        groupes = candidates(df, niveau_pris, ctx)
        ctx["rng"].shuffle(groupes)
        tour = 0
        while len(choisies) < nombre and any(tour < len(g) for g in groupes):
            for groupe in groupes:
                if tour < len(groupe) and len(choisies) < nombre and groupe[tour]["id"] not in {q["id"] for q in choisies}:
                    choisies.append(groupe[tour])
            tour += 1
        if len(choisies) >= nombre:
            break
        if niveau_pris == niveau and len(choisies) < nombre:
            message = (f"Ton fichier permet {len(choisies)} question(s) du niveau « {NIVEAUX[niveau]} » : le quiz est "
                       "complété avec des questions d'un niveau voisin.")
    if len(choisies) < nombre:
        message = f"Seulement {len(choisies)} question(s) possibles avec ce fichier (sans ambiguïté)."
    ctx["rng"].shuffle(choisies)
    return {"questions": choisies, "message": message}


# ---------------------------------------------------------------------------
# Correction et bilan
# ---------------------------------------------------------------------------

def corriger(q: dict, reponse) -> dict:
    """Renvoie {"juste": bool, "reponse": texte, "bonne": texte}. La comparaison est faite par Python."""
    if q["format"] == "nombre":
        valeur = lire_nombre(reponse)
        juste = valeur is not None and abs(valeur - float(q["bonne"])) <= q["tolerance"] + 1e-9
        bonne = nb(float(q["bonne"]), 4)
        if q["tolerance"]:
            bonne += f" (à {nb(q['tolerance'], 4)} près)"
        return {"juste": juste, "reponse": "(pas un nombre)" if valeur is None else nb(valeur, 4), "bonne": bonne}
    return {"juste": reponse == q["bonne"], "reponse": str(reponse).strip(), "bonne": q["bonne"].strip()}


def bilan(questions: list[dict], corrections: list[dict | None]) -> dict:
    """Score et points à revoir (thèmes et notions des questions ratées)."""
    faites = [(q, c) for q, c in zip(questions, corrections) if c is not None]
    justes = sum(c["juste"] for _, c in faites)
    ratees = [q for q, c in faites if not c["juste"]]
    themes = list(dict.fromkeys(THEMES[q["theme"]] for q in ratees))
    termes = list(dict.fromkeys(q["terme"] for q in ratees if q["terme"]))
    pourcentage = round(100 * justes / len(faites)) if faites else 0
    commentaire = ("Excellent : tu lis tes données comme un pro." if pourcentage >= 80 else
                   "Bien : quelques notions à consolider." if pourcentage >= 50 else
                   "Pas encore : relis les explications et les mini-cours, puis recommence.")
    return {"justes": justes, "total": len(faites), "pourcentage": pourcentage, "themes_a_revoir": themes,
            "termes_a_revoir": termes, "ratees": ratees, "commentaire": commentaire}


# ---------------------------------------------------------------------------
# Reformulation facultative par l'IA (jamais les chiffres, jamais les réponses)
# ---------------------------------------------------------------------------

CONSIGNE = """Tu reformules les énoncés et les explications d'un quiz de statistiques, en français simple et clair.

Règles absolues :
- Garde EXACTEMENT les mêmes chiffres, écrits de la même façon. N'en ajoute aucun, n'en calcule aucun.
- N'écris aucun nombre en lettres et aucune comparaison chiffrée nouvelle (« double », « deux fois plus »...).
- Garde tels quels les noms entre « » (colonnes et valeurs) et le sens exact de la question.
- Ne donne jamais la réponse dans l'énoncé.

Réponds UNIQUEMENT en JSON : {"message": "ok", "textes": {"<cle>": "<texte reformulé>", ...}}"""


def noms_cites(texte: str) -> set[str]:
    return set(re.findall(r"«\s*([^»]+?)\s*»", texte))


def reformuler(questions: list[dict], llm) -> dict:
    """
    Demande à l'IA de reformuler énoncés et explications. Chaque texte est contrôlé par Python (mêmes chiffres,
    mêmes noms entre « », aucun calcul ajouté) ; sinon l'original est gardé. Les options et les bonnes réponses
    ne sont jamais envoyées. Renvoie {"questions": copies, "refus": [...], "erreur": texte ou None}.
    """
    from modules.guide.llm_groq import ErreurLLM
    from modules.story.reformulation import verifier_phrase

    textes = {f"{i}.{champ}": q[champ] for i, q in enumerate(questions) for champ in ("enonce", "explication")}
    messages = [{"role": "system", "content": CONSIGNE},
                {"role": "user", "content": json.dumps({"textes": textes}, ensure_ascii=False)}]
    copies = [dict(q) for q in questions]
    try:
        reponse = llm(messages)
    except ErreurLLM as erreur:
        return {"questions": copies, "refus": [], "erreur": str(erreur)}
    proposes = reponse.get("textes") if isinstance(reponse, dict) and isinstance(reponse.get("textes"), dict) else {}
    refus = []
    for cle, original in textes.items():
        nouveau = proposes.get(cle)
        if nouveau is None:
            continue
        raison = verifier_phrase(original, nouveau)
        if raison is None and not noms_cites(original) <= noms_cites(nouveau):
            raison = "un nom entre « » a disparu"
        if raison is None and cle.endswith("enonce") and any(
                str(o).strip() and str(o).strip() in nouveau and str(o).strip() not in original
                for o in [copies[int(cle.split(".")[0])]["bonne"]]):
            raison = "la réponse apparaît dans l'énoncé"
        if raison:
            refus.append(f"Question {int(cle.split('.')[0]) + 1} : {raison} — texte d'origine conservé.")
        else:
            numero, champ = cle.split(".")
            copies[int(numero)][champ] = str(nouveau).strip()
            copies[int(numero)]["reformule"] = True
    return {"questions": copies, "refus": refus, "erreur": None if proposes else "L'IA n'a renvoyé aucun texte."}
