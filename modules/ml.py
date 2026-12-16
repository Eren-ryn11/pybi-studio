"""
Machine Learning : prédire une colonne à partir des autres.

Ce module ne dépend PAS de Streamlit.

Le parcours :
1. detecter_tache        : classification (prédire une catégorie) ou régression (prédire un nombre) ?
2. analyser_explicatives : quelles colonnes utiliser ? (identifiants, constantes, textes libres exclus)
   detecter_fuites       : une colonne donne-t-elle presque directement la réponse ?
3. entrainer_et_comparer : jusqu'à 11 modèles, du plus simple (référence naïve) au plus complexe,
                           évalués honnêtement sur des données jamais vues, chacun chronométré
4. predire               : appliquer le modèle à de nouvelles lignes

Le vocabulaire :
- cible      : la colonne à prédire
- explicatives (ou variables) : les colonnes utilisées pour prédire
- entraînement / test : 80 % des lignes servent à apprendre, 20 % sont mises de côté
  pour vérifier le modèle sur des cas qu'il n'a jamais vus.
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error, precision_score, r2_score,
    recall_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules.preparation import ErreurPreparation, appliquer_etape
from modules.qualite import format_nombre
from modules.types_colonnes import detecter_type, role_colonne


GRAINE = 42                 # graine fixe : mêmes résultats à chaque exécution
PART_TEST = 0.2             # 20 % des lignes réservées au test
NB_PLIS = 5                 # validation croisée en 5 parties
MIN_LIGNES = 30             # en dessous : entraînement refusé
ALERTE_LIGNES = 200         # en dessous : avertissement « peu de données »
MAX_CLASSES = 20            # au-delà : la classification n'a plus de sens
MAX_MODALITES = 30          # au-delà, un texte est considéré comme « libre » (trop de valeurs)
MAX_LIGNES_VALIDATION = 10_000   # gros fichiers : validation croisée sur un échantillon (rapidité)
SEUIL_FUITE_CLASSIFICATION = 0.97
SEUIL_FUITE_REGRESSION = 0.95
SEUIL_SURAPPRENTISSAGE = 0.15
GROS_DATASET = 20_000       # au-delà : version allégée proposée (sans les modèles lents)
MAX_LIGNES_ECHANTILLON = 5_000   # SVM, logistique L1 / ElasticNet : échantillon au-delà (leur temps explose)
BUDGET_SECONDES = 120       # garde-fou : au-delà, les modèles suivants ne sont pas entraînés
SEUIL_LENT = 30             # un modèle plus long que ça est signalé

TACHES = {"classification": "Classification (prédire une catégorie)",
          "regression": "Régression (prédire un nombre)"}

MODELES = {
    "reference": {
        "nom": "Référence naïve",
        "explication": "Ne regarde aucune colonne : prédit toujours la catégorie la plus fréquente "
                       "(classification) ou la moyenne (régression). Un vrai modèle doit faire mieux.",
    },
    "lineaire": {
        "nom": "Régression logistique / linéaire",
        "explication": "Additionne l'effet de chaque colonne, avec un poids appris pour chacune. "
                       "Simple et rapide, mais ne capte pas les effets combinés complexes.",
    },
    "polynomiale": {
        "nom": "Régression polynomiale (degré 2)",
        "aide_classification": "En classification : régression logistique sur ces mêmes termes.",
        "explication": "Une régression linéaire à laquelle on ajoute, pour les colonnes de nombres, leurs CARRÉS "
                       "(Âge²) et leurs PRODUITS deux à deux (Âge × Heures). La prédiction peut alors suivre une "
                       "courbe (monter puis redescendre) au lieu d'une droite. Plus souple, mais peut apprendre par "
                       "cœur s'il y a beaucoup de colonnes et peu de lignes.",
    },
    "ridge": {
        "nom": "Ridge (pénalité L2)",
        "aide_classification": "En classification, Ridge = régression logistique avec pénalité L2.",
        "explication": "Comme la régression linéaire, mais avec une pénalité sur la TAILLE des coefficients "
                       "(la somme de leurs carrés) : les coefficients restent petits et se partagent l'effet entre "
                       "colonnes liées. Aucun n'est mis exactement à zéro. En classification : régression logistique "
                       "avec cette même pénalité. La force de la pénalité (alpha) est choisie automatiquement.",
    },
    "lasso": {
        "nom": "Lasso (pénalité L1)",
        "aide_classification": "En classification, Lasso = régression logistique avec pénalité L1 "
                               "(solveur « saga »).",
        "explication": "Pénalité sur la somme des valeurs absolues des coefficients : elle pousse les colonnes "
                       "peu utiles à un coefficient EXACTEMENT nul. Lasso fait donc le tri tout seul et garde "
                       "les colonnes essentielles. Alpha est choisi automatiquement.",
    },
    "elasticnet": {
        "nom": "ElasticNet (L1 + L2)",
        "aide_classification": "En classification, ElasticNet = régression logistique avec pénalité elasticnet "
                               "(L1 + L2, solveur « saga »).",
        "explication": "Un mélange moitié Lasso, moitié Ridge : il peut mettre des colonnes à zéro comme Lasso, "
                       "mais garde ensemble des colonnes très liées comme Ridge (Lasso, lui, en choisit une au "
                       "hasard). Alpha est choisi automatiquement.",
    },
    "arbre": {
        "nom": "Arbre de décision",
        "explication": "Une suite de questions oui/non (« Âge > 21 ? », « Filière = Physique ? ») "
                       "menant à une réponse. Facile à comprendre ; limité ici à 5 niveaux de questions.",
    },
    "foret": {
        "nom": "Forêt aléatoire",
        "explication": "Cent arbres, chacun entraîné sur un tirage différent des données, qui votent. "
                       "Souvent le plus précis, mais moins facile à expliquer.",
    },
    "knn": {
        "nom": "K plus proches voisins (KNN)",
        "explication": "Pour un nouveau cas, cherche les K lignes qui lui ressemblent le plus parmi les données "
                       "d'entraînement et reprend leur réponse (vote ou moyenne). Il n'apprend pas de règle : "
                       "il garde les exemples en mémoire. Facile à comprendre, mais lent sur les gros fichiers.",
        "lent": True,
    },
    "boosting": {
        "nom": "Gradient Boosting",
        "explication": "De petits arbres construits l'un APRÈS l'autre : chaque nouvel arbre apprend les erreurs "
                       "qui restent (les « résidus ») et corrige un peu la prédiction. C'est une descente de "
                       "gradient où chaque pas "
                       "est un arbre ; le taux d'apprentissage dit quelle part de la correction on garde à chaque "
                       "pas. Souvent parmi les plus précis sur des tableaux, mais plus long à entraîner et peut "
                       "apprendre par cœur si on le pousse trop.",
    },
    "svm": {
        "nom": "SVM (machine à vecteurs de support)",
        "explication": "Cherche la frontière qui sépare les catégories en laissant la plus grande marge possible "
                       "(en régression : une courbe qui passe au plus près des points). Grâce au « noyau », la "
                       "frontière peut être courbe. Bon sur les petits et moyens fichiers, très lent au-delà de "
                       f"quelques milliers de lignes (entraîné sur {format_nombre(MAX_LIGNES_ECHANTILLON)} lignes au plus).",
        "lent": True,
    },
}
MODELES_LEGERS = [c for c in MODELES if c != "reference" and not MODELES[c].get("lent")]

# Modèle de base ou pénalité : explication affichée dans « Les modèles comparés »
EXPLICATION_PENALITE = (
    "**Modèle de base ou pénalité ?** La régression linéaire (ou logistique) de base cherche les poids qui collent "
    "le mieux aux données d'apprentissage, quitte à leur donner des valeurs extrêmes. Ridge, Lasso et ElasticNet "
    "ajoutent une **pénalité** (on parle de **régularisation**) qui garde les poids petits. Le modèle colle un peu "
    "moins aux données apprises, mais se trompe souvent moins sur des données **nouvelles** : il fait moins de "
    "surapprentissage. C'est surtout utile avec beaucoup de colonnes ou des colonnes liées entre elles. "
    "Lasso met en plus certains poids exactement à zéro : il **sélectionne** les colonnes utiles. "
    "En classification, ces trois modèles sont des régressions logistiques pénalisées (variables standardisées)."
)

# Modèles régularisés : la part de pénalité L1 (0 = Ridge / L2 pure, 1 = Lasso / L1 pure, entre les deux = ElasticNet)
PART_L1 = {"ridge": 0.0, "lasso": 1.0, "elasticnet": 0.5}
# Valeurs d'alpha (force de la pénalité) essayées : de 0,001 (presque aucune) à 100 (très forte)
ALPHAS = np.logspace(-3, 2, 11)

# Réglages (hyperparamètres) des nouveaux modèles : des valeurs par défaut raisonnables,
# modifiables dans le volet « Réglages avancés » de la page.
REGLAGES_DEFAUT = {
    "knn": {"voisins": 7, "poids": "uniform"},
    "boosting": {"arbres": 100, "taux": 0.1, "profondeur": 3},
    "svm": {"C": 1.0, "noyau": "rbf"},
}
POIDS_KNN = {"uniform": "Chaque voisin compte autant", "distance": "Les voisins les plus proches comptent plus"}
NOYAUX_SVM = {"rbf": "Frontière courbe (RBF)", "linear": "Frontière droite (linéaire)"}

# Métrique principale : sert à la validation croisée, au choix du meilleur modèle et à l'importance.
SCORE_PRINCIPAL = {"classification": "f1_macro", "regression": "r2"}
NOM_SCORE = {"classification": "F1", "regression": "R²"}

EXPLICATIONS_METRIQUES = {
    "Exactitude": "Part des prédictions correctes. Trompeuse si une catégorie est très majoritaire.",
    "Précision": "Quand le modèle annonce une catégorie, combien de fois a-t-il raison ? (moyenne des catégories)",
    "Rappel": "Parmi les cas réels d'une catégorie, combien le modèle en retrouve-t-il ? (moyenne des catégories)",
    "F1": "Équilibre entre précision et rappel (0 = nul, 1 = parfait). C'est la note principale.",
    "MAE": "Erreur absolue moyenne : de combien la prédiction se trompe en moyenne, dans l'unité de la cible.",
    "RMSE": "Comme la MAE, mais pénalise davantage les grosses erreurs.",
    "R²": "Part des variations de la cible expliquée par le modèle (1 = parfait, 0 = pas mieux que la moyenne, "
          "négatif = pire que la moyenne). C'est la note principale.",
}


class ErreurML(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


# ---------------------------------------------------------------------------
# 1) La cible : classification ou régression ?
# ---------------------------------------------------------------------------

MAX_VALEURS_ENTIERES = 10   # nombres entiers avec au plus 10 valeurs différentes : des catégories (ex. 0/1, notes 1 à 5)
SEUIL_DESEQUILIBRE = 0.15   # une catégorie sous 15 % des lignes : classes déséquilibrées
CHOIX_TACHE = {"automatique": "Automatique", "classification": "Classification", "regression": "Régression"}


def valeurs_entieres(remplies: pd.Series) -> bool:
    return bool(len(remplies)) and bool((remplies == remplies.round()).all())


def detecter_tache(serie: pd.Series) -> tuple[str, str]:
    """
    Renvoie (tâche, explication en une phrase). Règle (aucun nom de colonne n'intervient) :
    - texte, catégorie, oui/non -> classification ;
    - nombres avec au plus 2 valeurs différentes (ex. 0/1), ou au plus 10 valeurs ENTIÈRES -> classification ;
    - sinon (nombres variés ou à virgule) -> régression.
    """
    remplies = serie.dropna()
    nb_valeurs = remplies.nunique()
    if role_colonne(serie) != "nombre":
        return "classification", f"« {serie.name} » contient des catégories : on prédit à laquelle appartient " \
                                 "chaque ligne (classification)."
    entieres = valeurs_entieres(remplies)
    if nb_valeurs <= 2 or (nb_valeurs <= MAX_VALEURS_ENTIERES and entieres):
        precision = " entières" if entieres and nb_valeurs > 2 else ""
        return "classification", f"« {serie.name} » contient des nombres mais seulement {nb_valeurs} valeurs " \
                                 f"différentes{precision} : ce sont des codes de catégories (classification)."
    return "regression", f"« {serie.name} » contient des nombres variés ({nb_valeurs} valeurs différentes) : " \
                         "on prédit une quantité (régression)."


def resume_tache(serie: pd.Series, tache: str) -> str:
    """Le bandeau de la page : « classification (la cible a 2 catégories : Non, Oui) » ou « régression (...) »."""
    if tache == "regression":
        return "régression (la cible est un nombre continu)"
    categories = [str(v) for v in sorted(serie.dropna().unique(), key=str)]
    liste = ", ".join(categories[:6]) + (", …" if len(categories) > 6 else "")
    return f"classification (la cible a {len(categories)} catégories : {liste})"


def avertissement_forcage(serie: pd.Series, tache: str) -> str | None:
    """Un type de problème forcé qui va contre la nature de la cible : message d'avertissement (sinon None)."""
    remplies = serie.dropna()
    nb_valeurs = remplies.nunique()
    if tache == "regression" and nb_valeurs <= 2:
        return (f"Attention : « {serie.name} » n'a que {nb_valeurs} valeurs différentes. Une régression va prédire "
                "des nombres entre les deux (ex. 0,37) qui ne correspondent à aucune catégorie réelle, et le R² "
                "sera difficile à lire. La classification est conseillée.")
    if tache == "classification" and role_colonne(serie) == "nombre" and detecter_tache(serie)[0] == "regression":
        return (f"Attention : « {serie.name} » est un nombre continu ({nb_valeurs} valeurs différentes). En "
                "classification, chaque valeur devient une catégorie à part : 12,5 et 12,6 seraient « aussi "
                "différents » que 12,5 et 90. La régression est conseillée.")
    return None


def desequilibre(serie: pd.Series) -> dict | None:
    """Répartition des catégories de la cible ; None si ce n'est pas une classification possible."""
    effectifs = serie.dropna().astype(str).value_counts()
    if len(effectifs) < 2:
        return None
    parts = effectifs / effectifs.sum()
    return {"parts": {str(k): float(v) for k, v in parts.items()},
            "minoritaire": str(parts.idxmin()), "part_minoritaire": float(parts.min()),
            "desequilibre": bool(parts.min() < SEUIL_DESEQUILIBRE)}


def taches_possibles(serie: pd.Series) -> list[str]:
    """La régression n'est possible que sur une colonne de nombres."""
    if role_colonne(serie) == "nombre":
        return ["classification", "regression"]
    return ["classification"]


def probleme_cible(serie: pd.Series, tache: str) -> str | None:
    """Pourquoi cette colonne ne peut pas être prédite (message), ou None si elle peut l'être."""
    remplies = serie.dropna()
    if remplies.empty:
        return f"La colonne « {serie.name} » est entièrement vide : rien à apprendre."
    if tache == "regression":
        if role_colonne(serie) != "nombre":
            return f"La régression prédit un nombre : « {serie.name} » n'est pas une colonne de nombres."
        return None
    effectifs = preparer_cible(remplies, tache).value_counts()
    if len(effectifs) < 2:
        return f"« {serie.name} » ne contient qu'une seule catégorie ({effectifs.index[0]}) : il n'y a rien à prédire."
    if len(effectifs) > MAX_CLASSES:
        return (f"« {serie.name} » contient {len(effectifs)} catégories (maximum {MAX_CLASSES}). "
                "Choisissez la régression si c'est un nombre, ou regroupez les catégories.")
    return None


def cible_par_defaut(df: pd.DataFrame, candidates: list[str]) -> str:
    """
    Proposition de départ : la DERNIÈRE colonne prédictible (dans beaucoup de fichiers,
    la colonne à prédire est placée à la fin). À défaut, la première colonne.
    """
    for colonne in reversed(candidates):
        if probleme_cible(df[colonne], detecter_tache(df[colonne])[0]) is None:
            return colonne
    return candidates[0]


# ---------------------------------------------------------------------------
# 2) Les colonnes explicatives
# ---------------------------------------------------------------------------

def analyser_explicatives(df: pd.DataFrame, cible: str) -> list[dict]:
    """
    Pour chaque colonne (sauf la cible) : faut-il l'utiliser par défaut, et pourquoi ?
    Renvoie une liste de {"colonne", "role", "inclure", "raison"}.
    """
    analyse = []
    for colonne in df.columns:
        if colonne == cible:
            continue
        serie = df[colonne]
        role = role_colonne(serie)
        remplies = serie.dropna()
        nb_valeurs = remplies.nunique()
        inclure, raison = True, ""

        if remplies.empty or nb_valeurs <= 1:
            inclure, raison = False, "constante ou vide : n'apporte aucune information"
        elif serie.isna().mean() > 0.5:
            inclure, raison = False, "plus de la moitié des valeurs manquent"
        elif role == "categorie" and len(remplies) > 20 and nb_valeurs >= 0.9 * len(remplies):
            inclure, raison = False, "identifiant probable (presque une valeur différente par ligne)"
        elif (pd.api.types.is_integer_dtype(serie) and len(remplies) > 20 and nb_valeurs == len(remplies)
              and remplies.is_monotonic_increasing):
            inclure, raison = False, "identifiant probable (numéro de ligne)"
        elif role == "categorie" and detecter_type(serie) == "Date":
            inclure, raison = False, "date écrite en texte : convertissez-la en date dans Préparation pour l'utiliser"
        elif role == "categorie" and detecter_type(serie) == "Nombre (écrit en texte)":
            inclure, raison = False, "nombre écrit en texte : convertissez-le en nombre dans Préparation pour l'utiliser"
        elif role == "categorie" and nb_valeurs > MAX_MODALITES:
            inclure, raison = False, f"texte avec trop de valeurs différentes ({nb_valeurs})"
        elif role == "date":
            raison = "date : transformée en année, mois et jour de la semaine"

        analyse.append({"colonne": colonne, "role": role, "inclure": inclure, "raison": raison})
    return analyse


def detecter_fuites(df: pd.DataFrame, cible: str, colonnes: list[str], tache: str) -> list[dict]:
    """
    Fuite de données : une colonne qui donne presque directement la réponse
    (ex. « Moyenne » pour prédire « Admis », puisque Admis = Moyenne ≥ 10).
    Le modèle paraîtrait excellent, mais serait inutile en pratique :
    cette information n'est pas connue au moment où l'on veut prédire.

    Méthode : pour chaque colonne SEULE, un arbre de décision très simple (au plus 16 groupes,
    d'au moins 5 lignes chacun) essaie de prédire la cible. Un arbre aussi simple ne peut pas
    apprendre « par cœur » : s'il prédit presque parfaitement, la colonne contient la réponse.
    (En classification, on utilise l'exactitude équilibrée : la moyenne des taux de réussite
    de chaque catégorie, pour ne pas être trompé par une catégorie très majoritaire.)
    """
    donnees = df.dropna(subset=[cible])
    if len(donnees) < MIN_LIGNES:
        return []
    donnees = donnees.sample(min(len(donnees), 5000), random_state=GRAINE)
    y = preparer_cible(donnees[cible], tache)
    if tache == "classification" and y.nunique() < 2:
        return []

    fuites = []
    for colonne in colonnes:
        roles = {colonne: role_colonne(df[colonne])}
        if tache == "classification":
            arbre = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=GRAINE)
        else:
            arbre = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=GRAINE)
        modele = Pipeline([("preparation", construire_preparation(roles)), ("modele", arbre)])
        X = preparer_x(donnees, roles)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                predictions = modele.fit(X, y).predict(X)
        except ValueError:
            continue  # colonne inutilisable seule (ex. entièrement vide) : pas de fuite possible
        if tache == "classification":
            resultat = balanced_accuracy_score(y, predictions)
            seuil = SEUIL_FUITE_CLASSIFICATION
        else:
            resultat = r2_score(y, predictions)
            seuil = SEUIL_FUITE_REGRESSION
        if resultat >= seuil:
            fuites.append({"colonne": colonne, "score": resultat,
                           "message": f"« {colonne} » permet à elle seule de prédire « {cible} » presque parfaitement "
                                      f"(score {format_nombre(round(resultat, 2))}). Si cette information n'est pas "
                                      "connue au moment de la prédiction, c'est une fuite de données : retirez-la."})
    return fuites


# ---------------------------------------------------------------------------
# Préparation des données pour scikit-learn
# ---------------------------------------------------------------------------

def preparer_cible(serie: pd.Series, tache: str) -> pd.Series:
    """Régression : nombres. Classification : textes (« 0 », « 1 », « Oui »...)."""
    if tache == "regression":
        return pd.to_numeric(serie, errors="coerce").astype("float64")
    if role_colonne(serie) == "nombre" and (serie.dropna() % 1 == 0).all():
        serie = serie.astype("Int64")  # 1.0 -> 1, pour afficher « 1 » et non « 1.0 »
    return serie.map(lambda v: v if pd.isna(v) else str(v))


def preparer_x(df: pd.DataFrame, roles: dict[str, str]) -> pd.DataFrame:
    """
    Met chaque colonne explicative dans un format simple et constant :
    nombres -> décimaux, dates -> dates, catégories -> textes (cellule vide = NaN).
    Les rôles viennent des données d'entraînement : un fichier à prédire lu
    différemment (ex. nombres écrits « 6,2 ») est ainsi remis au bon format.
    """
    X = pd.DataFrame(index=df.index)
    for colonne, role in roles.items():
        serie = df[colonne]
        if role == "nombre":
            if not pd.api.types.is_numeric_dtype(serie):
                serie = serie.astype(str).str.replace(",", ".", regex=False)
            X[colonne] = pd.to_numeric(serie, errors="coerce").astype("float64")
        elif role == "date":
            X[colonne] = pd.to_datetime(serie, errors="coerce", dayfirst=True, format="mixed")
        else:
            X[colonne] = serie.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return X


PARTIES_DATE = ("année", "mois", "jour de la semaine")


def dates_en_nombres(X: pd.DataFrame) -> pd.DataFrame:
    """Une date devient trois nombres utiles : année, mois, jour de la semaine (0 = lundi)."""
    resultat = pd.DataFrame(index=X.index)
    for colonne in X.columns:
        dates = pd.to_datetime(X[colonne], errors="coerce")
        resultat[f"{colonne} ({PARTIES_DATE[0]})"] = dates.dt.year.astype("float64")
        resultat[f"{colonne} ({PARTIES_DATE[1]})"] = dates.dt.month.astype("float64")
        resultat[f"{colonne} ({PARTIES_DATE[2]})"] = dates.dt.dayofweek.astype("float64")
    return resultat


def noms_dates(transformateur, colonnes) -> list[str]:
    """Noms des trois nombres tirés de chaque date (pour le tableau des coefficients)."""
    return [f"{colonne} ({partie})" for colonne in colonnes for partie in PARTIES_DATE]


def nom_categorie(colonne: str, valeur) -> str:
    """Nom d'une colonne 0/1 créée par l'encodage, ex. « Filière = Physique »."""
    if valeur == "infrequent_sklearn":
        return f"{colonne} = (valeurs rares regroupées)"
    return f"{colonne} = {valeur}"


def construire_preparation(roles: dict[str, str], polynome: bool = False) -> ColumnTransformer:
    """
    Étape de préparation du pipeline, différente selon le rôle des colonnes :
    - nombres    : cellules vides remplacées par la médiane, puis mise à l'échelle
    - catégories : cellules vides remplacées par la valeur la plus fréquente, puis encodage
                   « one-hot » (une colonne 0/1 par catégorie ; au-delà de 30 catégories,
                   les plus rares sont regroupées, et une catégorie inconnue va dans ce groupe)
    - dates      : transformées en année / mois / jour de la semaine, puis comme des nombres
    - polynome=True (régression polynomiale) : on ajoute aux nombres leurs carrés et leurs produits deux à deux

    Comme c'est une étape du pipeline, médianes, catégories et échelles sont apprises
    sur les données d'entraînement SEULEMENT, jamais sur les données de test.
    """
    nombres = [c for c, r in roles.items() if r == "nombre"]
    categories = [c for c, r in roles.items() if r == "categorie"]
    dates = [c for c, r in roles.items() if r == "date"]

    transformations = []
    if nombres:
        transformations.append(("nombres", Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("echelle", StandardScaler()),
        ] + ([("polynome", PolynomialFeatures(degree=2, include_bias=False))] if polynome else [])), nombres))
    if categories:
        transformations.append(("categories", Pipeline([
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("encodage", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_MODALITES,
                                       sparse_output=False, feature_name_combiner=nom_categorie)),
        ]), categories))
    if dates:
        transformations.append(("dates", Pipeline([
            ("extraction", FunctionTransformer(dates_en_nombres, feature_names_out=noms_dates)),
            ("imputation", SimpleImputer(strategy="median")),
            ("echelle", StandardScaler()),
        ]), dates))
    # verbose_feature_names_out=False : les colonnes gardent leur nom (« Âge » et non « nombres__Âge »)
    return ColumnTransformer(transformations, verbose_feature_names_out=False)


def reglages_complets(reglages: dict | None) -> dict:
    """Les réglages choisis, complétés par les valeurs par défaut pour ce qui n'a pas été précisé."""
    reglages = reglages or {}
    return {cle: {**defaut, **reglages.get(cle, {})} for cle, defaut in REGLAGES_DEFAUT.items()}


def nom_modele(cle: str, tache: str) -> str:
    """
    Le nom affiché, le même dans les deux tâches. En classification, Ridge / Lasso / ElasticNet sont des
    régressions logistiques pénalisées (scikit-learn n'a Ridge, Lasso et ElasticNet qu'en régression) :
    c'est écrit dans l'aide de chaque modèle (« aide_classification »).
    """
    return MODELES[cle]["nom"]


def creer_modele_regularise(cle: str, tache: str) -> GridSearchCV:
    """
    Ridge, Lasso ou ElasticNet, avec le meilleur alpha choisi automatiquement :
    GridSearchCV essaie chaque valeur de ALPHAS par validation croisée (3 essais, sur les données
    d'entraînement seulement) et garde la meilleure.
    """
    part_l1 = PART_L1[cle]
    if tache == "classification":
        # Régression logistique pénalisée. Elle utilise C = 1 / alpha (grand C = petite pénalité).
        # Le solveur « saga » sait gérer la pénalité L1 ; « lbfgs » (par défaut) suffit pour L2.
        # (tol=0,001 : « saga » s'arrête un peu plus tôt, ce qui le rend bien plus rapide sans changer le résultat utile)
        if part_l1 > 0:
            logistique = LogisticRegression(l1_ratio=part_l1, solver="saga", tol=1e-3, max_iter=5000)
        else:
            logistique = LogisticRegression(max_iter=5000)
        return GridSearchCV(logistique, {"C": 1 / ALPHAS}, cv=3, scoring=SCORE_PRINCIPAL[tache])
    algorithme = {"ridge": Ridge(), "lasso": Lasso(max_iter=10_000),
                  "elasticnet": ElasticNet(l1_ratio=part_l1, max_iter=10_000)}[cle]
    # La cible est mise à l'échelle : la même grille d'alpha convient que la cible soit en euros ou en notes sur 20
    regression = TransformedTargetRegressor(regressor=algorithme, transformer=StandardScaler())
    return GridSearchCV(regression, {"regressor__alpha": ALPHAS}, cv=3, scoring=SCORE_PRINCIPAL[tache])


def creer_modele(cle: str, tache: str, reglages: dict | None = None):
    """L'algorithme correspondant à une clé de MODELES, avec ses réglages."""
    if cle in PART_L1:
        return creer_modele_regularise(cle, tache)
    r = reglages_complets(reglages)
    knn, boosting, svm = r["knn"], r["boosting"], r["svm"]
    if tache == "classification":
        return {"reference": DummyClassifier(strategy="most_frequent"),
                "lineaire": LogisticRegression(max_iter=2000),
                "polynomiale": LogisticRegression(max_iter=2000),   # les termes au carré sont ajoutés par la préparation
                "arbre": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=GRAINE),
                "foret": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=GRAINE, n_jobs=-1),
                "knn": KNeighborsClassifier(n_neighbors=knn["voisins"], weights=knn["poids"]),
                "boosting": GradientBoostingClassifier(n_estimators=boosting["arbres"], learning_rate=boosting["taux"],
                                                       max_depth=boosting["profondeur"], random_state=GRAINE),
                # Un SVM ne donne pas de probabilités : CalibratedClassifierCV les estime (3 essais internes),
                # pour que « Prédire un cas » et « Et si ? » fonctionnent comme avec les autres modèles.
                "svm": CalibratedClassifierCV(SVC(C=svm["C"], kernel=svm["noyau"]), cv=3, ensemble=False),
                }[cle]
    return {"reference": DummyRegressor(strategy="mean"),
            "lineaire": LinearRegression(),
            "polynomiale": LinearRegression(),   # les termes au carré sont ajoutés par la préparation
            "arbre": DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=GRAINE),
            "foret": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=GRAINE, n_jobs=-1),
            "knn": KNeighborsRegressor(n_neighbors=knn["voisins"], weights=knn["poids"]),
            "boosting": GradientBoostingRegressor(n_estimators=boosting["arbres"], learning_rate=boosting["taux"],
                                                  max_depth=boosting["profondeur"], random_state=GRAINE),
            # Le SVM est sensible à l'échelle de la cible (des euros, des heures...) : on la met aussi à
            # l'échelle pendant l'apprentissage, et les prédictions sont remises dans l'unité d'origine.
            "svm": TransformedTargetRegressor(regressor=SVR(C=svm["C"], kernel=svm["noyau"]),
                                              transformer=StandardScaler()),
            }[cle]


def limite_lignes(cle: str, tache: str) -> int | None:
    """Nombre maximal de lignes pour apprendre : le SVM et la logistique L1 / ElasticNet (solveur « saga ») sont lents."""
    if cle == "svm" or (tache == "classification" and cle in ("lasso", "elasticnet")):
        return MAX_LIGNES_ECHANTILLON
    return None


def modeles_par_defaut(nb_lignes: int) -> list[str]:
    """Les modèles cochés au départ : tous, sauf les modèles lents sur un très gros fichier (version allégée)."""
    if nb_lignes > GROS_DATASET:
        return MODELES_LEGERS
    return [c for c in MODELES if c != "reference"]


def alerte_gros_dataset(nb_lignes: int) -> str | None:
    """Avertissement affiché avant l'entraînement si le fichier est très gros."""
    if nb_lignes <= GROS_DATASET:
        return None
    lents = ", ".join(f"« {MODELES[c]['nom']} »" for c in MODELES if MODELES[c].get("lent"))
    return (f"Gros fichier ({format_nombre(nb_lignes)} lignes) : version allégée proposée. {lents} sont décochés "
            "car ils deviennent très lents avec autant de lignes. Vous pouvez les cocher quand même.")


def echantillon(X: pd.DataFrame, y: pd.Series, maximum: int | None) -> tuple[pd.DataFrame, pd.Series]:
    """Au plus « maximum » lignes tirées au hasard (toujours les mêmes grâce à la graine)."""
    if maximum is None or len(X) <= maximum:
        return X, y
    X = X.sample(maximum, random_state=GRAINE)
    return X, y.loc[X.index]


def alerte_surapprentissage(modele: dict) -> str | None:
    """Message si le modèle réussit nettement mieux sur ses données d'apprentissage que sur des données nouvelles."""
    if modele["score_entrainement"] - modele["cv_moyenne"] <= SEUIL_SURAPPRENTISSAGE:
        return None
    return (f"Surapprentissage : « {modele['nom']} » obtient "
            f"{format_nombre(round(modele['score_entrainement'], 2))} sur les données qu'il a apprises, "
            f"mais {format_nombre(round(modele['cv_moyenne'], 2))} sur des données nouvelles : "
            "il a en partie appris « par cœur ». Seul le second score compte pour juger le modèle ; "
            "plus de données ou moins de colonnes peuvent réduire cet écart.")


# ---------------------------------------------------------------------------
# 3) Entraîner et comparer
# ---------------------------------------------------------------------------

def verifier_entree(df: pd.DataFrame, cible: str, colonnes: list[str], tache: str) -> tuple[pd.DataFrame, list[str]]:
    """Contrôles avant l'entraînement. Renvoie (lignes utilisables, alertes) ou lève ErreurML."""
    if cible not in df.columns:
        raise ErreurML(f"La colonne à prédire « {cible} » n'existe pas.")
    if not colonnes:
        raise ErreurML("Choisissez au moins une colonne explicative.")
    absentes = [c for c in colonnes if c not in df.columns]
    if absentes:
        raise ErreurML("Colonne(s) introuvable(s) : " + ", ".join(f"« {c} »" for c in absentes) + ".")
    if cible in colonnes:
        raise ErreurML("La colonne à prédire ne peut pas être aussi une colonne explicative.")
    probleme = probleme_cible(df[cible], tache)
    if probleme:
        raise ErreurML(probleme)

    alertes = []
    donnees = df.dropna(subset=[cible])
    if len(donnees) < len(df):
        alertes.append(f"{len(df) - len(donnees)} ligne(s) sans valeur pour « {cible} » ont été écartées.")
    if len(donnees) < MIN_LIGNES:
        raise ErreurML(f"Seulement {len(donnees)} ligne(s) utilisable(s) : il en faut au moins {MIN_LIGNES} "
                       "pour entraîner et tester un modèle.")
    if len(donnees) < ALERTE_LIGNES:
        alertes.append(f"Peu de données ({len(donnees)} lignes) : les résultats peuvent beaucoup varier "
                       "d'un échantillon à l'autre. Prudence.")

    if tache == "classification":
        effectifs = preparer_cible(donnees[cible], tache).value_counts()
        part_minoritaire = effectifs.min() / effectifs.sum()
        if part_minoritaire < SEUIL_DESEQUILIBRE:
            alertes.append(f"Catégories déséquilibrées : « {effectifs.idxmin()} » ne représente que "
                           f"{format_nombre(round(100 * part_minoritaire, 1))} % des lignes. L'exactitude est alors "
                           "trompeuse (prédire toujours la catégorie majoritaire donne déjà un bon score) : "
                           "regardez plutôt le rappel et le F1.")
    return donnees, alertes


def entrainer_et_comparer(df: pd.DataFrame, cible: str, colonnes: list[str], tache: str,
                          progression=None, choix_modeles: list[str] | None = None,
                          reglages: dict | None = None) -> dict:
    """
    Entraîne les modèles choisis et renvoie tout ce qu'il faut pour afficher les résultats.
    progression   : fonction facultative appelée avec (fraction, texte), pour une barre de progression.
    choix_modeles : clés de MODELES à comparer (par défaut : modeles_par_defaut). La référence naïve
                    est toujours ajoutée : le verdict se juge par rapport à elle.
    reglages      : réglages des modèles (voir REGLAGES_DEFAUT), les valeurs absentes gardent leur défaut.
    """
    def avancer(fraction, texte):
        if progression:
            progression(fraction, texte)

    donnees, alertes = verifier_entree(df, cible, colonnes, tache)
    if choix_modeles is None:
        choix_modeles = modeles_par_defaut(len(donnees))
    cles = ["reference"] + [c for c in MODELES if c in choix_modeles and c != "reference"]
    if len(cles) < 2:
        raise ErreurML("Cochez au moins un modèle à comparer.")
    roles = {c: role_colonne(df[c]) for c in colonnes}
    X = preparer_x(donnees, roles)
    y = preparer_cible(donnees[cible], tache)

    # Séparation 80 / 20. En classification, « stratify » garde les mêmes proportions de catégories.
    stratifier = tache == "classification" and y.value_counts().min() >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=PART_TEST, random_state=GRAINE, stratify=y if stratifier else None)

    # Validation croisée : 5 entraînements sur 4/5 des données d'entraînement, évalués sur le 1/5 restant.
    X_val, y_val = X_train, y_train
    if len(X_train) > MAX_LIGNES_VALIDATION:
        X_val = X_train.sample(MAX_LIGNES_VALIDATION, random_state=GRAINE)
        y_val = y_train.loc[X_val.index]
    if tache == "classification":
        nb_plis = int(max(2, min(NB_PLIS, y_val.value_counts().min())))
        decoupage = StratifiedKFold(nb_plis, shuffle=True, random_state=GRAINE)
    else:
        decoupage = KFold(NB_PLIS, shuffle=True, random_state=GRAINE)
    score = SCORE_PRINCIPAL[tache]

    # KNN : on ne peut pas demander plus de voisins qu'il n'y a de lignes dans un essai de la validation croisée
    reglages = reglages_complets(reglages)
    plus_petit_essai = len(X_val) * (decoupage.get_n_splits() - 1) // decoupage.get_n_splits()
    if "knn" in cles and reglages["knn"]["voisins"] > plus_petit_essai:
        alertes.append(f"KNN : {reglages['knn']['voisins']} voisins demandés, mais seulement {plus_petit_essai} lignes "
                       f"par essai. Le nombre de voisins est ramené à {plus_petit_essai}.")
        reglages["knn"] = {**reglages["knn"], "voisins": plus_petit_essai}

    modeles = []
    debut_total = time.perf_counter()
    for numero, cle in enumerate(cles):
        nom = nom_modele(cle, tache)
        # Garde-fou : si l'entraînement dure déjà trop longtemps, on n'entraîne pas les modèles suivants
        # (on garde toujours la référence et au moins un vrai modèle, pour avoir un résultat)
        if len(modeles) >= 2 and time.perf_counter() - debut_total > BUDGET_SECONDES:
            restants = ", ".join(f"« {nom_modele(c, tache)} »" for c in cles[numero:])
            alertes.append(f"Entraînement arrêté après {BUDGET_SECONDES} secondes pour ne pas bloquer l'application. "
                           f"Non entraîné(s) : {restants}. Décochez les modèles lents ou retirez des colonnes.")
            break
        avancer(numero / (len(cles) + 1), f"Entraînement : {nom}…")
        # Certains modèles deviennent très lents avec beaucoup de lignes : ils apprennent sur un échantillon
        maximum = limite_lignes(cle, tache)
        X_appris, y_appris = echantillon(X_train, y_train, maximum)
        X_cv, y_cv = echantillon(X_val, y_val, maximum)
        if len(X_appris) < len(X_train):
            alertes.append(f"« {nom} » a appris sur un échantillon de {format_nombre(len(X_appris))} lignes "
                           f"(sur {format_nombre(len(X_train))}), car il devient très lent au-delà.")
        debut = time.perf_counter()
        try:
            pipeline = Pipeline([("preparation", construire_preparation(roles, polynome=cle == "polynomiale")),
                                 ("modele", creer_modele(cle, tache, reglages))])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # avertissements techniques (catégories absentes d'un pli...)
                scores_cv = cross_val_score(pipeline, X_cv, y_cv, cv=decoupage, scoring=score)
                pipeline.fit(X_appris, y_appris)
                predictions = pipeline.predict(X_test)
                score_entrainement = score_sur(pipeline, X_appris, y_appris, tache)
        except Exception as erreur:  # quel que soit le problème, un modèle ne doit pas faire planter la page
            if cle == "reference":  # si même la référence échoue, ce sont les données qui posent problème
                raise ErreurML(f"L'entraînement a échoué. Vérifiez les colonnes choisies (détail technique : {erreur}).")
            alertes.append(f"« {nom} » n'a pas pu être entraîné avec ces données : il est retiré de la comparaison. "
                           + raison_echec(erreur))
            continue
        duree = time.perf_counter() - debut
        if duree > SEUIL_LENT:
            alertes.append(f"« {nom} » a mis {format_nombre(round(duree))} secondes à s'entraîner : "
                           "décochez-le pour aller plus vite.")
        modeles.append({
            "cle": cle,
            "nom": nom,
            "pipeline": pipeline,
            "cv_moyenne": float(np.nanmean(scores_cv)),
            "cv_ecart": float(np.nanstd(scores_cv)),
            "score_entrainement": score_entrainement,
            "metriques": calculer_metriques(y_test, predictions, tache),
            "predictions_test": predictions,
            "duree": duree,
        })
    if len(modeles) < 2:
        raise ErreurML("Aucun des modèles choisis n'a pu être entraîné : voir les messages ci-dessus. "
                       "Essayez d'autres modèles ou d'autres colonnes.")

    # Meilleur modèle : celui qui a le meilleur score en validation croisée (pas sur le test,
    # qui doit rester un juge neutre).
    meilleur = max(modeles[1:], key=lambda m: m["cv_moyenne"])
    reference = modeles[0]
    nom_score = NOM_SCORE[tache]
    score_test = meilleur["metriques"][nom_score]

    if alerte_surapprentissage(meilleur):
        alertes.append(alerte_surapprentissage(meilleur))

    # Un score presque parfait est rare avec des données réelles : souvent, plusieurs colonnes
    # ENSEMBLE contiennent la réponse (ex. Moyenne = (Note 1 + Note 2) / 2), ce que la détection
    # de fuites, qui teste les colonnes une par une, ne peut pas voir.
    if score_test >= 0.99:
        alertes.append(f"Score presque parfait ({nom_score} = {format_nombre(round(score_test, 3))}) : c'est rare avec "
                       "des données réelles. Vérifiez qu'une colonne, ou une combinaison de colonnes, ne contient pas "
                       f"directement la réponse (ex. « {cible} » calculée à partir d'autres colonnes). Regardez les "
                       "colonnes les plus importantes ci-dessous.")

    avancer(len(cles) / (len(cles) + 1), "Calcul de l'importance des variables…")
    importances = calculer_importances(meilleur["pipeline"], X_test, y_test, tache)
    avancer(1.0, "Terminé")

    return {
        "tache": tache,
        "cible": cible,
        "colonnes": colonnes,
        "roles": roles,
        "classes": sorted(y.unique().tolist()) if tache == "classification" else [],
        "nb_lignes": len(donnees),
        "nb_entrainement": len(X_train),
        "nb_test": len(X_test),
        "nb_lignes_validation": len(X_val),
        "modeles": modeles,
        "reglages": reglages,
        "meilleur": meilleur["cle"],
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "verdict": juger(tache, nom_score, meilleur["nom"], score_test, reference["metriques"][nom_score]),
        "importances": importances,
        "alertes": alertes,
    }


def raison_echec(erreur: Exception) -> str:
    """L'erreur de scikit-learn en une phrase courte (sa dernière ligne), plutôt qu'une longue trace technique."""
    texte = str(erreur).strip().splitlines()[-1] if str(erreur).strip() else type(erreur).__name__
    if "examples for at least one class" in texte or "members" in texte:
        return "Une catégorie de la cible a trop peu de lignes pour ce modèle."
    return f"(Détail technique : {texte[:200]})"


def importances_du_modele(resultats: dict, cle: str) -> pd.DataFrame:
    """
    Importance par permutation de n'importe quel modèle comparé (pas seulement du meilleur).
    Calculée à la première demande, puis gardée dans les résultats.
    """
    if cle == resultats["meilleur"]:
        return resultats["importances"]
    deja = resultats.setdefault("importances_par_modele", {})
    if cle not in deja:
        deja[cle] = calculer_importances(modele_par_cle(resultats, cle)["pipeline"], resultats["X_test"],
                                         resultats["y_test"], resultats["tache"])
    return deja[cle]


def score_sur(pipeline, X, y, tache) -> float:
    """Score principal (F1 ou R²) d'un pipeline déjà entraîné."""
    predictions = pipeline.predict(X)
    if tache == "classification":
        return float(f1_score(y, predictions, average="macro", zero_division=0))
    return float(r2_score(y, predictions))


def calculer_metriques(y_reel, y_predit, tache: str) -> dict:
    if tache == "classification":
        return {
            "Exactitude": float(accuracy_score(y_reel, y_predit)),
            "Précision": float(precision_score(y_reel, y_predit, average="macro", zero_division=0)),
            "Rappel": float(recall_score(y_reel, y_predit, average="macro", zero_division=0)),
            "F1": float(f1_score(y_reel, y_predit, average="macro", zero_division=0)),
        }
    return {
        "MAE": float(mean_absolute_error(y_reel, y_predit)),
        "RMSE": float(root_mean_squared_error(y_reel, y_predit)),
        "R²": float(r2_score(y_reel, y_predit)),
    }


def juger(tache: str, nom_score: str, nom_modele: str, score: float, score_reference: float) -> dict:
    """Verdict honnête : « fiable », « moyen » ou « peu fiable », avec une explication."""
    gain = score - score_reference
    if tache == "classification":
        if score >= 0.8 and gain >= 0.15:
            niveau = "fiable"
        elif score >= 0.6 and gain >= 0.05:
            niveau = "moyen"
        else:
            niveau = "peu fiable"
    else:  # R² : la référence naïve vaut environ 0
        niveau = "fiable" if score >= 0.75 else "moyen" if score >= 0.4 else "peu fiable"

    conclusions = {
        "fiable": "Le modèle fait nettement mieux que deviner : ses prédictions sont utilisables, "
                  "en gardant un regard critique.",
        "moyen": "Le modèle apporte une information réelle mais imparfaite : à utiliser comme une indication, "
                 "pas comme une certitude.",
        "peu fiable": "Le modèle ne fait pas beaucoup mieux que deviner : les colonnes choisies ne suffisent "
                      "probablement pas à prédire cette cible. Ne vous fiez pas à ses prédictions.",
    }
    explication = (f"Sur des données jamais vues, « {nom_modele} » obtient un {nom_score} de "
                   f"{format_nombre(round(score, 2))}, contre {format_nombre(round(score_reference, 2))} "
                   f"pour la référence naïve. {conclusions[niveau]}")
    return {"niveau": niveau, "explication": explication}


def calculer_importances(pipeline, X_test: pd.DataFrame, y_test: pd.Series, tache: str) -> pd.DataFrame:
    """
    Importance par permutation : on mélange au hasard UNE colonne du jeu de test
    (ce qui casse son lien avec la cible) et on mesure de combien le score baisse.
    Grosse baisse = le modèle s'appuie beaucoup sur cette colonne.
    """
    if len(X_test) > 2000:  # gros fichiers : un échantillon suffit
        X_test = X_test.sample(2000, random_state=GRAINE)
        y_test = y_test.loc[X_test.index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resultat = permutation_importance(pipeline, X_test, y_test, scoring=SCORE_PRINCIPAL[tache],
                                          n_repeats=5, random_state=GRAINE, n_jobs=1)
    return (pd.DataFrame({"Colonne": X_test.columns, "Importance": resultat.importances_mean,
                          "Écart": resultat.importances_std})
            .sort_values("Importance", ascending=False).reset_index(drop=True))


# ---------------------------------------------------------------------------
# Explications en phrases
# ---------------------------------------------------------------------------

def phrases_matrice_confusion(y_reel, y_predit, classes: list[str]) -> list[str]:
    """Une phrase par catégorie réelle, ex. « Sur 30 cas réellement "Oui", 27 reconnus (90 %)... »."""
    matrice = confusion_matrix(y_reel, y_predit, labels=classes)
    phrases = []
    for i, classe in enumerate(classes):
        total = matrice[i].sum()
        if total == 0:
            continue
        bons = matrice[i, i]
        phrase = (f"Sur {total} cas réellement « {classe} », le modèle en a reconnu {bons} "
                  f"({format_nombre(round(100 * bons / total))} %)")
        erreurs = [(matrice[i, j], classes[j]) for j in range(len(classes)) if j != i and matrice[i, j] > 0]
        if erreurs:
            nombre, autre = max(erreurs)
            phrase += f" ; il en a surtout confondu {nombre} avec « {autre} »"
        phrases.append(phrase + ".")
    return phrases


def phrases_regression(metriques: dict, cible: str) -> list[str]:
    return [
        f"En moyenne, la prédiction de « {cible} » se trompe de {format_nombre(round(metriques['MAE'], 2))} (MAE).",
        f"Les grosses erreurs pèsent davantage dans le RMSE ({format_nombre(round(metriques['RMSE'], 2))}) : "
        "plus il est éloigné de la MAE, plus il existe quelques erreurs importantes.",
        f"Le modèle explique {format_nombre(round(100 * max(metriques['R²'], 0)))} % des variations "
        f"de « {cible} » (R² = {format_nombre(round(metriques['R²'], 2))}).",
    ]


# ---------------------------------------------------------------------------
# 4) Prédire
# ---------------------------------------------------------------------------

def champs_formulaire(df: pd.DataFrame, roles: dict[str, str]) -> list[dict]:
    """Décrit un champ de saisie par colonne explicative, avec une valeur par défaut typique."""
    champs = []
    for colonne, role in roles.items():
        serie = df[colonne].dropna()
        champ = {"colonne": colonne, "role": role}
        if role == "nombre":
            valeurs = pd.to_numeric(serie, errors="coerce").dropna()
            champ.update(defaut=float(valeurs.median()), min=float(valeurs.min()), max=float(valeurs.max()),
                         entier=bool((valeurs % 1 == 0).all()))
        elif role == "date":
            champ.update(defaut=serie.median())
        else:
            frequences = serie.astype(str).value_counts()
            champ.update(options=frequences.index[:50].tolist(), defaut=frequences.index[0])
        champs.append(champ)
    return champs


def modele_par_cle(resultats: dict, cle: str) -> dict:
    return next(m for m in resultats["modeles"] if m["cle"] == cle)


def predire(resultats: dict, cle_modele: str, df_nouveau: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute à df_nouveau une colonne « Prédiction » et, en classification,
    la probabilité de chaque catégorie. Les colonnes en trop sont ignorées.
    """
    absentes = [c for c in resultats["colonnes"] if c not in df_nouveau.columns]
    if absentes:
        raise ErreurML("Colonne(s) nécessaire(s) absente(s) du fichier : "
                       + ", ".join(f"« {c} »" for c in absentes) + ".")
    pipeline = modele_par_cle(resultats, cle_modele)["pipeline"]
    X = preparer_x(df_nouveau, resultats["roles"])

    sortie = df_nouveau.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sortie[f"Prédiction ({resultats['cible']})"] = pipeline.predict(X)
        if resultats["tache"] == "classification":
            probabilites = pipeline.predict_proba(X)
            sortie["Probabilité (%)"] = (100 * probabilites.max(axis=1)).round(1)
            for numero, classe in enumerate(pipeline.classes_):
                sortie[f"Probabilité « {classe} » (%)"] = (100 * probabilites[:, numero]).round(1)
    return sortie


# Étapes de préparation qui ne touchent qu'aux colonnes (pas aux lignes) :
# on peut les rejouer sur un fichier à prédire sans en supprimer de lignes.
ACTIONS_SUR_COLONNES = {"changer_type", "renommer", "harmoniser_texte", "supprimer_colonne"}


def preparer_fichier_a_predire(df: pd.DataFrame, etapes: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """
    Applique au nouveau fichier les étapes de préparation qui portent sur les colonnes
    (conversion de type, renommage, harmonisation). Les étapes qui suppriment ou remplacent
    des lignes ne sont pas rejouées : chaque ligne du fichier reçoit une prédiction,
    et les cellules vides sont complétées par le modèle lui-même (médiane / valeur fréquente
    apprises à l'entraînement).
    """
    messages = []
    for etape in etapes:
        if etape["action"] not in ACTIONS_SUR_COLONNES:
            continue
        try:
            df = appliquer_etape(df, etape)
        except ErreurPreparation as erreur:
            messages.append(f"Étape de préparation non appliquée : {erreur}")
    return df, messages


def predire_un_cas(resultats: dict, cle_modele: str, valeurs: dict) -> dict:
    """
    Prédiction pour un seul cas (saisi dans le formulaire).
    Renvoie {"prediction": valeur, "probabilites": {catégorie: %}} (probabilités vides en régression).
    """
    ligne = pd.DataFrame([valeurs])
    pipeline = modele_par_cle(resultats, cle_modele)["pipeline"]
    X = preparer_x(ligne, resultats["roles"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prediction = pipeline.predict(X)[0]
        probabilites = {}
        if resultats["tache"] == "classification":
            probabilites = {str(classe): round(100 * float(p), 1)
                            for classe, p in zip(pipeline.classes_, pipeline.predict_proba(X)[0])}
    return {"prediction": prediction, "probabilites": probabilites}
