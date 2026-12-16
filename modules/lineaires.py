"""
Modèles linéaires avancés : régularisation, coefficients et descente de gradient.

Ce module ne dépend PAS de Streamlit.

1. courbe_alpha          : l'erreur de validation croisée pour chaque alpha essayé, et le meilleur alpha
2. tableau_coefficients  : le coefficient de chaque colonne, pour chaque modèle linéaire
   chemin_regularisation : les coefficients quand alpha augmente (Lasso les met un à un à zéro)
   phrase_interpretation : « Lasso a gardé N colonnes sur M ; les plus utiles sont… »
3. descente_de_gradient  : une régression linéaire (ou logistique) apprise pas à pas, en NumPy simple,
                           comparée ensuite à la solution de scikit-learn

Le vocabulaire :
- coefficient : le poids d'une colonne dans la formule « prédiction = b + w1 × colonne1 + w2 × colonne2 … »
- régularisation : une pénalité ajoutée à l'erreur pour garder des coefficients petits (le modèle
  apprend moins « par cœur »). Sa force s'appelle alpha : 0 = pas de pénalité, grand = forte pénalité.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge

from modules.ml import ALPHAS, PART_L1, echantillon, limite_lignes, modele_par_cle, nom_modele
from modules.qualite import format_nombre

MODELES_REGULARISES = list(PART_L1)       # ["ridge", "lasso", "elasticnet"]
MODELES_LINEAIRES = ["lineaire"] + MODELES_REGULARISES
SEUIL_ZERO = 1e-6                          # un coefficient plus petit est considéré comme nul
MAX_LIGNES_DEMO = 5_000                    # la démonstration tourne sur un échantillon (rapidité)
SEUIL_CORRELATION = 0.95                   # au-delà, deux colonnes sont « très corrélées »


def modeles_lineaires_entraines(resultats: dict) -> list[str]:
    """Les modèles linéaires présents dans la comparaison (ceux qui ont des coefficients)."""
    return [m["cle"] for m in resultats["modeles"] if m["cle"] in MODELES_LINEAIRES]


# ---------------------------------------------------------------------------
# 1) Le meilleur alpha
# ---------------------------------------------------------------------------

def courbe_alpha(resultats: dict, cle: str) -> tuple[pd.DataFrame, float]:
    """
    Pour chaque alpha essayé par GridSearchCV : le score moyen de la validation croisée (F1 ou R²).
    Renvoie (tableau alpha / score / écart, meilleur alpha).
    En classification, scikit-learn règle C = 1 / alpha : on reconvertit en alpha pour tout lire pareil.
    """
    recherche = modele_par_cle(resultats, cle)["pipeline"].named_steps["modele"]
    essais = recherche.cv_results_
    nom_parametre = next(iter(recherche.best_params_))           # « C » ou « regressor__alpha »
    valeurs = np.array(essais[f"param_{nom_parametre}"], dtype=float)
    alphas = 1 / valeurs if nom_parametre == "C" else valeurs
    courbe = pd.DataFrame({"alpha": alphas, "score": essais["mean_test_score"],
                           "écart": essais["std_test_score"]}).sort_values("alpha").reset_index(drop=True)
    meilleur = recherche.best_params_[nom_parametre]
    return courbe, float(1 / meilleur if nom_parametre == "C" else meilleur)


# ---------------------------------------------------------------------------
# 2) Les coefficients
# ---------------------------------------------------------------------------

def noms_colonnes(resultats: dict, cle: str) -> list[str]:
    """Les colonnes vues par le modèle après la préparation (une catégorie devient plusieurs colonnes 0/1)."""
    return list(modele_par_cle(resultats, cle)["pipeline"].named_steps["preparation"].get_feature_names_out())


def ligne_de_la_classe(coefficients: np.ndarray, classes: list, classe) -> np.ndarray:
    """
    Classification : avec 2 catégories, scikit-learn donne UNE ligne de coefficients (vers la 2e catégorie) ;
    avec plus de catégories, une ligne par catégorie : on prend celle de la catégorie suivie.
    """
    coefficients = np.atleast_2d(coefficients)
    if len(coefficients) == 1:
        return coefficients[0]
    return coefficients[list(classes).index(classe)]


def coefficients_du_modele(resultats: dict, cle: str, classe=None) -> np.ndarray:
    """
    Les coefficients d'un modèle linéaire déjà entraîné.
    Les colonnes de nombres sont mises à l'échelle par la préparation : un coefficient est donc l'effet
    de « +1 écart-type » de la colonne, ce qui rend les colonnes comparables entre elles.
    - régression : effet sur la cible, dans son unité (euros, notes...)
    - classification : effet sur la « cote » de la catégorie suivie (positif = la rend plus probable)
    """
    modele = modele_par_cle(resultats, cle)["pipeline"].named_steps["modele"]
    if cle in MODELES_REGULARISES:
        modele = modele.best_estimator_                        # le modèle refait avec le meilleur alpha
    if resultats["tache"] == "classification":
        return ligne_de_la_classe(modele.coef_, modele.classes_, classe)
    if cle in MODELES_REGULARISES:
        # La cible avait été mise à l'échelle : on remet les coefficients dans l'unité de la cible
        return modele.regressor_.coef_ * modele.transformer_.scale_[0]
    return modele.coef_


def classe_suivie_par_defaut(resultats: dict):
    """La catégorie dont on lit les coefficients : la 2e en ordre alphabétique (ex. « Oui » face à « Non »)."""
    return resultats["classes"][1] if resultats["tache"] == "classification" else None


def colonnes_constantes(resultats: dict, cle: str) -> list[str]:
    """
    Colonnes qui ont la même valeur sur toutes les lignes d'entraînement après préparation
    (ex. « Date (année) » si toutes les dates sont de 2024) : aucun modèle ne peut s'en servir,
    on ne les montre pas (elles fausseraient « a gardé N colonnes sur M »).
    """
    preparation = modele_par_cle(resultats, cle)["pipeline"].named_steps["preparation"]
    ecarts = preparation.transform(resultats["X_train"]).std(axis=0)
    return [nom for nom, ecart in zip(preparation.get_feature_names_out(), ecarts) if ecart == 0]


def tableau_coefficients(resultats: dict, classe=None) -> pd.DataFrame:
    """Une ligne par colonne, une colonne par modèle linéaire ; triées de la plus forte à la plus faible."""
    cles = modeles_lineaires_entraines(resultats)
    tableau = pd.DataFrame({nom_modele(cle, resultats["tache"]): coefficients_du_modele(resultats, cle, classe)
                            for cle in cles}, index=noms_colonnes(resultats, cles[0]))
    tableau = tableau.drop(index=colonnes_constantes(resultats, cles[0]))
    tableau.index.name = "Colonne"
    ordre = tableau.abs().max(axis=1).sort_values(ascending=False).index
    return tableau.loc[ordre]


def chemin_regularisation(resultats: dict, cle: str, classe=None) -> pd.DataFrame:
    """
    Les coefficients pour CHAQUE alpha de la grille (un modèle réentraîné par alpha, sur les données
    d'entraînement déjà préparées). Une ligne par alpha, une colonne par colonne du modèle.
    Avec Lasso, on voit les coefficients tomber à zéro les uns après les autres quand alpha grandit.
    Calculé à la première demande, puis gardé dans les résultats.
    """
    deja = resultats.setdefault("chemins", {})
    if (cle, classe) in deja:
        return deja[(cle, classe)]
    preparation = modele_par_cle(resultats, cle)["pipeline"].named_steps["preparation"]
    X_train, y = echantillon(resultats["X_train"], resultats["y_train"], limite_lignes(cle, resultats["tache"]))
    X = preparation.transform(X_train)
    part_l1 = PART_L1[cle]
    lignes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # « n'a pas convergé » pour les tout petits alphas : sans importance ici
        for alpha in ALPHAS:
            if resultats["tache"] == "classification":
                if part_l1 > 0:  # mêmes réglages que dans la comparaison (modules/ml.py)
                    modele = LogisticRegression(C=1 / alpha, l1_ratio=part_l1, solver="saga", tol=1e-3, max_iter=5000)
                else:
                    modele = LogisticRegression(C=1 / alpha, max_iter=5000)
                modele.fit(X, y)
                lignes.append(ligne_de_la_classe(modele.coef_, modele.classes_, classe))
            else:
                # Même mise à l'échelle de la cible que dans la comparaison, puis retour dans son unité
                moyenne, ecart = y.mean(), y.std(ddof=0) or 1.0
                algorithme = {"ridge": Ridge(alpha=alpha), "lasso": Lasso(alpha=alpha, max_iter=10_000),
                              "elasticnet": ElasticNet(alpha=alpha, l1_ratio=part_l1, max_iter=10_000)}[cle]
                lignes.append(algorithme.fit(X, (y - moyenne) / ecart).coef_ * ecart)
    chemin = pd.DataFrame(lignes, columns=preparation.get_feature_names_out(), index=pd.Index(ALPHAS, name="alpha"))
    chemin = chemin.drop(columns=colonnes_constantes(resultats, cle))
    deja[(cle, classe)] = chemin
    return chemin


def liste_de_noms(noms: list[str]) -> str:
    """« A », « B » et « C »."""
    noms = [f"« {n} »" for n in noms]
    return noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]


def phrase_interpretation(coefficients: pd.Series, nom: str, cible: str, tache: str, classe=None) -> str:
    """« Lasso a gardé 5 colonnes sur 12 ; les plus utiles sont… » (les plus gros coefficients en valeur absolue)."""
    gardes = coefficients[coefficients.abs() > SEUIL_ZERO]
    if gardes.empty:
        return (f"« {nom} » n'a gardé aucune colonne sur {len(coefficients)} : la pénalité les a toutes mises "
                f"à zéro, il prédit presque toujours la même valeur.")
    phrase = f"« {nom} » a gardé {len(gardes)} colonne(s) sur {len(coefficients)}"
    plus_utiles = gardes.abs().sort_values(ascending=False).index[:3].tolist()
    phrase += f" ; les plus utiles sont {liste_de_noms(plus_utiles)}." if len(gardes) > 1 else \
        f" : {liste_de_noms(plus_utiles)}."
    premiere = gardes[plus_utiles[0]]
    sens = "augmente" if premiere > 0 else "diminue"
    # Une colonne « Colonne = valeur » vient d'une catégorie : on parle d'appartenance, pas de hausse
    if " = " in plus_utiles[0]:
        cause = f"Le fait d'avoir « {plus_utiles[0]} »"
    else:
        cause = f"Une hausse d'un écart-type de « {plus_utiles[0]} »"
    if tache == "classification":
        phrase += f" {cause} {sens} la probabilité que « {cible} » vaille « {classe} »."
    else:
        phrase += (f" {cause} {sens} la prédiction de « {cible} » d'environ "
                   f"{format_nombre(round(abs(premiere), 2))}.")
    return phrase


# ---------------------------------------------------------------------------
# 3) Descente de gradient (démonstration)
# ---------------------------------------------------------------------------

def preparer_demo(df: pd.DataFrame, cible: str, colonnes: list[str], tache: str, classe=None) -> dict:
    """
    Les données de la démonstration, en tableaux NumPy :
    - X : les colonnes de nombres choisies, cellules vides remplacées par la médiane, puis mises à l'échelle
      (moyenne 0, écart-type 1 : sans ça, la descente avance très mal quand les colonnes ont des unités
      très différentes) ; les colonnes constantes sont retirées (elles n'apportent rien)
    - y : la cible (régression), ou 1 / 0 selon que la ligne est de la catégorie suivie (classification)
    """
    donnees = df.dropna(subset=[cible])
    if len(donnees) > MAX_LIGNES_DEMO:
        donnees = donnees.sample(MAX_LIGNES_DEMO, random_state=0)
    X = donnees[colonnes].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    constantes = [c for c in X.columns if X[c].std(ddof=0) == 0 or X[c].isna().all()]
    X = X.drop(columns=constantes)
    X = (X - X.mean()) / X.std(ddof=0)
    if tache == "classification":
        y = (donnees[cible].astype(str) == str(classe)).astype(float)
    else:
        y = pd.to_numeric(donnees[cible], errors="coerce").astype(float)
    correlees = [(a, b) for i, a in enumerate(X.columns) for b in X.columns[i + 1:]
                 if abs(X[a].corr(X[b])) > SEUIL_CORRELATION]
    return {"X": X.to_numpy(), "y": y.to_numpy(), "noms": list(X.columns), "constantes": constantes,
            "correlees": correlees, "logistique": tache == "classification"}


def sigmoide(z: np.ndarray) -> np.ndarray:
    """Transforme n'importe quel nombre en probabilité entre 0 et 1."""
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def erreur(X, y, w, b, logistique: bool, penalite: float) -> float:
    """
    Ce que la descente cherche à rendre le plus petit possible.
    - régression : erreur quadratique moyenne, moyenne de (prédiction - réalité)²
    - classification : perte logistique (« log loss ») + la petite pénalité L2 (voir descente_de_gradient)
    """
    z = X @ w + b
    if not logistique:
        return float(np.mean((z - y) ** 2))
    p = np.clip(sigmoide(z), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + penalite / 2 * np.sum(w ** 2))


def descente_de_gradient(X: np.ndarray, y: np.ndarray, taux: float, iterations: int,
                         logistique: bool = False, penalite: float = 0.0) -> dict:
    """
    Apprend w (un coefficient par colonne) et b (la constante) pas à pas.

    À chaque itération :
    1. on prédit avec les coefficients actuels
    2. on calcule l'écart entre la prédiction et la réalité
    3. le gradient dit dans quelle direction chaque coefficient fait MONTER l'erreur
    4. on fait un petit pas dans la direction opposée ; la taille du pas = taux × gradient

    Régression : erreur = moyenne(écart²), son gradient vaut 2 × Xᵀ·écart / n.
    Classification : la prédiction passe par la sigmoïde (une probabilité) et le gradient de la perte
    logistique vaut Xᵀ·écart / n. On ajoute « penalite × w » : la petite pénalité L2 (comme Ridge) que
    scikit-learn met par défaut, pour comparer les deux à armes égales.
    """
    n, m = X.shape
    w = np.zeros(m)                      # on part de coefficients nuls
    b = 0.0
    erreurs = [erreur(X, y, w, b, logistique, penalite)]
    historique = [w.copy()]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(iterations):
            z = X @ w + b                                        # 1. prédiction (avant la sigmoïde)
            prediction = sigmoide(z) if logistique else z
            ecart = prediction - y                               # 2. écart avec la réalité
            if logistique:
                gradient_w = X.T @ ecart / n + penalite * w      # 3. gradient de chaque coefficient
                gradient_b = ecart.mean()
            else:
                gradient_w = 2 * X.T @ ecart / n
                gradient_b = 2 * ecart.mean()
            w = w - taux * gradient_w                            # 4. un pas dans le sens qui fait baisser l'erreur
            b = b - taux * gradient_b
            erreurs.append(erreur(X, y, w, b, logistique, penalite))
            historique.append(w.copy())
            if not np.isfinite(erreurs[-1]) or erreurs[-1] > 1e6 * (erreurs[0] + 1):
                break                                            # l'erreur explose : inutile de continuer
    return {"w": w, "b": b, "erreurs": np.array(erreurs), "historique": np.array(historique)}


def penalite_sklearn(n: int, C: float = 1.0) -> float:
    """
    La pénalité L2 que scikit-learn ajoute par défaut à la régression logistique (C = 1).
    scikit-learn minimise « ½‖w‖² + C × somme des pertes » ; divisé par C × n, c'est « moyenne des pertes
    + (1 / (C × n)) / 2 × ‖w‖² » : la même chose que notre erreur avec penalite = 1 / (C × n).
    """
    return 1 / (C * n)


def solution_sklearn(X: np.ndarray, y: np.ndarray, logistique: bool) -> dict:
    """La solution exacte de scikit-learn, sur exactement les mêmes données."""
    if logistique:
        modele = LogisticRegression(C=1.0, tol=1e-10, max_iter=10_000).fit(X, y)
        w, b = modele.coef_[0], float(modele.intercept_[0])
    else:
        modele = LinearRegression().fit(X, y)
        w, b = modele.coef_, float(modele.intercept_)
    penalite = penalite_sklearn(len(y)) if logistique else 0.0
    return {"w": w, "b": b, "erreur": erreur(X, y, w, b, logistique, penalite)}


def diagnostiquer(resultat: dict, reference: dict, taux: float) -> dict:
    """
    Verdict sur la descente : « diverge » (taux trop grand), « lent » (pas encore arrivée),
    « oscille » (taux un peu grand) ou « ok ». Renvoie {"niveau", "message", "ecart_max"}.
    """
    erreurs = resultat["erreurs"]
    finale = erreurs[-1]
    ecart_max = float(np.max(np.abs(resultat["w"] - reference["w"]))) if np.all(np.isfinite(resultat["w"])) else np.inf
    if not np.isfinite(finale) or finale > erreurs[0]:
        return {"niveau": "diverge", "ecart_max": ecart_max,
                "message": f"Taux trop grand ({format_nombre(taux)}) : chaque pas dépasse le creux et l'erreur "
                           "grandit au lieu de baisser (divergence). Diminuez le taux d'apprentissage."}
    # « Arrivée » : l'erreur finale est à moins de 0,1 % de la meilleure erreur possible (celle de scikit-learn)
    if finale > reference["erreur"] * 1.001 + 1e-9:
        reste = 100 * (finale - reference["erreur"]) / max(reference["erreur"], 1e-12)
        return {"niveau": "lent", "ecart_max": ecart_max,
                "message": f"Pas encore arrivée : l'erreur est encore {format_nombre(round(reste, 1))} % au-dessus du "
                           "minimum. Le taux est trop petit (pas minuscules) ou il manque des itérations."}
    if np.any(np.diff(erreurs) > 1e-12 * max(erreurs[0], 1)):
        return {"niveau": "oscille", "ecart_max": ecart_max,
                "message": "Arrivée, mais l'erreur est parfois remontée en chemin : le taux est un peu grand "
                           "(les pas rebondissent d'un côté à l'autre du creux)."}
    return {"niveau": "ok", "ecart_max": ecart_max,
            "message": f"Arrivée : la descente retrouve la solution de scikit-learn (écart maximal entre les "
                       f"coefficients : {format_nombre(round(ecart_max, 4))})."}


def tableau_comparaison(demo: dict, resultat: dict, reference: dict) -> pd.DataFrame:
    """Coefficients trouvés par la descente et par scikit-learn, côte à côte."""
    noms = demo["noms"] + ["(constante b)"]
    return pd.DataFrame({"Colonne": noms,
                         "Descente de gradient": list(resultat["w"]) + [resultat["b"]],
                         "scikit-learn": list(reference["w"]) + [reference["b"]]})


# ---------------------------------------------------------------------------
# 4) L'équation de chaque modèle (régression) et les ajustements sur une seule colonne
# ---------------------------------------------------------------------------

MODELES_A_EQUATION = MODELES_LINEAIRES + ["polynomiale"]   # les modèles qui s'écrivent « b + w1 × … »
DEGRE_MAX = 5                                              # degré maximal du polynôme dans le schéma


def nombre_lisible(valeur: float) -> str:
    """1234,57 ; 0,52 ; 0,00345 (les petits poids gardent 3 chiffres significatifs ; un reste de calcul = 0)."""
    if abs(valeur) < 1e-9:
        return "0"
    texte = format_nombre(valeur) if abs(valeur) >= 1 else f"{valeur:.3g}".replace(".", ",")
    return texte.replace("-", "−")


def nom_terme(colonnes: list[str], puissances) -> str:
    """Le nom d'un terme polynomial : (1, 0) → « Âge », (2, 0) → « Âge² », (1, 1) → « Âge × Heures »."""
    morceaux = [colonne if p == 1 else f"{colonne}²" for colonne, p in zip(colonnes, puissances) if p]
    return " × ".join(morceaux)


def constante_du_modele(resultats: dict, cle: str) -> float:
    """Le « b » de l'équation (la prédiction quand tous les termes valent 0), dans l'unité de la cible."""
    modele = modele_par_cle(resultats, cle)["pipeline"].named_steps["modele"]
    if cle in MODELES_REGULARISES:
        # La cible avait été mise à l'échelle (y = y_echelle × écart-type + moyenne) : on revient à son unité
        modele = modele.best_estimator_
        return float(modele.regressor_.intercept_ * modele.transformer_.scale_[0] + modele.transformer_.mean_[0])
    return float(modele.intercept_)


def equation_du_modele(resultats: dict, cle: str) -> dict:
    """
    Régression seulement : prédiction = b + w1 × terme1 + w2 × terme2 + …
    - linéaire, Ridge, Lasso, ElasticNet : les poids sont remis dans l'UNITÉ D'ORIGINE des colonnes
      (effet de « +1 » sur la colonne, par ex. +1 an d'âge), en défaisant la mise à l'échelle de la préparation.
    - polynomiale : les termes (Âge², Âge × Heures) sont calculés sur les colonnes CENTRÉES-RÉDUITES
      (z = (valeur − moyenne) / écart-type) ; on garde donc les poids sur ces valeurs z.
    Une catégorie est une colonne 0/1 (« Filière = Physique ») : son poids est l'effet d'avoir cette valeur.
    Les colonnes constantes (même valeur partout) sont rangées dans b : l'équation reste exacte.
    Renvoie {"constante": b, "termes": tableau Poids / Terme / Valeur, "unite_origine": bool}.
    """
    pipeline = modele_par_cle(resultats, cle)["pipeline"]
    preparation = pipeline.named_steps["preparation"]
    poids = np.array(coefficients_du_modele(resultats, cle), dtype=float)
    constante = constante_du_modele(resultats, cle)

    # Nom, moyenne et écart-type de chaque terme vu par le modèle (dans l'ordre de la préparation)
    noms, moyennes, echelles = [], [], []
    for groupe, transformation, colonnes in preparation.transformers_:
        if groupe == "remainder":
            continue
        etapes = transformation.named_steps
        if "polynome" in etapes:
            puissances = etapes["polynome"].powers_
            noms += [nom_terme(colonnes, p) for p in puissances]
            moyennes += [0.0] * len(puissances)
            echelles += [1.0] * len(puissances)
        else:
            sortie = list(transformation.get_feature_names_out())
            noms += sortie
            if "echelle" in etapes:
                moyennes += list(etapes["echelle"].mean_)
                echelles += list(etapes["echelle"].scale_)
            else:
                moyennes += [0.0] * len(sortie)
                echelles += [1.0] * len(sortie)
    moyennes, echelles = np.array(moyennes), np.array(echelles)

    # Termes constants sur les données d'entraînement : leur effet (toujours le même) passe dans b
    valeurs = preparation.transform(resultats["X_train"])
    constants = valeurs.std(axis=0) == 0
    constante += float(np.sum(poids[constants] * valeurs[0, constants]))
    poids[constants] = 0.0

    # Défaire la mise à l'échelle : w × (x − moyenne) / écart-type = (w / écart-type) × x − w × moyenne / écart-type
    constante -= float(np.sum(poids * moyennes / echelles))
    poids = poids / echelles

    gardes = [i for i in range(len(noms)) if not constants[i]]
    termes = pd.DataFrame({"Poids": [f"w{numero}" for numero in range(1, len(gardes) + 1)],
                           "Terme": [noms[i] for i in gardes], "Valeur": [float(poids[i]) for i in gardes]})
    return {"constante": constante, "termes": termes, "unite_origine": cle != "polynomiale"}


def texte_equation(equation: dict, cible: str, maximum: int = 6) -> str:
    """« Note prédite = 4,1 + 0,52 × Âge − 1,3 × Absences + … » (les « maximum » premiers termes)."""
    texte = f"{cible} prédit = {nombre_lisible(equation['constante'])}"
    for ligne in equation["termes"].head(maximum).to_dict("records"):
        signe = "−" if ligne["Valeur"] < 0 else "+"
        texte += f" {signe} {nombre_lisible(abs(ligne['Valeur']))} × {ligne['Terme']}"
    if len(equation["termes"]) > maximum:
        texte += f" + … ({len(equation['termes']) - maximum} autre(s) terme(s))"
    return texte


def ajustement_une_colonne(df: pd.DataFrame, x: str, cible: str, degre: int) -> dict | None:
    """
    Le schéma de la régression simple (degré 1 : une droite) ou polynomiale (degré 2 à 5 : une courbe)
    de la cible selon UNE seule colonne : cible ≈ b0 + b1 × x + b2 × x² + …
    Calculé par NumPy (méthode des moindres carrés) sur les lignes où x et la cible sont remplis.
    Renvoie None s'il n'y a pas assez de valeurs différentes pour ce degré.
    """
    paires = df[[x, cible]].dropna()
    xs, ys = paires[x].astype(float).to_numpy(), paires[cible].astype(float).to_numpy()
    if len(np.unique(xs)) <= degre:
        return None
    # Polynomial.fit travaille sur des x ramenés entre −1 et 1 (calcul stable même avec des années ou des euros),
    # puis convert() redonne les coefficients pour les x d'origine
    coefficients = np.polynomial.Polynomial.fit(xs, ys, degre).convert().coef
    coefficients = np.pad(coefficients, (0, degre + 1 - len(coefficients)))   # coefficients nuls en fin de liste
    predits = np.polynomial.polynomial.polyval(xs, coefficients)
    r2 = 1 - np.sum((ys - predits) ** 2) / np.sum((ys - ys.mean()) ** 2)
    grille = np.linspace(xs.min(), xs.max(), 200)
    return {"degre": degre, "coefficients": [float(c) for c in coefficients], "r2": float(r2), "lignes": len(paires),
            "x": grille, "y": np.polynomial.polynomial.polyval(grille, coefficients)}


def texte_polynome(ajustement: dict, x: str, cible: str) -> str:
    """« Note ≈ 2,1 + 0,8 × Heures − 0,01 × Heures² »."""
    texte = f"{cible} ≈ {nombre_lisible(ajustement['coefficients'][0])}"
    for puissance, coefficient in enumerate(ajustement["coefficients"][1:], start=1):
        signe = "−" if coefficient < 0 else "+"
        exposant = {1: "", 2: "²", 3: "³", 4: "⁴", 5: "⁵"}[puissance]
        texte += f" {signe} {nombre_lisible(abs(coefficient))} × {x}{exposant}"
    return texte
