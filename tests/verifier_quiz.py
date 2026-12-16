"""
Vérification du Bloc C : le mode Quiz.

Chaque bonne réponse est RECALCULÉE ici, indépendamment de modules/quiz.py : boucles Python simples
(sommes, comptes, tri, quantiles et corrélation écrits à la main), sans groupby ni median de pandas.

1) Toutes les bonnes réponses, sur les 6 fichiers d'exemple × 3 niveaux × plusieurs graines
2) Règles des QCM : bonne réponse unique, jamais plus longue, options mélangées, mauvaises réponses réelles
3) Ambiguïtés : égalité en tête, cellules vides, colonne constante
4) Fichiers difficiles : minuscule, sans nombre, une seule ligne, textes vides
5) Correction (tolérance, virgule, texte invalide) et bilan
6) Questions de Machine Learning sur de vrais modèles (verdict, importance, surapprentissage, fuite)
7) Reformulation par l'IA : chiffres, noms et réponse protégés ; rien d'autre que les textes n'est envoyé
8) « Montre-moi » : chaque action passe la liste blanche du guide et donne des flèches
9) Page Quiz (AppTest) : génération, réponses, score, « Montre-moi », sans IA
10) Sécurité : ni eval ni exec ; données d'origine intactes
"""

import ast
import json
import math
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import pandas as pd
from streamlit.testing.v1 import AppTest

from modules import ml, quiz
from modules.chargement import charger_fichier
from modules.graphiques import TYPES_GRAPHIQUES, suggerer_graphique
from modules.guide import guidage, mode_scripte
from modules.guide.actions import valider_action
from modules.guide.llm_groq import ErreurLLM
from modules.qualite import detecter_problemes

FICHIERS = ["etudiants.csv", "ventes.csv", "ingenierie.xlsx", "clients.json", "capteurs.jsonl", "produits.json"]
GRAINES = [0, 1, 2, 3]


def charger(fichier: str) -> pd.DataFrame:
    return charger_fichier(fichier, (RACINE / "data" / fichier).read_bytes())[0]


# ---------------------------------------------------------------------------
# Calculs indépendants (Python pur)
# ---------------------------------------------------------------------------

def vide(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT


def valeurs(df, colonne) -> list[float]:
    return [float(v) for v in df[colonne].tolist() if not vide(v)]


def paires(df, cle, valeur):
    """(clé, valeur) des lignes où les deux cellules sont remplies."""
    return [(str(k), float(v)) for k, v in zip(df[cle].tolist(), df[valeur].tolist()) if not vide(k) and not vide(v)]


def mediane(liste):
    s = sorted(liste)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def quantile(liste, p):
    """Interpolation linéaire entre les deux valeurs voisines (même définition que les tableurs)."""
    s = sorted(liste)
    position = (len(s) - 1) * p
    bas = int(math.floor(position))
    haut = min(bas + 1, len(s) - 1)
    return s[bas] + (s[haut] - s[bas]) * (position - bas)


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    return sxy / math.sqrt(sxx * syy)


def par_groupe(df, cle, valeur):
    groupes = {}
    for k, v in paires(df, cle, valeur):
        groupes.setdefault(k, []).append(v)
    return groupes


def premier_net(scores: dict) -> str:
    """La clé du plus grand score, en vérifiant qu'il n'y a pas d'égalité en tête."""
    ordre = sorted(scores, key=scores.get, reverse=True)
    a, b = scores[ordre[0]], scores[ordre[1]]
    assert abs(a - b) > 0.01 * max(abs(a), abs(b)) - 1e-9, ("égalité en tête", scores)
    return ordre[0]


def proche(a, b, tolerance=1e-6):
    return abs(float(a) - float(b)) <= tolerance


def recalculer(df: pd.DataFrame, q: dict, resultats=None):
    """Renvoie la bonne réponse recalculée indépendamment (ou None si elle se contrôle autrement)."""
    genre = q["id"].split("|")[0]
    p = q["parametres"]
    if genre == "moyenne_max":
        groupes = par_groupe(df, p["categorie"], p["valeur"])
        return premier_net({k: sum(v) / len(v) for k, v in groupes.items()})
    if genre == "graphique_barres":
        comptes = {}
        for k in df[p["categorie"]].tolist():
            if not vide(k):
                comptes[str(k)] = comptes.get(str(k), 0) + 1
        ordre = sorted(comptes, key=comptes.get, reverse=True)
        assert comptes[ordre[0]] > comptes[ordre[1]], "égalité"
        return ordre[0]
    if genre == "graphique_boites":
        groupes = par_groupe(df, p["categorie"], p["valeur"])
        return premier_net({k: mediane(v) for k, v in groupes.items()})
    if genre == "lignes_seuil":
        return sum(1 for v in valeurs(df, p["valeur"]) if v > p["seuil"])
    if genre == "plus_manquants":
        comptes = {c: sum(1 for v in df[c].tolist() if vide(v)) for c in df.columns}
        ordre = sorted(comptes, key=comptes.get, reverse=True)
        assert comptes[ordre[0]] > comptes[ordre[1]], "égalité"
        return ordre[0]
    if genre == "doublons":
        vues, doubles = set(), 0
        for ligne in df.astype(str).itertuples(index=False):
            doubles += ligne in vues
            vues.add(ligne)
        return "Vrai" if doubles else "Faux"
    if genre == "mediane":
        return round(mediane(valeurs(df, p["valeur"])), 2)
    if genre == "moyenne_mediane":
        liste = valeurs(df, p["valeur"])
        return "Vrai" if sum(liste) / len(liste) > mediane(liste) else "Faux"
    if genre == "aberrantes":
        liste = valeurs(df, p["valeur"])
        q1, q3 = quantile(liste, 0.25), quantile(liste, 0.75)
        return sum(1 for v in liste if v < q1 - 1.5 * (q3 - q1) or v > q3 + 1.5 * (q3 - q1))
    if genre == "correlation":
        nombres = quiz.colonnes_nombres(df, {c: quiz.role_colonne(df[c]) for c in df.columns})
        scores = {}
        for i, a in enumerate(nombres):
            for b in nombres[i + 1:]:
                lignes = [(x, y) for x, y in zip(df[a].tolist(), df[b].tolist()) if not vide(x) and not vide(y)]
                scores[f"{a} et {b}"] = abs(pearson([float(x) for x, _ in lignes], [float(y) for _, y in lignes]))
        return premier_net(scores)
    if genre == "graphique_nuage":
        lignes = [(x, y) for x, y in zip(df[p["x"]].tolist(), df[p["y"]].tolist()) if not vide(x) and not vide(y)]
        return "Vrai" if pearson([float(x) for x, _ in lignes], [float(y) for _, y in lignes]) > 0 else "Faux"
    if genre == "concept_mediane":
        return mediane(p["valeurs"])
    if genre == "concept_iqr":
        return round(p["q3"] + 1.5 * (p["q3"] - p["q1"]), 4)
    if genre == "concept_rappel":
        return round(100 * p["trouves"] / p["vrais"], 1)
    if genre == "concept_surapprentissage":
        return "Vrai" if p["appris"] - p["nouveau"] > 15 else "Faux"
    fixes = {"concept_r2": "Pas mieux que prédire la moyenne", "concept_regularisation": "Limiter le surapprentissage",
             "concept_gradient": "L'erreur augmente au lieu de baisser"}
    if genre in fixes:
        return fixes[genre]
    if genre == "quel_graphique":   # la règle de l'application (page Visualisation)
        return TYPES_GRAPHIQUES[suggerer_graphique(df, p["x"], p["y"])[0]]
    if genre == "preparation":
        types = {(pb["type"], pb["colonne"]) for pb in detecter_problemes(df)}
        assert (p["probleme"], p["colonne"]) in types
        return {"Lignes en double": "Supprimer les doublons", "Valeurs manquantes": "Valeurs manquantes",
                "Textes incohérents": "Harmoniser les textes", "Valeurs aberrantes": "Valeurs aberrantes",
                "Nombres écrits en texte": "Changer le type d'une colonne",
                "Colonne constante": "Supprimer une colonne"}[p["probleme"]]
    if genre == "tache":
        return "Vrai" if ml.detecter_tache(df[p["colonne"]].dropna())[0] == "regression" else "Faux"
    if genre == "modele_fiable":
        return quiz.VERDICTS[resultats["verdict"]["niveau"]]
    if genre == "importance":
        lignes = list(zip(resultats["importances"]["Colonne"], resultats["importances"]["Importance"]))
        return max(lignes, key=lambda l: l[1])[0]
    if genre == "surapprentissage_modele":
        meilleur = next(m for m in resultats["modeles"] if m["cle"] == resultats["meilleur"])
        return "Vrai" if meilleur["score_entrainement"] - meilleur["cv_moyenne"] > 0.15 else "Faux"
    if genre == "fuite":
        roles = {c: quiz.role_colonne(df[c]) for c in df.columns}
        tache = ml.detecter_tache(df[p["cible"]].dropna())[0]
        fuites = ml.detecter_fuites(df, p["cible"], [c for c in df.columns if c != p["cible"] and roles[c] in
                                                     ("nombre", "categorie")], tache)
        return p["colonne"] if p["colonne"] in [f["colonne"] for f in fuites] else "(pas une fuite)"
    raise AssertionError(f"question inconnue : {q['id']}")


def controler(df, q, resultats=None):
    attendu = recalculer(df, q, resultats)
    if q["format"] == "nombre":
        assert proche(q["bonne"], attendu, 1e-6), (q["id"], q["bonne"], attendu)
        assert quiz.corriger(q, attendu)["juste"], q["id"]
    else:
        assert q["bonne"] == attendu, (q["id"], q["bonne"], attendu)
        assert quiz.corriger(q, attendu)["juste"], q["id"]


# ---------------------------------------------------------------------------
# 1) et 2) Toutes les bonnes réponses + règles des QCM
# ---------------------------------------------------------------------------

def verifier_reponses():
    print("1) Bonnes réponses recalculées indépendamment (6 fichiers × 3 niveaux × 4 graines)")
    print("2) Règles des QCM")
    total, genres, positions = 0, set(), {}
    for fichier in FICHIERS:
        df = charger(fichier)
        for niveau in quiz.NIVEAUX:
            for graine in GRAINES:
                resultat = quiz.generer_quiz(df, niveau, 10, None, graine)
                assert len(resultat["questions"]) == 10, (fichier, niveau, resultat["message"])
                assert len({q["id"] for q in resultat["questions"]}) == 10, "question en double"
                for q in resultat["questions"]:
                    assert quiz.verifier_question(q) == [], (q["id"], quiz.verifier_question(q))
                    controler(df, q)
                    if q["format"] == "qcm":
                        autres = [o for o in q["options"] if o != q["bonne"]]
                        assert q["options"].count(q["bonne"]) == 1
                        assert len(q["bonne"]) <= min(len(o) for o in autres), (q["id"], q["options"])
                        positions.setdefault(q["id"].split("|")[0], set()).add(q["options"].index(q["bonne"]))
                        if q["id"].split("|")[0] in ("moyenne_max", "graphique_barres", "graphique_boites"):
                            reelles = {str(v).strip() for v in df[q["parametres"]["categorie"]].dropna()}
                            assert set(autres) <= reelles, ("mauvaise réponse inventée", autres)
                        if q["id"] == "plus_manquants":
                            assert set(autres) <= set(map(str, df.columns))
                    total += 1
                    genres.add(q["id"].split("|")[0])
    print(f"   ✔ {total} questions : chaque bonne réponse est égale au recalcul (sommes, moyennes, médianes, "
          "quantiles, corrélations écrites à la main)")
    print(f"   ✔ {len(genres)} sortes de questions rencontrées : {', '.join(sorted(genres))}")
    melangees = [g for g, p in positions.items() if len(p) > 1]
    assert len(melangees) >= len(positions) - 1, positions
    print(f"   ✔ QCM : bonne réponse unique, jamais plus longue qu'une autre option, mauvaises réponses tirées des "
          f"vraies catégories / colonnes ; position de la bonne réponse variable ({len(melangees)}/{len(positions)} "
          "sortes de QCM)")
    assert len(set(quiz.VERDICTS.values())) == 3 and len({len(v) for v in quiz.VERDICTS.values()}) == 1
    print("   ✔ les 3 verdicts de fiabilité ont exactement la même longueur visible")


# ---------------------------------------------------------------------------
# 3) Ambiguïtés
# ---------------------------------------------------------------------------

def verifier_ambiguites():
    print("3) Ambiguïtés")
    # Égalité en tête des moyennes et des manquants : aucune question
    df = pd.DataFrame({"g": ["a", "a", "b", "b", "c", "c", "d", "d"] * 3, "v": [1.0, 3, 2, 2, 0, 1, 0, 0] * 3,
                       "w": [None, 1.0, None, 2, 3, 4, 5, 6] * 3, "x": [None, 1.0, None, 2, 3, 4, 5, 6] * 3})
    ctx = quiz.contexte(df, None, 0)
    assert not [q for q in quiz.q_moyenne_max(df, ctx) if q["parametres"]["valeur"] == "v"], "égalité a/b ignorée"
    assert list(quiz.q_plus_manquants(df, ctx)) == []
    print("   ✔ égalité en tête (moyennes 2 et 2 ; 6 et 6 cellules vides) : la question n'est pas posée")
    # Les cellules vides sont ignorées dans le calcul et l'énoncé le dit
    df2 = pd.DataFrame({"g": list("aabbcc") * 4, "v": [10.0, None, 1, 2, 5, 6] * 4})
    q = next(quiz.q_moyenne_max(df2, quiz.contexte(df2, None, 0)))
    assert q["bonne"] == "a" and "vides sont ignorées" in q["enonce"]
    print("   ✔ cellules vides : ignorées (moyenne de « a » = 10, pas 5) et l'énoncé le précise")
    # Seuil jamais égal à une valeur (pas de doute sur « strictement supérieur »)
    for fichier in FICHIERS:
        df = charger(fichier)
        for q in quiz.q_lignes_seuil(df, quiz.contexte(df, None, 0)):
            assert not (df[q["parametres"]["valeur"]] == q["parametres"]["seuil"]).any()
    print("   ✔ « lignes au-dessus d'un seuil » : le seuil n'est jamais égal à une valeur du fichier")
    # Moyenne et médiane trop proches : pas de vrai / faux
    df3 = pd.DataFrame({"v": [1.0, 2, 3, 4, 5] * 5})
    assert list(quiz.q_moyenne_mediane(df3, quiz.contexte(df3, None, 0))) == []
    print("   ✔ moyenne = médiane : la question « moyenne > médiane » n'est pas posée")


# ---------------------------------------------------------------------------
# 4) Fichiers difficiles
# ---------------------------------------------------------------------------

def verifier_fichiers_difficiles():
    print("4) Fichiers difficiles")
    cas = {
        "minuscule (2 lignes)": pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}),
        "sans colonne de nombres": pd.DataFrame({"ville": ["Paris", "Lyon", "Nice", "Paris", "Lyon"] * 4,
                                                 "couleur": ["rouge", "bleu", "vert", "bleu", "rouge"] * 4}),
        "une seule ligne": pd.DataFrame({"a": [1]}),
        "textes vides": pd.DataFrame({"t": ["", None, "x"]}),
        "tout vide": pd.DataFrame({"a": [None, None], "b": [None, None]}),
    }
    for nom, df in cas.items():
        for niveau in quiz.NIVEAUX:
            resultat = quiz.generer_quiz(df, niveau, 5)
            assert len(resultat["questions"]) == 5, (nom, niveau)
            for q in resultat["questions"]:
                assert quiz.verifier_question(q) == []
                controler(df, q)
        print(f"   ✔ {nom} : 5 questions valides à chaque niveau (complétées par des questions de concepts)")


# ---------------------------------------------------------------------------
# 5) Correction et bilan
# ---------------------------------------------------------------------------

def verifier_correction():
    print("5) Correction et bilan")
    q = quiz.question("t", "chiffres", "debutant", "nombre", "?", 12.5, "calcul", tolerance=0.1)
    assert quiz.corriger(q, "12,5")["juste"] and quiz.corriger(q, "12.58")["juste"]
    assert quiz.corriger(q, " 12 ,6 ")["juste"] and not quiz.corriger(q, "12,7")["juste"]
    assert not quiz.corriger(q, "douze")["juste"] and quiz.corriger(q, "douze")["reponse"] == "(pas un nombre)"
    exacte = quiz.question("t", "chiffres", "debutant", "nombre", "?", 1234, "calcul", tolerance=0)
    assert quiz.corriger(exacte, "1 234")["juste"] and not quiz.corriger(exacte, "1235")["juste"]
    print("   ✔ réponse numérique : virgule ou point, espaces des milliers, tolérance respectée, texte refusé")
    v = quiz.question("v", "concept", "debutant", "vrai_faux", "?", "Vrai", "calcul", terme="Médiane")
    m = quiz.question("m", "methode", "debutant", "qcm", "?", "ab", "calcul", options=["ab", "cd", "ef"], terme="IQR")
    resume = quiz.bilan([q, v, m], [quiz.corriger(q, "12,5"), quiz.corriger(v, "Faux"), quiz.corriger(m, "ab")])
    assert (resume["justes"], resume["total"], resume["pourcentage"]) == (2, 3, 67)
    assert resume["themes_a_revoir"] == ["Concepts"] and resume["termes_a_revoir"] == ["Médiane"]
    print("   ✔ bilan : 2 / 3 = 67 %, point à revoir « Concepts », mini-cours « Médiane »")
    for terme in {q["terme"] for f in FICHIERS[:2] for n in quiz.NIVEAUX
                  for q in quiz.generer_quiz(charger(f), n, 15)["questions"] if q["terme"]}:
        assert terme in mode_scripte.LEXIQUE, terme
    for terme in ["Médiane", "IQR", "R²", "Rappel", "Surapprentissage", "Régularisation", "Descente de gradient"]:
        assert terme in mode_scripte.LEXIQUE
    print("   ✔ chaque notion citée a un mini-cours (dont R², rappel, régularisation, descente de gradient)")


# ---------------------------------------------------------------------------
# 6) Questions de Machine Learning
# ---------------------------------------------------------------------------

def verifier_ml():
    print("6) Questions sur de vrais modèles")
    vues = set()
    for fichier, cible in [("etudiants.csv", "Moyenne"), ("ingenierie.xlsx", None), ("ventes.csv", None)]:
        df = charger(fichier)
        cible = cible or ml.cible_par_defaut(df, list(df.columns))
        tache = ml.detecter_tache(df[cible].dropna())[0]
        resultats = ml.entrainer_et_comparer(df, cible, [c for c in df.columns if c != cible], tache)
        ctx = quiz.contexte(df, resultats, 0)
        for generateur in (quiz.q_modele_fiable, quiz.q_importance, quiz.q_surapprentissage_modele, quiz.q_fuite):
            for q in generateur(df, ctx):
                assert quiz.verifier_question(q) == []
                controler(df, q, resultats)
                vues.add(q["id"].split("|")[0])
        avance = quiz.generer_quiz(df, "avance", 10, resultats, 0)["questions"]
        assert any(q["theme"] == "ml" for q in avance)
    assert {"modele_fiable", "importance", "surapprentissage_modele", "fuite"} <= vues, vues
    print("   ✔ verdict de fiabilité, colonne la plus importante, surapprentissage et fuite de données : "
          "réponses égales aux résultats de scikit-learn")
    df = charger("etudiants.csv")
    q = next(quiz.q_fuite(df, quiz.contexte(df, None, 0)))
    print(f"   ✔ fuite détectée sur etudiants.csv : « {q['bonne']} » pour prédire « {q['parametres']['cible']} »")


# ---------------------------------------------------------------------------
# 7) Reformulation par l'IA
# ---------------------------------------------------------------------------

def verifier_reformulation():
    print("7) Reformulation par l'IA (facultative)")
    df = charger("ventes.csv")
    questions = quiz.generer_quiz(df, "debutant", 6, None, 3)["questions"]
    envois = []

    def fidele(messages):
        envois.append(messages)
        demande = json.loads(messages[1]["content"])["textes"]
        return {"textes": {cle: "Petite question : " + texte for cle, texte in demande.items()}}

    retour = quiz.reformuler(questions, fidele)
    assert not retour["refus"] and all(q.get("reformule") for q in retour["questions"])
    assert [q["bonne"] for q in retour["questions"]] == [q["bonne"] for q in questions]
    assert [q["options"] for q in retour["questions"]] == [q["options"] for q in questions]
    contenu = envois[0][1]["content"]
    assert '"options"' not in contenu and '"bonne"' not in contenu and len(contenu) < 20_000
    print("   ✔ texte fidèle : accepté ; options et bonnes réponses jamais envoyées ni modifiées")

    def tricheuse(messages):
        demande = json.loads(messages[1]["content"])["textes"]
        return {"textes": {cle: texte + " (environ 999)" for cle, texte in demande.items()}}

    retour = quiz.reformuler(questions, tricheuse)
    assert len(retour["refus"]) == 12 and not any(q.get("reformule") for q in retour["questions"])
    print("   ✔ chiffre ajouté (999) : les 12 textes sont refusés, originaux gardés")

    def oublieuse(messages):
        demande = json.loads(messages[1]["content"])["textes"]
        return {"textes": {cle: texte.replace("«", "").replace("»", "") for cle, texte in demande.items()}}

    retour = quiz.reformuler(questions, oublieuse)
    assert all("nom" in r for r in retour["refus"]) and retour["refus"]
    qcm = next(q for q in questions if q["format"] == "qcm" and q["bonne"] not in q["enonce"])
    i = questions.index(qcm)
    retour = quiz.reformuler(questions, lambda m: {"textes": {f"{i}.enonce": qcm["enonce"] + " Indice : " + qcm["bonne"]}})
    assert any("réponse" in r for r in retour["refus"])
    print("   ✔ nom entre « » supprimé, ou réponse glissée dans l'énoncé : refusé")

    def en_panne(messages):
        raise ErreurLLM("Groq indisponible", "reseau")

    retour = quiz.reformuler(questions, en_panne)
    assert retour["erreur"] and [q["enonce"] for q in retour["questions"]] == [q["enonce"] for q in questions]
    print("   ✔ IA en panne : message clair, quiz inchangé")


# ---------------------------------------------------------------------------
# 8) « Montre-moi »
# ---------------------------------------------------------------------------

def verifier_montrer():
    print("8) « Montre-moi comment trouver la réponse »")
    vus, nb = set(), 0
    for fichier in FICHIERS:
        df = charger(fichier)
        for niveau in quiz.NIVEAUX:
            for q in quiz.generer_quiz(df, niveau, 15, None, 1)["questions"]:
                if not q["montrer"]:
                    continue
                action = q["montrer"]["action"]
                if action:
                    action = valider_action(action, df, [], mode_scripte.TERMES)   # lève ErreurAction si refusée
                suivi = guidage.nouveau_guidage(q["montrer"]["etape"], action, 0, 1)
                assert suivi and suivi["micro"], q["id"]
                vus.add(action["nom"] if action else "repère de page")
                nb += 1
    print(f"   ✔ {nb} boutons : chaque action passe la liste blanche du guide et produit des flèches "
          f"({', '.join(sorted(vus))})")


# ---------------------------------------------------------------------------
# 9) La page Quiz
# ---------------------------------------------------------------------------

def lancer(df, nom):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=240)
    if df is not None:
        app.session_state["donnees"] = df
        app.session_state["donnees_originales"] = df.copy()
        app.session_state["nom_fichier"] = nom
        app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
        app.session_state["historique"] = []
    app.run()
    app.switch_page("vues/quiz.py").run()
    assert not app.exception, app.exception
    return app


def repondre(app, juste: bool):
    """Répond à toutes les questions (juste ou faux exprès) en lisant la bonne réponse dans l'état du quiz."""
    etat = app.session_state["quiz"]
    for i, q in enumerate(etat["questions"]):
        cle = f"quiz_reponse_{etat['graine']}_{i}"
        if q["format"] == "nombre":
            valeur = float(q["bonne"]) if juste else float(q["bonne"]) + 10 * (q["tolerance"] + 1)
            app.text_input(key=cle).set_value(str(valeur).replace(".", ",")).run()
        else:
            options = q["options"]
            app.radio(key=cle).set_value(q["bonne"] if juste else next(o for o in options if o != q["bonne"])).run()
        app.button(key=f"quiz_valider_{i}").click().run()
        assert not app.exception, app.exception


def verifier_page():
    print("9) Page Quiz (AppTest)")
    app = lancer(None, "")
    assert any("Aucun dataset" in i.value for i in app.info)
    print("   ✔ sans données : message et lien vers la page Données")
    for fichier, niveau in [("etudiants.csv", "debutant"), ("clients.json", "intermediaire"),
                            ("capteurs.jsonl", "avance")]:
        df = charger(fichier)
        app = lancer(df, fichier)
        app.segmented_control(key="quiz_niveau").set_value(niveau).run()
        app.slider(key="quiz_nombre").set_value(4).run()
        app.button[[b.label for b in app.button].index("Générer le quiz")].click().run()
        assert len(app.session_state["quiz"]["questions"]) == 4
        assert any("mode sans IA" in c.value for c in app.caption)
        repondre(app, juste=fichier != "clients.json")
        score = next(m for m in app.metric if m.label == "Score")
        attendu = "4 / 4" if fichier != "clients.json" else "0 / 4"
        assert score.value == attendu, score.value
        textes = " ".join(m.value for m in app.markdown)
        assert "Le calcul." in textes
        if fichier == "clients.json":
            assert "Points à revoir" in textes and app.error
        print(f"   ✔ {fichier} niveau {quiz.NIVEAUX[niveau]} : 4 questions, correction immédiate (calcul expliqué), "
              f"score {score.value}")
    # « Montre-moi » : ouvre la bonne page avec les flèches du guide (même sans analyse démarrée)
    df = charger("ventes.csv")
    app = lancer(df, "ventes.csv")
    app.button[[b.label for b in app.button].index("Générer le quiz")].click().run()
    repondre(app, juste=True)
    etat = app.session_state["quiz"]
    i = next(i for i, q in enumerate(etat["questions"]) if q["montrer"] and q["montrer"]["etape"] == "visualisation")
    app.button(key=f"quiz_montrer_{i}").click().run()
    assert not app.exception, app.exception
    suivi = app.session_state["guide"]["guidage"]
    assert suivi and suivi["etape"] == "visualisation"
    assert all(m["cible"]["libelle"] != "Ajouter au dashboard" for m in suivi["micro"])
    assert any(t.label.endswith("Graphique") for t in app.tabs), "la page Visualisation n'est pas ouverte"
    assert any("Guidage" in m.value for m in app.markdown), "carte du guidage absente"
    print(f"   ✔ « Montre-moi » : page Visualisation ouverte, {len(suivi['micro'])} flèches du guide préparées "
          "(sans « Ajouter au dashboard »), carte de guidage affichée")
    # Avec une fausse IA : bouton de reformulation, chiffres protégés
    app = lancer(df, "ventes.csv")
    app.session_state["llm_de_test"] = lambda m: {"textes": {c: t + " 4242" for c, t in
                                                            json.loads(m[1]["content"])["textes"].items()}}
    app.button[[b.label for b in app.button].index("Générer le quiz")].click().run()
    app.button[[b.label for b in app.button].index("Reformuler les questions avec l'IA")].click().run()
    assert not app.exception and any("texte d'origine conservé" in c.value for c in app.caption)
    print("   ✔ avec IA (fausse) : reformulation qui ajoute « 4242 » refusée et affichée comme telle")


# ---------------------------------------------------------------------------
# 10) Sécurité
# ---------------------------------------------------------------------------

def verifier_securite():
    print("10) Sécurité et données d'origine")
    for fichier in ["modules/quiz.py", "vues/quiz.py"]:
        arbre = ast.parse((RACINE / fichier).read_text(encoding="utf-8"))
        appels = {n.func.id for n in ast.walk(arbre) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert not appels & {"eval", "exec", "compile", "__import__"}, fichier
    print("   ✔ ni eval, ni exec, ni compile dans le quiz")
    for fichier in FICHIERS:
        df = charger(fichier)
        copie = df.copy()
        for niveau in quiz.NIVEAUX:
            quiz.generer_quiz(df, niveau, 10)
        pd.testing.assert_frame_equal(df, copie)
    print("   ✔ générer des quiz ne modifie jamais les données")


if __name__ == "__main__":
    avant = {f: (RACINE / "data" / f).read_bytes() for f in FICHIERS}
    verifier_reponses()
    verifier_ambiguites()
    verifier_fichiers_difficiles()
    verifier_correction()
    verifier_ml()
    verifier_reformulation()
    verifier_montrer()
    verifier_page()
    verifier_securite()
    assert all((RACINE / "data" / f).read_bytes() == contenu for f, contenu in avant.items())
    print("   ✔ fichiers de data/ intacts")
    print("\nTOUT EST BON")
