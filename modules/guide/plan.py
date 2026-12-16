"""
Plan d'analyse du guide.

Ce module ne dépend PAS de Streamlit.

- resumer_dataset    : ce que le guide (et l'IA) sait du dataset : noms, types, statistiques.
                       JAMAIS les lignes elles-mêmes.
- proposer_objectifs : 3 questions concrètes auxquelles le dataset permet de répondre
- construire_plan    : les étapes utiles pour un objectif (les autres sont sautées, avec la raison)
- action_suggeree    : l'action concrète conseillée pour l'étape en cours (« Fais-le pour moi »)
- instructions_action: où cliquer pour faire cette action soi-même (« Montre-moi »)

Un objectif est un dictionnaire :
    {"type": "comparaison", "texte": "Quelle « Région » a le « CA » moyen le plus élevé ?",
     "colonnes": ["Région", "CA"], "cible": None, "pourquoi": "..."}
"""

import re
import unicodedata

import pandas as pd

from modules.graphiques import AGREGATIONS, PERIODES, TYPES_GRAPHIQUES, colonnes_groupe, colonnes_par_role
from modules.kpi import CALCULS
from modules.ml import analyser_explicatives, cible_par_defaut, detecter_fuites, detecter_tache, probleme_cible
from modules.preparation import (
    CASSES, METHODES_ABERRANTES, METHODES_MANQUANTS, TYPES, ErreurPreparation, apercu_effet, effet_nul,
)
from modules.qualite import calculer_score, detecter_problemes, format_nombre
from modules.types_colonnes import detecter_type, role_colonne


# Pages de l'application : clé utilisée par le guide -> titre et fichier
PAGES = {
    "donnees": {"titre": "Données", "fichier": "vues/donnees.py"},
    "qualite": {"titre": "Qualité", "fichier": "vues/qualite.py"},
    "preparation": {"titre": "Préparation", "fichier": "vues/preparation.py"},
    "visualisation": {"titre": "Visualisation", "fichier": "vues/visualisation.py"},
    "dashboard": {"titre": "Dashboard", "fichier": "vues/dashboard.py"},
    "machine_learning": {"titre": "Machine Learning", "fichier": "vues/machine_learning.py"},
}

TYPES_OBJECTIF = {
    "prediction": "Prédire une colonne",
    "comparaison": "Comparer des groupes",
    "evolution": "Suivre une évolution dans le temps",
    "relation": "Étudier le lien entre deux nombres",
    "exploration": "Décrire les données",
}

# Libellés de la page Préparation (menu « Opération ») pour chaque action.
# Ils doivent rester identiques à ceux de vues/preparation.py : les tests le vérifient.
OPERATIONS_PREPARATION = {
    "supprimer_doublons": "Supprimer les doublons",
    "valeurs_manquantes": "Valeurs manquantes",
    "harmoniser_texte": "Harmoniser les textes",
    "valeurs_aberrantes": "Valeurs aberrantes",
    "changer_type": "Changer le type d'une colonne",
    "renommer": "Renommer une colonne",
    "supprimer_colonne": "Supprimer une colonne",
}

# Les étapes possibles d'une analyse, dans l'ordre.
# « repere » = texte visible sur la page, mis en surbrillance par « Montre-moi ».
ETAPES = {
    "chargement": {"titre": "Charger les données", "page": "donnees", "repere": "Utiliser un exemple"},
    "qualite": {"titre": "Examiner la qualité", "page": "qualite", "repere": "Problèmes détectés"},
    "preparation": {"titre": "Préparer les données", "page": "preparation", "repere": "Nouvelle action"},
    "visualisation": {"titre": "Visualiser", "page": "visualisation", "repere": "Axe X"},
    "machine_learning": {"titre": "Entraîner un modèle", "page": "machine_learning", "repere": "Colonne à prédire"},
    "dashboard": {"titre": "Construire le dashboard", "page": "dashboard", "repere": "Filtres globaux"},
}

# Ordre de traitement des problèmes de qualité : d'abord ce qui fausse tout le reste.
PRIORITE_PROBLEMES = ["Lignes en double", "Dates écrites en texte", "Nombres écrits en texte", "Textes incohérents",
                      "Valeurs manquantes", "Valeurs aberrantes", "Colonne vide", "Colonne constante"]


# ---------------------------------------------------------------------------
# Outils sur le texte
# ---------------------------------------------------------------------------

def normaliser(texte: str) -> str:
    """Minuscules, sans accents : « Région » -> « region » (pour comparer des textes)."""
    texte = unicodedata.normalize("NFD", str(texte).lower())
    return "".join(c for c in texte if unicodedata.category(c) != "Mn").replace("’", "'")


def colonnes_mentionnees(texte: str, df: pd.DataFrame) -> list[str]:
    """
    Colonnes citées dans une phrase, dans l'ordre où elles apparaissent.
    « Chiffre d'affaires (€) » est reconnu si la phrase contient « chiffre d'affaires ».
    """
    phrase = normaliser(texte)
    mots_phrase = re.findall(r"\w+", phrase)
    trouvees = []
    for colonne in df.columns:
        nom = normaliser(colonne)
        nom_court = nom.split(" (")[0].strip()  # sans l'unité entre parenthèses
        for variante in (nom, nom_court):
            position = phrase.find(variante) if len(variante) >= 2 else -1
            if position >= 0:
                trouvees.append((position, -len(variante), colonne))
                break
        else:
            # Sinon, par mots : « note de maths » trouve « Note maths », « heures d'étude » trouve
            # « Heures d'étude / semaine » (au moins deux mots de 4 lettres ou plus en commun)
            mots = [m for m in re.findall(r"\w+", nom_court) if len(m) >= 4]
            communs = [m for m in mots if m in mots_phrase]
            if len(communs) >= 2:
                trouvees.append((phrase.find(communs[0]), -len(nom), colonne))
    # Si deux colonnes commencent au même endroit, la plus longue (la plus précise) passe d'abord
    resultat = []
    for _, _, colonne in sorted(trouvees):
        if colonne not in resultat:
            resultat.append(colonne)
    return resultat


def nombre(valeur) -> str:
    return format_nombre(round(float(valeur), 2))


# ---------------------------------------------------------------------------
# Résumé du dataset (c'est TOUT ce qui est envoyé à l'IA sur les données)
# ---------------------------------------------------------------------------

def resumer_dataset(df: pd.DataFrame, max_colonnes: int = 40) -> dict:
    """Noms, types et statistiques calculées par pandas. Aucune ligne du fichier n'est recopiée."""
    colonnes = []
    for colonne in list(df.columns)[:max_colonnes]:
        serie = df[colonne]
        infos = {"nom": colonne, "type": detecter_type(serie), "role": role_colonne(serie),
                 "manquants_pct": round(100 * serie.isna().mean(), 1), "valeurs_differentes": int(serie.nunique())}
        remplies = serie.dropna()
        if infos["role"] == "nombre" and not remplies.empty:
            infos.update(min=round(float(remplies.min()), 2), mediane=round(float(remplies.median()), 2),
                         moyenne=round(float(remplies.mean()), 2), max=round(float(remplies.max()), 2))
        elif infos["role"] == "date" and not remplies.empty:
            infos.update(debut=f"{remplies.min():%Y-%m-%d}", fin=f"{remplies.max():%Y-%m-%d}")
        elif not remplies.empty and infos["valeurs_differentes"] <= 50:
            # Effectifs des 5 catégories les plus fréquentes (une statistique, pas des lignes).
            # Pas pour un identifiant ou un texte libre : ce seraient de vraies valeurs du fichier.
            infos["plus_frequentes"] = {str(k): int(v) for k, v in remplies.astype(str).value_counts().head(5).items()}
        colonnes.append(infos)

    problemes = detecter_problemes(df)
    return {
        "nb_lignes": len(df), "nb_colonnes": df.shape[1], "colonnes": colonnes,
        "score_qualite": calculer_score(df, problemes)["score"],
        "problemes": [{"type": p["type"], "colonne": p["colonne"], "gravite": p["gravite"]} for p in problemes[:8]],
    }


# ---------------------------------------------------------------------------
# Objectifs
# ---------------------------------------------------------------------------

def colonnes_categories(df: pd.DataFrame) -> list[str]:
    """Catégories utilisables pour comparer : entre 2 et 20 valeurs différentes."""
    return [c for c in colonnes_groupe(df) if role_colonne(df[c]) == "categorie"]


def colonnes_quantites(df: pd.DataFrame) -> list[str]:
    """Nombres « variés » (plus de 10 valeurs) : des quantités, pas des codes 0/1."""
    return [c for c in colonnes_par_role(df, "nombre") if df[c].nunique() > 10]


def objectif_prediction(df: pd.DataFrame) -> dict | None:
    candidates = [c for c in df.columns if role_colonne(df[c]) != "date"]
    if not candidates:
        return None
    cible = cible_par_defaut(df, candidates)
    tache, _ = detecter_tache(df[cible])
    if probleme_cible(df[cible], tache):
        return None
    if tache == "classification":
        effectifs = df[cible].astype(str).value_counts(normalize=True)
        pourquoi = (f"« {cible} » a {len(effectifs)} valeurs ; la plus fréquente (« {effectifs.index[0]} ») "
                    f"représente {nombre(100 * effectifs.iloc[0])} % des lignes.")
    else:
        pourquoi = (f"« {cible} » varie de {nombre(df[cible].min())} à {nombre(df[cible].max())} "
                    f"(médiane {nombre(df[cible].median())}).")
    return {"type": "prediction", "texte": f"Peut-on prédire « {cible} » à partir des autres colonnes ?",
            "colonnes": [cible], "cible": cible, "pourquoi": pourquoi}


def objectif_comparaison(df: pd.DataFrame, exclure: list[str]) -> dict | None:
    """Le couple (catégorie, nombre) où les moyennes des groupes sont les plus différentes."""
    meilleur = None
    for categorie in [c for c in colonnes_categories(df) if c not in exclure][:10]:
        for quantite in colonnes_quantites(df)[:10]:
            moyennes = df.groupby(categorie)[quantite].mean().dropna()
            ecart_type = df[quantite].std()
            if len(moyennes) < 2 or not ecart_type:
                continue
            ecart = moyennes.std() / ecart_type  # différence entre groupes, rapportée à la variation totale
            if meilleur is None or ecart > meilleur[0]:
                meilleur = (ecart, categorie, quantite, moyennes)
    if meilleur is None:
        return None
    _, categorie, quantite, moyennes = meilleur
    return {"type": "comparaison",
            "texte": f"Comment « {quantite} » varie-t-il selon « {categorie} » ?",
            "colonnes": [categorie, quantite], "cible": None,
            "pourquoi": f"La moyenne de « {quantite} » va de {nombre(moyennes.min())} (« {moyennes.idxmin()} ») "
                        f"à {nombre(moyennes.max())} (« {moyennes.idxmax()} ») selon « {categorie} »."}


def objectif_evolution(df: pd.DataFrame) -> dict | None:
    dates = colonnes_par_role(df, "date")
    quantites = colonnes_quantites(df)
    if not dates or not quantites:
        return None
    date, quantite = dates[0], quantites[0]
    return {"type": "evolution", "texte": f"Comment évolue « {quantite} » dans le temps ?",
            "colonnes": [date, quantite], "cible": None,
            "pourquoi": f"« {date} » couvre la période du {df[date].min():%d/%m/%Y} au {df[date].max():%d/%m/%Y}."}


def objectif_relation(df: pd.DataFrame) -> dict | None:
    quantites = colonnes_quantites(df)[:15]
    if len(quantites) < 2:
        return None
    correlations = df[quantites].corr().abs()
    paires = [(correlations.loc[a, b], a, b) for i, a in enumerate(quantites) for b in quantites[i + 1:]
              if pd.notna(correlations.loc[a, b])]
    if not paires:
        return None
    valeur, a, b = max(paires)
    return {"type": "relation", "texte": f"Y a-t-il un lien entre « {a} » et « {b} » ?",
            "colonnes": [a, b], "cible": None,
            "pourquoi": f"Leur corrélation vaut {nombre(df[a].corr(df[b]))} (de -1 à 1 ; 0 = aucun lien en ligne droite)."}


def objectif_exploration(df: pd.DataFrame) -> dict:
    colonne = (colonnes_categories(df) or colonnes_quantites(df) or list(df.columns))[0]
    return {"type": "exploration", "texte": f"Comment se répartissent les valeurs de « {colonne} » ?",
            "colonnes": [colonne], "cible": None,
            "pourquoi": f"{len(df)} lignes et {df.shape[1]} colonnes à découvrir."}


def proposer_objectifs(df: pd.DataFrame) -> list[dict]:
    """Trois objectifs différents, adaptés aux colonnes du dataset (avec chiffres pandas)."""
    objectifs = []
    prediction = objectif_prediction(df)
    # La colonne à prédire n'est pas réutilisée pour la comparaison : les 3 objectifs restent différents
    autres = [objectif_comparaison(df, exclure=prediction["colonnes"] if prediction else []),
              objectif_evolution(df), objectif_relation(df)]
    for objectif in [prediction, *autres]:
        if objectif and len(objectifs) < 3:
            objectifs.append(objectif)
    if len(objectifs) < 3:
        objectifs.append(objectif_exploration(df))
    return objectifs


def valider_objectif(objectif, df: pd.DataFrame) -> dict | None:
    """Vérifie un objectif (par exemple proposé par l'IA). Renvoie None s'il est inutilisable."""
    if not isinstance(objectif, dict) or objectif.get("type") not in TYPES_OBJECTIF:
        return None
    colonnes = [c for c in objectif.get("colonnes") or [] if isinstance(c, str) and c in df.columns]
    cible = objectif.get("cible") if objectif.get("cible") in df.columns else None
    if objectif["type"] == "prediction":
        cible = cible or next((c for c in colonnes if role_colonne(df[c]) != "date"), None)
        if cible is None or probleme_cible(df[cible], detecter_tache(df[cible])[0]):
            return None
        colonnes = [cible] + [c for c in colonnes if c != cible]
    if not colonnes:
        return None
    texte = str(objectif.get("texte") or TYPES_OBJECTIF[objectif["type"]])[:300]
    return {"type": objectif["type"], "texte": texte, "colonnes": colonnes, "cible": cible,
            "pourquoi": str(objectif.get("pourquoi") or "")[:300]}


# ---------------------------------------------------------------------------
# Plan d'étapes
# ---------------------------------------------------------------------------

RAISONS_VISUALISATION = {
    "prediction": "Voir comment se répartit la colonne à prédire avant d'entraîner un modèle.",
    "comparaison": "Comparer les groupes en un coup d'œil.",
    "evolution": "Voir la tendance au fil du temps.",
    "relation": "Voir si les deux nombres varient ensemble.",
    "exploration": "Découvrir la répartition des valeurs.",
}


def construire_plan(objectif: dict, df: pd.DataFrame | None) -> list[dict]:
    """Les étapes utiles pour cet objectif. Une étape inutile est « sautée », avec sa raison."""
    def etape(cle, raison, statut="a_faire"):
        return {"cle": cle, "titre": ETAPES[cle]["titre"], "raison": raison, "statut": statut}

    plan = [etape("chargement", "Mettre les données dans l'application.", "fait" if df is not None else "a_faire"),
            etape("qualite", "Repérer les problèmes (vides, doublons, erreurs) avant de tirer des conclusions.")]

    # Même règle que les suggestions de « Fais-le pour moi » : l'étape est utile s'il reste quelque chose à corriger
    if df is None:
        plan.append(etape("preparation", "Corriger les problèmes trouvés."))
    else:
        score = calculer_score(df, detecter_problemes(df))["score"]
        if suggestion_preparation(df, objectif) is not None:
            plan.append(etape("preparation", f"Corriger les problèmes qui gênent ton analyse (score qualité {score}/100)."))
        else:
            plan.append(etape("preparation", f"Aucun problème gênant pour ton but (score qualité {score}/100).", "sautee"))

    plan.append(etape("visualisation", RAISONS_VISUALISATION[objectif["type"]]))
    if objectif["type"] == "prediction":
        plan.append(etape("machine_learning", f"Entraîner et évaluer un modèle qui prédit « {objectif['cible']} »."))
        plan.append(etape("dashboard", "Le résultat d'une prédiction se lit dans la page Machine Learning.", "sautee"))
    else:
        plan.append(etape("machine_learning", "Ton objectif ne demande pas de prédiction.", "sautee"))
        plan.append(etape("dashboard", "Rassembler les résultats pour les présenter ou les exporter."))
    return plan


def etape_courante(plan: list[dict]) -> dict | None:
    return next((e for e in plan if e["statut"] == "a_faire"), None)


def etape_terminee(cle: str, evenements: list[dict], contexte: dict) -> bool:
    """
    Une étape est terminée quand le journal le prouve (événements depuis le début de l'analyse).
    contexte : {"donnees_chargees": bool, "preparation_terminee": bool, "nb_elements_dashboard": int}
    """
    types = [e["type"] for e in evenements]
    pages = [e["details"].get("page_cle") for e in evenements if e["type"] == "page_visitee"]
    if cle == "chargement":
        return contexte["donnees_chargees"]
    if cle == "qualite":
        return "qualite" in pages
    if cle == "preparation":
        return contexte["preparation_terminee"]
    if cle == "visualisation":
        return "graphique_ajoute" in types or "dashboard_construit" in types
    if cle == "machine_learning":
        return "modele_entraine" in types
    if cle == "dashboard":
        return contexte["nb_elements_dashboard"] >= 2 and "dashboard" in pages
    return False


def avancer_plan(plan: list[dict], evenements: list[dict], contexte: dict) -> list[dict]:
    """Marque les étapes terminées, dans l'ordre. Renvoie celles qui viennent d'être terminées."""
    terminees = []
    for etape in plan:
        if etape["statut"] != "a_faire":
            continue
        if not etape_terminee(etape["cle"], evenements, contexte):
            break  # on avance dans l'ordre : on s'arrête à la première étape non terminée
        etape["statut"] = "fait"
        terminees.append(etape)
    return terminees


# ---------------------------------------------------------------------------
# Action conseillée pour une étape (sous forme d'action de la liste blanche)
# ---------------------------------------------------------------------------

def etape_pour_probleme(probleme: dict, df: pd.DataFrame, objectif: dict) -> dict | None:
    """Traduit un problème de qualité en étape de préparation."""
    colonne, genre = probleme["colonne"], probleme["type"]
    if genre == "Lignes en double":
        return {"action": "supprimer_doublons"}
    if genre == "Dates écrites en texte":
        return {"action": "changer_type", "colonne": colonne, "nouveau_type": "date"}
    if genre == "Nombres écrits en texte":
        return {"action": "changer_type", "colonne": colonne, "nouveau_type": "nombre"}
    if genre == "Textes incohérents":
        return {"action": "harmoniser_texte", "colonne": colonne, "casse": "plus_frequente"}
    if genre == "Valeurs manquantes":
        if colonne == objectif.get("cible"):
            # Remplir la colonne à prédire reviendrait à inventer des réponses : on retire ces lignes.
            return {"action": "valeurs_manquantes", "colonne": colonne, "methode": "supprimer"}
        if df[colonne].isna().mean() >= 0.5 and colonne not in objectif["colonnes"]:
            return {"action": "supprimer_colonne", "colonne": colonne}
        methode = "mediane" if role_colonne(df[colonne]) == "nombre" else "plus_frequente"
        return {"action": "valeurs_manquantes", "colonne": colonne, "methode": methode}
    if genre == "Valeurs aberrantes" and colonne in objectif["colonnes"]:
        # Une valeur extrême peut être un vrai cas (une très grosse vente...) :
        # on ne la corrige que si elle touche directement le but.
        return {"action": "valeurs_aberrantes", "colonne": colonne, "methode": "plafonner"}
    if genre in ("Colonne vide", "Colonne constante") and colonne not in objectif["colonnes"]:
        return {"action": "supprimer_colonne", "colonne": colonne}
    return None


def suggestion_preparation(df: pd.DataFrame, objectif: dict) -> dict | None:
    """La prochaine étape de préparation utile (ou None s'il n'y a plus rien d'important)."""
    problemes = [p for p in detecter_problemes(df)
                 if p["gravite"] != "Faible" or p["colonne"] in objectif["colonnes"]]
    # D'abord par type de problème, puis les colonnes de l'objectif en premier
    problemes.sort(key=lambda p: (PRIORITE_PROBLEMES.index(p["type"]) if p["type"] in PRIORITE_PROBLEMES else 99,
                                  p["colonne"] not in objectif["colonnes"]))
    for probleme in problemes:
        etape = etape_pour_probleme(probleme, df, objectif)
        if etape is None:
            continue
        try:
            if not effet_nul(apercu_effet(df, etape)):
                return etape
        except ErreurPreparation:
            continue
    return None


def graphique_pour_objectif(objectif: dict, df: pd.DataFrame) -> dict:
    """Définition du graphique qui répond le mieux à l'objectif."""
    colonnes = [c for c in objectif["colonnes"] if c in df.columns]
    genre = objectif["type"]
    if genre == "comparaison" and len(colonnes) == 2:
        return {"type": "barres", "x": colonnes[0], "y": colonnes[1], "agregation": "moyenne", "tri": "decroissant"}
    if genre == "evolution" and len(colonnes) == 2 and role_colonne(df[colonnes[0]]) == "date":
        return {"type": "lignes", "x": colonnes[0], "y": colonnes[1], "agregation": "somme", "periode": "mois"}
    if genre == "relation" and len(colonnes) == 2:
        return {"type": "nuage", "x": colonnes[0], "y": colonnes[1]}
    colonne = colonnes[0]
    if role_colonne(df[colonne]) == "nombre" and df[colonne].nunique() > 10:
        return {"type": "histogramme", "x": colonne, "y": None}
    return {"type": "barres", "x": colonne, "y": None, "tri": "decroissant"}


def meme_graphique(a: dict, b: dict) -> bool:
    return all(a.get(cle) == b.get(cle) for cle in ("type", "x", "y"))


def dashboard_pour_objectif(objectif: dict, df: pd.DataFrame, existants: list[dict]) -> dict:
    """
    Paramètres de construire_dashboard : 2 KPI et 2 graphiques autour de l'objectif.
    existants : éléments déjà dans le dashboard (on ne les ajoute pas une seconde fois).
    """
    graphique = graphique_pour_objectif(objectif, df)
    quantite = next((c for c in objectif["colonnes"] if c in colonnes_quantites(df)), None)
    kpis = [{"colonne": None, "calcul": "nombre", "libelle": "Nombre de lignes"}]
    if quantite:
        kpis.append({"colonne": quantite, "calcul": "moyenne", "libelle": f"Moyenne de {quantite}"})
    graphiques = [graphique]
    categorie = next((c for c in colonnes_categories(df) if c not in objectif["colonnes"]), None)
    if categorie:
        genre = "camembert" if df[categorie].nunique() <= 6 else "barres"
        graphiques.append({"type": genre, "x": categorie, "y": quantite, "agregation": "somme" if quantite else "nombre"})
    graphiques = [g for g in graphiques
                  if not any(e["genre"] == "graphique" and meme_graphique(g, e["definition"]) for e in existants)]
    kpis = [k for k in kpis if not any(e["genre"] == "kpi" and e["definition"].get("colonne") == k["colonne"]
                                       and e["definition"].get("calcul") == k["calcul"] for e in existants)]
    return {"titre": objectif["texte"], "kpis": kpis, "graphiques": graphiques}


def action_suggeree(cle: str, df: pd.DataFrame | None, objectif: dict, exemples: list[str],
                    elements_dashboard: list[dict] | None = None) -> dict | None:
    """L'action (format liste blanche) que « Fais-le pour moi » exécuterait pour cette étape."""
    if cle == "chargement":
        return {"nom": "choisir_exemple", "parametres": {"fichier": exemples[0]}} if exemples else None
    if df is None:
        return None
    if cle == "qualite":
        return {"nom": "aller_a_la_page", "parametres": {"page": "qualite"}}
    if cle == "preparation":
        etape = suggestion_preparation(df, objectif)
        return {"nom": "appliquer_etape_preparation", "parametres": {"etape": etape}} if etape else None
    if cle == "visualisation":
        return {"nom": "definir_graphique", "parametres": {"definition": graphique_pour_objectif(objectif, df)}}
    if cle == "machine_learning":
        # Colonnes cochées par défaut dans la page, SAUF celles qui donnent directement la réponse (fuites)
        cible = objectif["cible"]
        colonnes = [a["colonne"] for a in analyser_explicatives(df, cible) if a["inclure"]]
        fuites = [f["colonne"] for f in detecter_fuites(df, cible, colonnes, detecter_tache(df[cible])[0])]
        parametres = {"cible": cible, "colonnes": [c for c in colonnes if c not in fuites] or colonnes}
        if fuites:
            parametres["fuites_ecartees"] = fuites
        return {"nom": "entrainer_modele", "parametres": parametres}
    if cle == "dashboard":
        parametres = dashboard_pour_objectif(objectif, df, elements_dashboard or [])
        if not parametres["kpis"] and not parametres["graphiques"]:
            return {"nom": "aller_a_la_page", "parametres": {"page": "dashboard"}}  # tout y est déjà
        return {"nom": "construire_dashboard", "parametres": parametres}
    return None


# ---------------------------------------------------------------------------
# « Montre-moi » : instructions localisées (libellés réels de l'interface)
# ---------------------------------------------------------------------------

def instructions_action(action: dict) -> tuple[str, str, str]:
    """
    Renvoie (page, instructions, repère à mettre en surbrillance) pour faire l'action soi-même.
    Les mots en gras sont les libellés exacts des pages.
    """
    nom, p = action["nom"], action["parametres"]
    if nom == "choisir_exemple":
        return ("donnees", f"Va dans **Données**, ouvre l'onglet **Utiliser un exemple**, choisis « {p['fichier']} » "
                           "dans **Dataset d'exemple**, puis clique sur **Charger cet exemple**.", "Utiliser un exemple")
    if nom == "aller_a_la_page":
        page = p["page"]
        repere = next((e["repere"] for e in ETAPES.values() if e["page"] == page), PAGES[page]["titre"])
        textes = {"qualite": "Va dans **Qualité** : regarde le **score sur 100**, puis lis la section "
                             "**Problèmes détectés**, du plus grave au moins grave."}
        return page, textes.get(page, f"Va dans **{PAGES[page]['titre']}** (menu de gauche)."), repere
    if nom == "appliquer_etape_preparation":
        etape = p["etape"]
        texte = (f"Va dans **Préparation**, descends jusqu'à **Nouvelle action**. Dans **Opération**, choisis "
                 f"« {OPERATIONS_PREPARATION[etape['action']]} »")
        if etape.get("colonne"):
            texte += f", puis dans **Colonne** choisis « {etape['colonne']} »"
        choix = {"valeurs_manquantes": METHODES_MANQUANTS, "valeurs_aberrantes": METHODES_ABERRANTES}
        if etape["action"] in choix:
            texte += f", coche « {choix[etape['action']][etape['methode']]} »"
        elif etape["action"] == "harmoniser_texte":
            texte += f", coche « {CASSES[etape['casse']]} »"
        elif etape["action"] == "changer_type":
            texte += f", dans **Nouveau type** coche « {TYPES[etape['nouveau_type']]} »"
        elif etape["action"] == "renommer":
            texte += f", écris « {etape['nouveau_nom']} » dans **Nouveau nom**"
        return "preparation", texte + ". Vérifie l'**Aperçu de l'effet**, puis clique sur **Appliquer**.", "Nouvelle action"
    if nom == "definir_graphique":
        d = p["definition"]
        texte = (f"Va dans **Visualisation**, onglet **Graphique**. Dans **Axe X** choisis « {d['x']} », "
                 f"dans **Axe Y (valeur)** « {d['y'] if d.get('y') else '(aucune : compter les lignes)'} », "
                 f"puis **Type de graphique** = « {TYPES_GRAPHIQUES[d['type']]} »")
        if d.get("y") and d["type"] in ("barres", "lignes", "camembert"):
            texte += f" et **Calcul** = « {AGREGATIONS[d.get('agregation', 'somme')]} »"
        if d.get("periode"):
            texte += f", **Regrouper les dates par** « {PERIODES[d['periode']]} »"
        return "visualisation", texte + ". Clique enfin sur **Ajouter au dashboard**.", "Axe X"
    if nom == "ajouter_kpi":
        colonne = p.get("colonne") or "(toutes les lignes)"
        return ("visualisation", f"Va dans **Visualisation**, onglet **Indicateur (KPI)**. **Colonne du KPI** = "
                                 f"« {colonne} », **Calcul du KPI** = « {CALCULS[p['calcul']]} », puis clique sur "
                                 "**Ajouter le KPI au dashboard**.", "Indicateur (KPI)")
    if nom == "definir_filtre":
        return ("dashboard", f"Va dans **Dashboard**, ouvre **Filtres globaux**, ajoute « {p['filtre']['colonne']} » "
                             "dans **Filtrer sur les colonnes**, puis règle les valeurs à garder.", "Filtres globaux")
    if nom == "construire_dashboard":
        return ("visualisation", "Pour chaque graphique et KPI : va dans **Visualisation**, règle-le puis clique sur "
                                 "**Ajouter au dashboard**. Ouvre ensuite la page **Dashboard**.", "Axe X")
    if nom == "entrainer_modele":
        return ("machine_learning", f"Va dans **Machine Learning**. Dans **Colonne à prédire**, choisis "
                                    f"« {p['cible']} », garde les **Colonnes explicatives** proposées, puis clique "
                                    "sur **Entraîner les modèles**.", "Colonne à prédire")
    if nom == "analyser_correlations":
        texte = "Va dans **Visualisation**, onglet **Corrélations**."
        if p.get("cible"):
            texte += (f" Dans **Variable cible (facultatif)**, choisis « {p['cible']} », puis lis le classement "
                      "**Force du lien avec la cible**.")
        return "visualisation", texte, "Corrélations"
    return "donnees", "Utilise le menu de gauche.", ""
