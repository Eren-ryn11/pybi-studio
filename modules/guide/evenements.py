"""
Journal d'événements : ce que l'utilisateur (ou le guide) a fait dans l'application.

Ce module ne dépend PAS de Streamlit.

Un événement est un simple dictionnaire :
    {"numero": 3, "type": "etape_preparation", "source": "utilisateur",
     "details": {"description": "« Âge » : valeurs manquantes → remplacer par la médiane",
                 "lignes_avant": 255, "lignes_apres": 255, ...}}

Les fonctions details_... calculent les chiffres avec pandas, au moment de l'action :
le guide (et l'IA) ne fait que les reprendre, il n'invente jamais de chiffre.
"""

import pandas as pd

from modules.graphiques import colonnes_utilisees
from modules.kpi import calculer_kpi
from modules.ml import NOM_SCORE, modele_par_cle
from modules.preparation import decrire_etape_sure
from modules.qualite import format_nombre, masque_aberrantes


TYPES = {
    "donnees_chargees": "Données chargées",
    "page_visitee": "Page ouverte",
    "etape_preparation": "Étape de préparation",
    "etape_annulee": "Étape annulée",
    "preparation_effacee": "Retour aux données originales",
    "graphique_ajoute": "Graphique ajouté au dashboard",
    "kpi_ajoute": "KPI ajouté au dashboard",
    "dashboard_construit": "Dashboard construit",
    "filtre_modifie": "Filtres modifiés",
    "modele_entraine": "Modèle entraîné",
    "correlations_analysees": "Corrélations analysées",
}

# Événements qui méritent un commentaire et une question de compréhension.
# (Ouvrir une page ou annuler n'est pas une « action d'analyse ».)
EVENEMENTS_A_COMMENTER = {"donnees_chargees", "etape_preparation", "graphique_ajoute", "kpi_ajoute",
                          "dashboard_construit", "filtre_modifie", "modele_entraine"}

TAILLE_MAX_JOURNAL = 300  # au-delà, on oublie les plus anciens (la mémoire reste légère)


def ajouter(journal: list[dict], type_evenement: str, details: dict, source: str = "utilisateur") -> list[dict]:
    """Renvoie le journal complété (le numéro ne fait qu'augmenter, même si on oublie les anciens)."""
    numero = journal[-1]["numero"] + 1 if journal else 1
    evenement = {"numero": numero, "type": type_evenement, "source": source, "details": details}
    return (journal + [evenement])[-TAILLE_MAX_JOURNAL:]


def depuis(journal: list[dict], numero: int) -> list[dict]:
    """Événements arrivés APRÈS le numéro donné."""
    return [e for e in journal if e["numero"] > numero]


def dernier_numero(journal: list[dict]) -> int:
    return journal[-1]["numero"] if journal else 0


# ---------------------------------------------------------------------------
# Détails (chiffres calculés par pandas)
# ---------------------------------------------------------------------------

def details_chargement(df: pd.DataFrame, nom_fichier: str) -> dict:
    return {"fichier": nom_fichier, "lignes": len(df), "colonnes": df.shape[1],
            "cellules_vides": int(df.isna().sum().sum()), "doublons": int(df.duplicated().sum())}


def details_etape(avant: pd.DataFrame, apres: pd.DataFrame, etape: dict) -> dict:
    """Ce qu'a changé une étape de préparation : lignes, cellules vides, et la colonne concernée."""
    details = {
        "etape": etape,
        "description": decrire_etape_sure(etape),
        "lignes_avant": len(avant), "lignes_apres": len(apres),
        "vides_avant": int(avant.isna().sum().sum()), "vides_apres": int(apres.isna().sum().sum()),
    }
    colonne = etape.get("colonne")
    if colonne in avant.columns:
        details["valeurs_differentes_avant"] = int(avant[colonne].nunique())
        details["aberrantes_avant"] = int(masque_aberrantes(avant[colonne]).sum())
        nouveau_nom = etape.get("nouveau_nom", colonne).strip() if etape["action"] == "renommer" else colonne
        if nouveau_nom in apres.columns:
            details["valeurs_differentes_apres"] = int(apres[nouveau_nom].nunique())
    return details


def details_element(element: dict, df: pd.DataFrame) -> dict:
    """Un graphique ou un KPI ajouté au dashboard (la valeur du KPI est calculée tout de suite)."""
    definition = element["definition"]
    details = {"genre": element["genre"], "titre": element["titre"], "definition": definition}
    if element["genre"] == "kpi":
        details["colonnes"] = [definition["colonne"]] if definition.get("colonne") else []
        details["valeur"] = calculer_kpi(df, definition)["texte"]
    else:
        details["colonnes"] = colonnes_utilisees(definition)
    return details


def details_filtres(page: str, filtres: list[dict], nb_lignes: int, nb_total: int) -> dict:
    return {"page": page, "filtres": filtres, "lignes_restantes": nb_lignes, "lignes_total": nb_total}


def details_modele(resultats: dict) -> dict:
    """Résumé d'un entraînement (les scores viennent de scikit-learn)."""
    meilleur = modele_par_cle(resultats, resultats["meilleur"])
    reference = modele_par_cle(resultats, "reference")
    nom_score = NOM_SCORE[resultats["tache"]]
    return {
        "cible": resultats["cible"], "tache": resultats["tache"], "colonnes": resultats["colonnes"],
        "meilleur": meilleur["nom"], "nom_score": nom_score,
        "score": round(meilleur["metriques"][nom_score], 3),
        "score_reference": round(reference["metriques"][nom_score], 3),
        "verdict": resultats["verdict"]["niveau"], "nb_alertes": len(resultats["alertes"]),
    }


# ---------------------------------------------------------------------------
# Phrases
# ---------------------------------------------------------------------------

def decrire(evenement: dict) -> str:
    """Une phrase factuelle, avec les chiffres de pandas."""
    d = evenement["details"]
    genre = evenement["type"]
    if genre == "donnees_chargees":
        return f"« {d['fichier']} » chargé : {d['lignes']} lignes, {d['colonnes']} colonnes."
    if genre == "page_visitee":
        return f"Page « {d['titre']} » ouverte."
    if genre == "etape_preparation":
        texte = d["description"]
        if d["lignes_apres"] != d["lignes_avant"]:
            texte += f" ({d['lignes_avant']} → {d['lignes_apres']} lignes)"
        elif d["vides_apres"] != d["vides_avant"]:
            texte += f" ({d['vides_avant']} → {d['vides_apres']} cellules vides)"
        return texte + "."
    if genre == "etape_annulee":
        return f"Étape annulée : {d['description']}."
    if genre == "preparation_effacee":
        return "Retour aux données originales (toute la préparation est effacée)."
    if genre == "graphique_ajoute":
        return f"Graphique « {d['titre']} » ajouté au dashboard."
    if genre == "kpi_ajoute":
        return f"KPI « {d['titre']} » ajouté au dashboard (valeur : {d['valeur']})."
    if genre == "dashboard_construit":
        return f"Dashboard construit : {d['nb_kpis']} KPI et {d['nb_graphiques']} graphique(s)."
    if genre == "filtre_modifie":
        pourcentage = format_nombre(round(100 * d["lignes_restantes"] / max(d["lignes_total"], 1)))
        return (f"Filtres de la page {d['page']} : {d['lignes_restantes']} ligne(s) gardée(s) "
                f"sur {d['lignes_total']} ({pourcentage} %).")
    if genre == "modele_entraine":
        return (f"Modèle entraîné pour prédire « {d['cible']} » : {d['meilleur']}, {d['nom_score']} = "
                f"{format_nombre(d['score'])} (référence naïve : {format_nombre(d['score_reference'])}), "
                f"verdict « {d['verdict']} ».")
    return TYPES.get(genre, genre)
