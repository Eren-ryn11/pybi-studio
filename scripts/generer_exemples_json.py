"""
Génère les 3 exemples JSON du dossier data/ (sans toucher aux fichiers CSV / Excel existants).

Lancement (depuis la racine du projet) :  python scripts/generer_exemples_json.py

Trois formats différents, pour tester la détection automatique de la structure :
- clients.json   : objet « enveloppe » ; les enregistrements sont dans data.clients (et une 2e table, meta.pays,
                   oblige à choisir le chemin) ; objets imbriqués (adresse, abonnement) ; listes dans une cellule
- capteurs.jsonl : JSON Lines (un objet par ligne) ; mesures imbriquées ; une colonne aux types mélangés
- produits.json  : dictionnaire de listes de même longueur (format « colonnes »), encodé en Windows-1252
Chaque fichier contient des valeurs manquantes (null) et des enregistrements en double.
"""

import json
from pathlib import Path

import numpy as np

DOSSIER_DATA = Path(__file__).resolve().parent.parent / "data"
aleatoire = np.random.default_rng(7)  # graine fixe : mêmes données à chaque exécution


def trouer(valeur, probabilite: float):
    """Remplace parfois une valeur par null (None en Python)."""
    return None if aleatoire.random() < probabilite else valeur


def avec_doublons(lignes: list, nb: int) -> list:
    """Recopie nb enregistrements au hasard, puis mélange."""
    copies = [dict(lignes[i]) for i in aleatoire.choice(len(lignes), size=nb, replace=False)]
    toutes = lignes + copies
    ordre = aleatoire.permutation(len(toutes))
    return [toutes[i] for i in ordre]


def generer_clients(n: int = 200) -> dict:
    villes = [("Alger", "16000"), ("Oran", "31000"), ("Constantine", "25000"), ("Annaba", "23000"), ("Blida", "09000")]
    formules = {"Essentiel": 9.9, "Confort": 19.9, "Premium": 34.9}
    clients = []
    for i in range(n):
        ville, code = villes[aleatoire.integers(len(villes))]
        formule = list(formules)[aleatoire.integers(3)]
        age = int(aleatoire.integers(18, 75))
        achats = [round(float(aleatoire.gamma(2, 25)), 2) for _ in range(aleatoire.integers(0, 6))]
        # La satisfaction dépend de la formule, du nombre d'achats et (un peu) de l'âge
        satisfaction = 5 + list(formules).index(formule) * 1.2 + len(achats) * 0.4 - age * 0.02 + aleatoire.normal(0, 0.8)
        clients.append({
            "id": f"C{i + 1:04d}",
            "age": trouer(age, 0.04),
            "adresse": {"ville": ville, "code_postal": code, "pays": "Algérie"},
            "abonnement": {"formule": formule, "prix_mensuel": formules[formule],
                           "anciennete_mois": trouer(int(aleatoire.integers(1, 60)), 0.05)},
            "achats": achats,
            "centres_interet": sorted(set(aleatoire.choice(["sport", "lecture", "voyage", "cuisine", "musique"],
                                                         size=aleatoire.integers(0, 4)).tolist())),
            "satisfaction": trouer(round(float(np.clip(satisfaction, 0, 10)), 1), 0.05),
        })
    return {"source": "Exemple PyBI Studio", "version": 2,
            "data": {"clients": avec_doublons(clients, 8)},
            "meta": {"pays": [{"code": "DZ", "nom": "Algérie"}, {"code": "FR", "nom": "France"}]}}


def generer_capteurs(n: int = 300) -> list:
    lignes = []
    for i in range(n):
        capteur = f"S{aleatoire.integers(1, 6)}"
        humidite = float(aleatoire.uniform(20, 90))
        temperature = 35 - humidite * 0.2 + aleatoire.normal(0, 2)   # plus humide = plus frais
        lignes.append({
            "horodatage": f"2026-03-{1 + i // 24:02d}T{i % 24:02d}:00:00",
            "capteur": capteur,
            "mesures": {"temperature": trouer(round(temperature, 2), 0.04),
                        "humidite": trouer(round(humidite, 1), 0.04),
                        "pression": round(float(aleatoire.normal(1013, 6)), 1)},
            "alerte": bool(temperature > 30),
            # Types mélangés : le plus souvent un nombre, parfois un code texte
            "code_zone": "Z-ext" if aleatoire.random() < 0.1 else int(aleatoire.integers(1, 4)),
        })
    return avec_doublons(lignes, 10)


def generer_produits(n: int = 150) -> dict:
    categories = ["Électroménager", "Jouets", "Librairie", "Décoration"]
    lignes = []
    for i in range(n):
        categorie = categories[aleatoire.integers(len(categories))]
        prix = round(float(aleatoire.uniform(5, 300)), 2)
        note = round(float(aleatoire.uniform(1, 5)), 1)
        ventes = int(max(0, 400 - prix * 0.9 + note * 40 + aleatoire.normal(0, 30)))
        lignes.append({"référence": f"P{i + 1:03d}", "catégorie": categorie, "prix": trouer(prix, 0.05),
                       "note_clients": trouer(note, 0.06), "ventes_mois": ventes,
                       "en_promotion": bool(aleatoire.random() < 0.3)})
    lignes = avec_doublons(lignes, 6)
    # Format « colonnes » : un dictionnaire {nom de colonne : liste des valeurs}
    return {cle: [ligne[cle] for ligne in lignes] for cle in lignes[0]}


if __name__ == "__main__":
    DOSSIER_DATA.mkdir(exist_ok=True)
    (DOSSIER_DATA / "clients.json").write_text(json.dumps(generer_clients(), ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    with open(DOSSIER_DATA / "capteurs.jsonl", "w", encoding="utf-8") as fichier:
        for ligne in generer_capteurs():
            fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    (DOSSIER_DATA / "produits.json").write_text(json.dumps(generer_produits(), ensure_ascii=False, indent=1),
                                                encoding="cp1252")
    print("3 exemples JSON générés dans", DOSSIER_DATA)
