"""
Vérification du bloc A : import JSON / JSON Lines.
Lancer : python tests/verifier_json.py

1) Les 3 exemples JSON de data/ : lignes, colonnes, valeurs manquantes et valeurs, comparées à un aplatissement
   INDÉPENDANT (une petite fonction récursive écrite ici, sans json_normalize)
2) Toutes les formes : liste d'objets, JSON Lines, enveloppe, chemin imbriqué, plusieurs chemins,
   dictionnaire de listes, dictionnaire de dictionnaires
3) Options : profondeur d'aplatissement, listes gardées / comptées / dépliées
4) Encodages (utf-8, utf-8-sig, cp1252), null, types mélangés
5) Erreurs claires (ligne / colonne, vide, aucun enregistrement, trop gros, trop imbriqué) ; ni eval ni exec
6) Page Données : aperçu de la structure, choix du chemin, chargement
7) Toute l'application sur un JSON : chaque page, le guide sans IA, l'autopilote geste par geste
"""

import ast
import json
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules import json_import  # noqa: E402
from modules.chargement import ErreurChargement, charger_fichier  # noqa: E402

DATA = RACINE / "data"
JSONS = ["clients.json", "capteurs.jsonl", "produits.json"]


# ---------------------------------------------------------------------------
# Calcul indépendant
# ---------------------------------------------------------------------------

def aplatir(objet: dict, prefixe: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1} : récursif, écrit sans pandas."""
    resultat = {}
    for cle, valeur in objet.items():
        nom = f"{prefixe}{cle}"
        if isinstance(valeur, dict) and valeur:
            resultat.update(aplatir(valeur, nom + "."))
        else:
            resultat[nom] = valeur
    return resultat


def lignes_brutes(fichier: str) -> list[dict]:
    """Les enregistrements du fichier, lus à la main (sans le module testé)."""
    contenu = (DATA / fichier).read_bytes()
    if fichier == "clients.json":
        return json.loads(contenu.decode("utf-8"))["data"]["clients"]
    if fichier == "capteurs.jsonl":
        return [json.loads(ligne) for ligne in contenu.decode("utf-8").splitlines() if ligne.strip()]
    colonnes = json.loads(contenu.decode("cp1252"))
    n = len(next(iter(colonnes.values())))
    return [{cle: colonnes[cle][i] for cle in colonnes} for i in range(n)]


def attendu_cellule(valeur):
    """Ce qu'une cellule doit contenir après import (listes écrites « a, b »)."""
    if isinstance(valeur, list):
        return ", ".join(str(v) for v in valeur)
    return valeur


def verifier_exemples():
    print("1) Les 3 exemples JSON, comparés à un calcul indépendant")
    for fichier in JSONS:
        df, infos = charger_fichier(fichier, (DATA / fichier).read_bytes())
        lignes = [aplatir(l) for l in lignes_brutes(fichier)]
        colonnes = list(dict.fromkeys(c for l in lignes for c in l))
        assert df.shape == (len(lignes), len(colonnes)), (fichier, df.shape, len(lignes), len(colonnes))
        assert set(df.columns) == set(colonnes), set(df.columns) ^ set(colonnes)
        for colonne in colonnes:
            brutes = [l.get(colonne) for l in lignes]
            assert int(df[colonne].isna().sum()) == sum(v is None for v in brutes), (fichier, colonne)
            melange = {type(v) for v in brutes if v is not None}
            for i, valeur in enumerate(brutes):
                if valeur is None:
                    continue
                obtenu, voulu = df[colonne].iloc[i], attendu_cellule(valeur)
                if str in melange and len(melange) > 1:
                    voulu = str(voulu)                       # types mélangés : tout en texte
                assert obtenu == voulu or (isinstance(voulu, float) and abs(obtenu - voulu) < 1e-9), \
                    (fichier, colonne, i, obtenu, voulu)
        doublons = len(lignes) - len({json.dumps(l, sort_keys=True) for l in lignes})
        assert int(df.duplicated().sum()) == doublons > 0
        assert int(df.isna().sum().sum()) > 0
        print(f"   ✔ {fichier} ({infos['format']}, {infos['encodage']}, chemin {infos['chemin']}, {infos['forme']}) : "
              f"{df.shape[0]} lignes × {df.shape[1]} colonnes = calcul indépendant ; valeurs et vides identiques "
              f"cellule par cellule ; {doublons} doublons ; aplaties : {', '.join(infos['colonnes_aplaties']) or 'aucune'}")


# ---------------------------------------------------------------------------
# 2) Formes
# ---------------------------------------------------------------------------

def lire(objet, nom="test.json", **options):
    contenu = objet if isinstance(objet, bytes) else json.dumps(objet, ensure_ascii=False).encode("utf-8")
    return charger_fichier(nom, contenu, options_json=options or None)


def verifier_formes():
    print("2) Toutes les formes de JSON")
    personnes = [{"nom": "Ali", "age": 30, "adresse": {"ville": "Oran", "geo": {"lat": 35.7}}},
                 {"nom": "Lina", "age": None, "adresse": {"ville": "Alger"}}]
    df, infos = lire(personnes)
    assert list(df.columns) == ["nom", "age", "adresse.ville", "adresse.geo.lat"] and len(df) == 2
    assert infos["chemin"] == "(racine)" and infos["forme"] == "liste d'objets"
    print(f"   ✔ liste d'objets : {list(df.columns)}")

    jsonl = b'{"a": 1, "b": "x"}\n\n{"a": 2}\n{"a": 3, "c": true}\n'
    for nom in ["f.jsonl", "f.json"]:   # un .json qui contient en fait du JSON Lines est reconnu
        df, infos = charger_fichier(nom, jsonl)
        assert df.shape == (3, 3) and infos["format"] == "JSON Lines" and df["b"].isna().sum() == 2
    print("   ✔ JSON Lines (ligne vide ignorée), aussi reconnu dans un .json")

    df, infos = lire({"total": 2, "data": personnes})
    assert infos["chemin"] == "data" and len(df) == 2
    df, infos = lire({"reponse": {"statut": "ok", "resultat": {"clients": personnes * 3}}})
    assert infos["chemin"] == "reponse.resultat.clients" and len(df) == 6
    print("   ✔ enveloppe {\"data\": [...]} et chemin imbriqué reponse.resultat.clients détectés")

    deux = {"commandes": [{"id": i} for i in range(5)], "vendeurs": [{"nom": n} for n in "ABC"]}
    df, infos = lire(deux)
    assert infos["chemin"] == "commandes" and infos["autres_chemins"] == ["vendeurs"] and len(df) == 5
    df, infos = lire(deux, chemin="vendeurs")
    assert list(df["nom"]) == ["A", "B", "C"]
    structure = json_import.analyser(json.dumps(deux).encode(), "x.json")
    assert [c["chemin"] for c in structure["candidats"]] == ["commandes", "vendeurs"]
    print("   ✔ plusieurs chemins : le plus plausible (5 enregistrements) d'abord, l'autre au choix")

    df, infos = lire({"ville": ["Oran", "Alger", None], "habitants": [1.5, 3.9, 0.8]})
    assert df.shape == (3, 2) and infos["forme"] == "dictionnaire de listes de même longueur"
    assert df["ville"].isna().sum() == 1
    try:
        lire({"a": [1, 2], "b": [1]})
        raise AssertionError("listes de longueurs différentes acceptées")
    except ErreurChargement:
        pass
    print("   ✔ dictionnaire de listes de même longueur (longueurs différentes : refusé clairement)")

    df, infos = lire({"P1": {"nom": "Robot", "prix": 20}, "P2": {"nom": "Puzzle", "prix": None}})
    assert list(df.columns) == ["cle", "nom", "prix"] and list(df["cle"]) == ["P1", "P2"]
    assert infos["forme"] == "dictionnaire de dictionnaires"
    print("   ✔ dictionnaire de dictionnaires : la clé devient la colonne « cle »")


# ---------------------------------------------------------------------------
# 3) Options
# ---------------------------------------------------------------------------

def verifier_options():
    print("3) Profondeur d'aplatissement et listes")
    lignes = [{"id": 1, "a": {"b": {"c": 5}}, "tags": ["x", "y", "z"]},
              {"id": 2, "a": {"b": {"c": 7}}, "tags": []},
              {"id": 3, "a": {"b": {"c": 9}}, "tags": ["w"]}]
    objet = json.loads(json.dumps(lignes))
    assert json_import.niveaux_objets(objet, "") == 2
    for profondeur, colonne in [(0, "a"), (1, "a.b"), (2, "a.b.c")]:
        df, _ = lire(lignes, profondeur=profondeur)
        assert colonne in df.columns, (profondeur, list(df.columns))
        if profondeur < 2:   # objet resté entier : écrit en JSON lisible
            assert json.loads(df[colonne].iloc[0]) == (lignes[0]["a"] if profondeur == 0 else lignes[0]["a"]["b"])
    print("   ✔ profondeur 0 / 1 / 2 : colonnes a, a.b, a.b.c (objets restants écrits en JSON lisible)")

    df, _ = lire(lignes, listes="garder")
    assert list(df["tags"]) == ["x, y, z", "", "w"]
    df, _ = lire(lignes, listes="compter")
    assert list(df["tags (nombre)"]) == [len(l["tags"]) for l in lignes]
    df, infos = lire(lignes, listes="deplier")
    assert len(df) == sum(max(1, len(l["tags"])) for l in lignes) == 5
    assert list(df["id"]) == [1, 1, 1, 2, 3] and df["tags"].isna().sum() == 1 and infos["messages"]
    commandes = [{"client": "A", "achats": [{"produit": "p1", "montant": 3}, {"produit": "p2", "montant": 4}]},
                 {"client": "B", "achats": [{"produit": "p3", "montant": 10}]}]
    df, _ = lire(commandes, listes="deplier")
    assert list(df.columns) == ["client", "achats.produit", "achats.montant"] and df["achats.montant"].sum() == 17
    print("   ✔ listes : gardées « x, y, z », comptées [3, 0, 1], dépliées en 5 lignes "
          "(liste d'objets dépliée puis aplatie : achats.montant, total 17)")


# ---------------------------------------------------------------------------
# 4) Encodages, null, types mélangés
# ---------------------------------------------------------------------------

def verifier_encodages():
    print("4) Encodages, null, types mélangés")
    texte = '[{"ville": "Béjaïa", "note": 12.5}, {"ville": "Sétif", "note": null}]'
    for encodage, contenu in [("utf-8", texte.encode("utf-8")), ("utf-8-sig", texte.encode("utf-8-sig")),
                              ("cp1252", texte.encode("cp1252"))]:
        df, infos = charger_fichier("e.json", contenu)
        assert infos["encodage"] == encodage and list(df["ville"]) == ["Béjaïa", "Sétif"], (encodage, infos)
        assert df["note"].isna().sum() == 1 and df["note"].dtype == float
    print("   ✔ utf-8, utf-8-sig (BOM), cp1252 : accents lus, encodage annoncé juste ; null -> vide")
    df, infos = lire([{"code": 1}, {"code": "B2"}, {"code": 3.5}, {"code": None}, {"ok": True}])
    assert list(df["code"].iloc[:3]) == ["1", "B2", "3.5"] and df["code"].isna().sum() == 2
    assert any("mélange" in m for m in infos["messages"])
    df, _ = lire([{"n": 1}, {"n": 2.5}, {"n": None}])
    assert df["n"].dtype == float
    print("   ✔ types mélangés texte + nombres -> texte (comme un CSV) ; entiers + décimaux -> nombres")


# ---------------------------------------------------------------------------
# 5) Erreurs et sécurité
# ---------------------------------------------------------------------------

def erreur(nom, contenu) -> str:
    try:
        charger_fichier(nom, contenu)
    except ErreurChargement as e:
        return str(e)
    raise AssertionError(f"{nom} aurait dû être refusé")


def verifier_erreurs():
    print("5) Messages d'erreur et sécurité")
    cas = [("vide.json", b"   \n", "vide"),
           ("virgule.json", b'[{"a": 1}\n {"a": 2}]', "ligne 2, colonne 2"),
           ("guillemets.json", b"[{'a': 1}]", "guillemets doubles"),
           ("lignes.jsonl", b'{"a": 1}\n{"a": 2\n', "ligne 2"),
           ("scalaire.json", b"42", "Aucun enregistrement"),
           ("objet.json", b'{"nom": "seul"}', "Aucun enregistrement"),
           ("liste_vide.json", b"[]", "Aucun enregistrement"),
           ("profond.json", b"[" * 40 + b"]" * 40, "trop imbriqué")]
    for nom, contenu, attendu in cas:
        message = erreur(nom, contenu)
        assert attendu in message, (nom, message)
        print(f"   ✔ {nom} : {message}")
    ancien = json_import.MAX_OCTETS
    json_import.MAX_OCTETS = 100
    try:
        message = erreur("gros.json", b"[" + b'{"a": 1},' * 50 + b'{"a": 1}]')
        assert "trop volumineux" in message
        print(f"   ✔ gros.json (limite abaissée pour le test) : {message}")
    finally:
        json_import.MAX_OCTETS = ancien
    # Un JSON n'est jamais exécuté : un texte qui ressemble à du code reste un texte
    df, _ = lire([{"x": "__import__('os').system('echo pirate')"}])
    assert df["x"].iloc[0].startswith("__import__")
    arbre = ast.parse((RACINE / "modules" / "json_import.py").read_text())
    appels = {n.func.id for n in ast.walk(arbre) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not appels & {"eval", "exec", "compile", "__import__"}
    print("   ✔ aucun appel à eval / exec / compile dans modules/json_import.py ; un texte « code » reste du texte")


# ---------------------------------------------------------------------------
# 6) Page Données
# ---------------------------------------------------------------------------

def widget(liste, libelle):
    return next(w for w in liste if w.label == libelle)


def verifier_page_donnees():
    print("6) Page Données : aperçu de la structure avant chargement")
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    choix = widget(app.selectbox, "Dataset d'exemple")
    assert choix.value.name == "etudiants.csv"   # l'exemple par défaut n'a pas changé
    choix.select(next(o for o in choix.options if o.endswith("clients.json"))).run()
    assert not app.exception and "donnees" not in app.session_state   # rien n'est chargé avant le clic
    chemin = widget(app.selectbox, "Où sont les enregistrements ?")
    assert chemin.value == "data.clients" and len(chemin.options) == 2
    textes = " ".join(m.value for m in app.metric) + " ".join(c.value for c in app.caption)
    assert "208" in textes and "adresse.ville" in textes and "Algérie" not in textes[:0]
    profondeur = widget(app.slider, "Profondeur d'aplatissement")
    assert profondeur.value == 1 and profondeur.max == 1
    widget(app.button, "Charger cet exemple").click().run()
    df = app.session_state["donnees"]
    assert df.shape == (208, 11) and app.session_state["infos_lecture"]["chemin"] == "data.clients"
    assert any("Format JSON" in c.value for c in app.caption)
    print(f"   ✔ clients.json : chemin data.clients proposé (2 choix), 208 enregistrements, colonnes aplaties "
          f"affichées, rien de chargé avant le clic ; chargé : {df.shape[0]} × {df.shape[1]}")

    # Autres choix : profondeur 0 et listes comptées
    widget(app.slider, "Profondeur d'aplatissement").set_value(0).run()
    widget(app.segmented_control, next(s.label for s in app.segmented_control
                                       if s.label.startswith("Listes dans une cellule"))).set_value("compter").run()
    widget(app.button, "Charger cet exemple").click().run()
    df = app.session_state["donnees"]
    assert "adresse" in df.columns and "achats (nombre)" in df.columns and not app.exception
    widget(app.selectbox, "Où sont les enregistrements ?").set_value("meta.pays").run()
    widget(app.button, "Charger cet exemple").click().run()
    assert app.session_state["donnees"].shape == (2, 2)
    print("   ✔ profondeur 0 (colonne « adresse » entière), listes comptées, autre chemin meta.pays (2 × 2)")


# ---------------------------------------------------------------------------
# 7) Toute l'application
# ---------------------------------------------------------------------------

PAGES = ["vues/donnees.py", "vues/qualite.py", "vues/preparation.py", "vues/visualisation.py", "vues/dashboard.py",
         "vues/data_story.py", "vues/comparateur.py", "vues/machine_learning.py"]


def verifier_application():
    print("7) Toute l'application sur les JSON")
    import verifier_autopilote as VA
    import verifier_guide as VG
    for fichier in JSONS:
        df = VG.brut(fichier)
        app = VG.lancer(df, fichier)
        for page in PAGES:
            app.switch_page(page).run()
            assert not app.exception, (fichier, page, app.exception)
        app.switch_page("vues/donnees.py").run()
        VG.cliquer(app, "Démarrer une analyse")
        VG.cliquer(app, "Non, aide-moi")
        objectif = VG.guide(app)["propositions"][0]
        VG.cliquer(app, "Objectif 1")
        tours = VG.derouler(app)
        pd.testing.assert_frame_equal(app.session_state["donnees_originales"], df)
        print(f"   ✔ {fichier} : les {len(PAGES)} pages s'affichent ; guide sans IA « {objectif['texte']} » terminé "
              f"en {tours} clics ({len(app.session_state['historique'])} correction(s), "
              f"{len(app.session_state['dashboard']['elements'])} élément(s) au dashboard) ; originales intactes")

    buts = {"clients.json": "prédire la satisfaction des clients", "capteurs.jsonl": "suivre la température"}
    for fichier, but in buts.items():
        app, df = VA.lancer(fichier)
        VA.demarrer(app, but)
        if "autopilote" not in app.session_state:
            # But jugé vague : l'autopilote propose des buts adaptés au fichier ; on prend celui sur la relation
            propose = next(b.label for b in app.button if b.label.startswith("Y a-t-il un lien"))
            VA.cliquer(app, propose)
            but = f"{but} → proposé : {propose}"
        VA.questions(app, False)
        nb = 0
        for etape in VA.auto(app)["etapes"]:
            for _ in etape["micro"]:
                VA.geste_suivant(app)
                nb += 1
                VA.verifier_etat(app, df)
            VA.geste_suivant(app)
        a = VA.auto(app)
        assert not a["lecture"] and not app.exception
        ml = app.session_state.get("ml_resultats")
        print(f"   ✔ autopilote sur {fichier} (« {but} ») : {len(a['etapes'])} étapes, {nb} gestes"
              f"{', modèle entraîné sur « ' + ml['cible'] + ' »' if ml else ''} ; originales intactes après chaque geste")


if __name__ == "__main__":
    verifier_exemples()
    verifier_formes()
    verifier_options()
    verifier_encodages()
    verifier_erreurs()
    verifier_page_donnees()
    verifier_application()
    print("\nToutes les vérifications sont passées ✅")
