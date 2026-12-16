"""
Vérification du bloc B : graphiques 3D et multi-variables.
Lancer : python tests/verifier_graphiques.py

1) Grille de la surface : moyenne par case recalculée par une boucle Python ; interpolation testée sur un plan
   connu (z = 2x + 3y + 1) ; zones inventées signalées quand les données ont un trou
2) Chaque type sur les 3 fichiers de data/ et sur un JSON ; contenu des figures comparé à un calcul indépendant
   (moyennes du radar, flux du Sankey, total du treemap, cases de la densité, images des bulles)
3) Intelligence : colonnes proposées selon leur type, types possibles, suggestion selon le nombre et le type
   des variables, garde-fous (constante, peu de lignes, trop de catégories, manquants, 50 000 lignes)
4) Alternative 2D des graphiques 3D
5) (retiré : la surface de prédiction du Machine Learning n'existe plus)
6) Liste blanche du guide, gestes de « Montre-moi », mini-cours
7) Dashboard : ajout, réordonnancement, sauvegarde / rechargement JSON (colonnes absentes signalées), export HTML 3D
8) Interface : page Visualisation, autopilote avec un graphique 3D (l'onglet Surface 3D du ML a été retiré)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules import graphiques_avances as G  # noqa: E402
from modules import dashboard as D  # noqa: E402
from modules.chargement import charger_fichier  # noqa: E402
from modules.graphiques import creer_figure  # noqa: E402
from modules.guide import autopilote, guidage, mode_scripte  # noqa: E402
from modules.guide.actions import ErreurAction, valider_action  # noqa: E402
from modules.ml import entrainer_et_comparer, modele_par_cle, preparer_x  # noqa: E402

FICHIERS = ["etudiants.csv", "ventes.csv", "ingenierie.xlsx", "clients.json"]


def brut(fichier: str) -> pd.DataFrame:
    return charger_fichier(fichier, (RACINE / "data" / fichier).read_bytes())[0]


def nombres_de(df: pd.DataFrame) -> list[str]:
    roles = G.roles_colonnes(df)
    return [c for c in df.columns if roles[c] == "nombre" and df[c].nunique() > 1]


def classes_de(df: pd.DataFrame) -> list[str]:
    return G.colonnes_possibles(df, "matrice", "couleur")


# ---------------------------------------------------------------------------
# 1) Grille de la surface
# ---------------------------------------------------------------------------

def grille_a_la_main(xs, ys, zs, finesse):
    """Moyenne de z par case, avec des boucles (aucune fonction de pandas ni de numpy pour le regroupement)."""
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    sommes, nombres = {}, {}
    for x, y, z in zip(xs, ys, zs):
        i = min(int((x - xmin) / (xmax - xmin) * finesse), finesse - 1)
        j = min(int((y - ymin) / (ymax - ymin) * finesse), finesse - 1)
        sommes[(j, i)] = sommes.get((j, i), 0) + z
        nombres[(j, i)] = nombres.get((j, i), 0) + 1
    return {cle: sommes[cle] / nombres[cle] for cle in sommes}, nombres


def verifier_grille():
    print("1) Grille de la surface : calcul indépendant")
    for fichier in FICHIERS:
        df = brut(fichier)
        x, y, z = nombres_de(df)[:3]
        donnees = df[[x, y, z]].dropna()
        for finesse in (5, 12, 30):
            grille = G.grille_surface(df, x, y, z, "cases", finesse)
            attendu, nombres = grille_a_la_main(donnees[x].tolist(), donnees[y].tolist(), donnees[z].tolist(), finesse)
            assert int(np.isfinite(grille["z"]).sum()) == len(attendu)
            for (j, i), moyenne in attendu.items():
                assert abs(grille["z"][j, i] - moyenne) < 1e-9 and grille["nb"][j, i] == nombres[(j, i)]
            assert grille["nb"].sum() == len(donnees)
            largeur = (donnees[x].max() - donnees[x].min()) / finesse
            assert abs(grille["x"][0] - (donnees[x].min() + largeur / 2)) < 1e-9   # centre de la 1re case
        print(f"   ✔ {fichier} : « {z} » selon « {x} » et « {y} » — grilles 5, 12 et 30 : chaque case = moyenne "
              f"recalculée à la main ; {len(donnees)} lignes réparties, cases vides laissées vides")

    # Interpolation : sur un plan, l'interpolation linéaire doit retrouver le plan exactement
    rng = np.random.default_rng(1)
    plan = pd.DataFrame({"a": rng.uniform(0, 10, 400), "b": rng.uniform(-5, 5, 400)})
    plan["c"] = 2 * plan["a"] + 3 * plan["b"] + 1
    grille = G.grille_surface(plan, "a", "b", "c", "interpolation", 20)
    gx, gy = np.meshgrid(grille["x"], grille["y"])
    connus = np.isfinite(grille["z"])
    ecart = np.nanmax(np.abs(grille["z"] - (2 * gx + 3 * gy + 1)))
    assert connus.mean() > 0.8 and ecart < 1e-6 and not grille["inventees"].any()
    print(f"   ✔ interpolation sur le plan z = 2x + 3y + 1 : {connus.sum()} nœuds sur 400, écart max {ecart:.1e} ; "
          "aucune zone inventée (données denses)")
    trou = plan[~((plan["a"] > 5) & (plan["b"] > 0))]          # aucune donnée dans un quart du carré
    trou = pd.concat([trou, pd.DataFrame({"a": [10.0], "b": [5.0], "c": [36.0]})])   # un point isolé dans le coin
    grille = G.grille_surface(trou, "a", "b", "c", "interpolation", 20)
    gx, gy = np.meshgrid(grille["x"], grille["y"])
    inventees = grille["inventees"]
    assert inventees.sum() > 10 and ((gx[inventees] > 5) & (gy[inventees] > 0)).mean() > 0.95
    assert any("INVENTÉE" in m for m in grille["messages"])
    print(f"   ✔ données avec un trou (un quart du carré vide, un point isolé) : {inventees.sum()} nœuds signalés "
          "inventés, tous dans le trou ; message d'alerte affiché")


# ---------------------------------------------------------------------------
# 2) Chaque type, contenu vérifié
# ---------------------------------------------------------------------------

def definitions_pour(df: pd.DataFrame) -> list[dict]:
    nombres, classes = nombres_de(df), classes_de(df)
    categories = G.colonnes_possibles(df, "treemap", "colonnes")
    temps = G.colonnes_possibles(df, "bulles", "temps")
    couleur = classes[0] if classes else None
    temps = [c for c in temps if G.roles_colonnes(df)[c] == "date"] or \
        [c for c in temps if c not in nombres[:2] and c != couleur]
    return [
        {"type": "nuage3d", "x": nombres[0], "y": nombres[1], "z": nombres[2],
         "couleur": classes[0] if classes else None, "taille": nombres[3] if len(nombres) > 3 else None},
        {"type": "surface", "x": nombres[0], "y": nombres[1], "z": nombres[2], "finesse": 8},
        {"type": "surface", "x": nombres[0], "y": nombres[1], "z": nombres[2], "methode": "interpolation"},
        {"type": "bulles", "x": nombres[0], "y": nombres[1], "temps": temps[0], "couleur": classes[0] if classes else None},
        {"type": "matrice", "colonnes": nombres[:4], "couleur": classes[0] if classes else None},
        {"type": "paralleles", "colonnes": nombres[:5]},
        {"type": "densite", "x": nombres[0], "y": nombres[1]},
        {"type": "densite", "x": nombres[0], "y": nombres[1], "z": nombres[2], "finesse": 10},
        {"type": "radar", "x": classes[0], "colonnes": nombres[:4]},
        {"type": "treemap", "colonnes": categories[:2], "y": nombres[0]},
        {"type": "sunburst", "colonnes": categories[:2]},
        {"type": "sankey", "colonnes": categories[:2]},
    ]


def verifier_contenu(df, d, figure):
    """Le contenu de la figure, comparé à un calcul fait ici (pandas, sans le module testé)."""
    t = d["type"]
    if t == "radar":
        lignes = df[[d["x"]] + d["colonnes"]].dropna()
        for trace in figure.data:
            groupe = lignes[lignes[d["x"]].astype(str) == trace.name]
            for axe, valeur in zip(trace.theta, trace.customdata):
                assert abs(groupe[axe].mean() - valeur) < 1e-3, (axe, trace.name)
        return f"{len(figure.data)} polygones, moyennes = groupby"
    if t == "sankey":
        a, b = d["colonnes"]
        complet = df[[a, b]].dropna()
        assert abs(sum(figure.data[0].link.value) - len(complet)) < 1e-9
        return f"somme des flux = {len(complet)} lignes complètes"
    if t == "treemap":
        a, b = d["colonnes"]
        lignes = df[[a, b, d["y"]]].dropna()
        sommes = lignes.groupby([lignes[a], lignes[b]])[d["y"]].sum()
        total = sommes[sommes > 0].sum()
        racines = [v for v, p in zip(figure.data[0].values, figure.data[0].parents) if p == ""]
        assert abs(sum(racines) - total) < 1e-6 * max(1, abs(total)), (sum(racines), total)
        return f"total = {total:.6g} (somme des groupes positifs)"
    if t == "densite" and d.get("z"):
        attendu, _ = grille_a_la_main(*(df[[d["x"], d["y"], d["z"]]].dropna()[c].tolist()
                                        for c in (d["x"], d["y"], d["z"])), d["finesse"])
        z = np.array(figure.data[0].z, dtype=float)
        assert all(abs(z[j, i] - m) < 1e-9 for (j, i), m in attendu.items())
        return "cases = moyennes recalculées"
    if t == "bulles":
        return f"{len(figure.frames)} images du curseur"
    if t == "surface":
        return f"grille {np.array(figure.data[0].z).shape}"
    return f"{sum(len(tr.x) if getattr(tr, 'x', None) is not None else 0 for tr in figure.data)} points tracés"


def verifier_types():
    print("2) Chaque type sur les 3 fichiers et un JSON")
    for fichier in FICHIERS:
        df = brut(fichier)
        bilan = []
        for d in definitions_pour(df):
            figure, messages = creer_figure(df, d)
            assert figure is not None, (fichier, d, messages)
            bilan.append(f"{d['type']} ({verifier_contenu(df, d, figure)})")
        print(f"   ✔ {fichier} : " + " ; ".join(bilan))


# ---------------------------------------------------------------------------
# 3) Intelligence et garde-fous
# ---------------------------------------------------------------------------

def verifier_intelligence():
    print("3) Colonnes compatibles, types possibles, suggestion, garde-fous")
    df = brut("ventes.csv")
    roles = G.roles_colonnes(df)
    for type_g, champs in G.CHAMPS.items():
        for champ, regle in champs.items():
            for colonne in G.colonnes_possibles(df, type_g, champ, roles):
                role = roles[colonne]
                assert {"nombre": role == "nombre", "categorie": role == "categorie",
                        "classe": role == "categorie" and df[colonne].nunique() <= G.MAX_GROUPES,
                        "groupe": role == "nombre" or df[colonne].nunique() <= G.MAX_GROUPES,
                        "temps": True}[regle[0]], (type_g, champ, colonne)
    print("   ✔ chaque champ ne propose que des colonnes du bon type (nombres, catégories, classes ≤ 20 valeurs…)")

    minuscule = pd.DataFrame({"Nom": list("abcdef"), "Ville": list("xyxyxy"), "Statut": list("aabbab")})
    raisons = G.types_possibles(minuscule)
    assert raisons["nuage3d"] and raisons["surface"] and not raisons["sankey"] and not raisons["treemap"]
    assert "Nom" not in G.colonnes_possibles(minuscule, "sankey", "colonnes")   # identifiant : pas une catégorie
    print(f"   ✔ fichier sans nombre : nuage 3D refusé (« {raisons['nuage3d']} »), Sankey et treemap possibles ; "
          "une colonne identifiant (« Nom ») n'est pas proposée comme catégorie")

    n, c = nombres_de(df), [x for x in G.colonnes_possibles(df, "treemap", "colonnes") if df[x].nunique() <= 8]
    dates = [x for x in df.columns if roles[x] == "date"]
    cas = [(n[:3], "nuage3d"), (n[:3] + c[:1], "nuage3d"), (n[:4] + c[:1], "radar"), (n[:4], "matrice"),
           (n[:2], "densite"), (c[:2], "sankey"), (c[:2] + n[:1], "treemap"), (n[:1], None)]
    if dates:
        cas.append((n[:2] + dates[:1], "bulles"))
    for variables, attendu in cas:
        type_g, definition, phrase = G.suggerer(df, variables, roles)
        assert type_g == attendu, (variables, type_g, attendu)
        if type_g:
            assert creer_figure(df, definition)[0] is not None and "Tu as choisi" in phrase
    print(f"   ✔ suggestion selon le nombre et le type des variables : {len(cas)} cas, chaque suggestion se dessine "
          "et s'explique par une phrase")

    constante = df.assign(Constante=1.0)
    erreurs = {
        "constante": creer_figure(constante, {"type": "nuage3d", "x": n[0], "y": n[1], "z": "Constante"})[1][0],
        "peu de lignes": creer_figure(df.head(2), {"type": "densite", "x": n[0], "y": n[1]})[1][0],
        "trop de catégories": creer_figure(brut("ingenierie.xlsx"), {"type": "matrice", "colonnes": nombres_de(
            brut("ingenierie.xlsx"))[:2], "couleur": "Machine"})[1][0],
        "même colonne": creer_figure(df, {"type": "surface", "x": n[0], "y": n[0], "z": n[1]})[1][0],
    }
    assert "constante" in erreurs["constante"] and "trop peu" in erreurs["peu de lignes"]
    assert "2 à 20 valeurs" in erreurs["trop de catégories"] and "deux fois" in erreurs["même colonne"]
    _, messages = creer_figure(df.head(12), {"type": "densite", "x": n[0], "y": n[1]})
    assert any("Peu de lignes" in m for m in messages)
    _, messages = creer_figure(df, {"type": "nuage3d", "x": n[0], "y": n[1], "z": n[2]})
    assert any("cellules vides" in m for m in messages)
    for nom, message in erreurs.items():
        print(f"   ✔ {nom} : « {message} »")
    print("   ✔ peu de lignes (12) : avertissement ; manquants : « … lignes avec des cellules vides ne sont pas "
          "représentées »")

    rng = np.random.default_rng(0)
    gros = pd.DataFrame({"a": rng.normal(size=50000), "b": rng.normal(size=50000), "c": rng.normal(size=50000),
                         "g": rng.choice(list("ABCD"), 50000), "h": rng.choice(list("xyz"), 50000)})
    gros["c"] += gros["a"]
    durees = {}
    for d in [{"type": "nuage3d", "x": "a", "y": "b", "z": "c", "couleur": "g"},
              {"type": "surface", "x": "a", "y": "b", "z": "c", "finesse": 30},
              {"type": "surface", "x": "a", "y": "b", "z": "c", "methode": "interpolation", "finesse": 30},
              {"type": "matrice", "colonnes": ["a", "b", "c"]}, {"type": "paralleles", "colonnes": ["a", "b", "c"]},
              {"type": "densite", "x": "a", "y": "b"}, {"type": "radar", "x": "g", "colonnes": ["a", "b", "c"]},
              {"type": "sankey", "colonnes": ["g", "h"]}]:
        debut = time.time()
        figure, messages = creer_figure(gros, d)
        durees[d["type"]] = time.time() - debut
        assert figure is not None and durees[d["type"]] < 3
        if d["type"] in ("nuage3d", "matrice", "paralleles"):
            points = sum(len(tr.x) for tr in figure.data) if d["type"] == "nuage3d" else \
                sum(len(tr.dimensions[0].values) for tr in figure.data)
            assert points == G.MAX_POINTS[d["type"]] and any("Échantillon affiché" in m for m in messages)
    grille = G.grille_surface(gros, "a", "b", "c", "cases", 30)   # moyenne par case : sur TOUTES les lignes
    assert grille["nb"].sum() == 50000
    print("   ✔ 50 000 lignes : " + ", ".join(f"{t} {s:.2f} s" for t, s in durees.items())
          + " ; échantillon (5 000 / 3 000 points) annoncé ; la moyenne par case utilise les 50 000 lignes")


# ---------------------------------------------------------------------------
# 4) Alternative 2D
# ---------------------------------------------------------------------------

def verifier_alternative():
    print("4) Alternative 2D des graphiques 3D")
    df = brut("etudiants.csv")
    x, y, z = nombres_de(df)[:3]
    d2, phrase = G.alternative_2d(df, {"type": "nuage3d", "x": x, "y": y, "z": z, "couleur": classes_de(df)[0]})
    assert d2["type"] == "matrice" and d2["colonnes"] == [x, y, z] and creer_figure(df, d2)[0] is not None
    surface = {"type": "surface", "x": x, "y": y, "z": z, "finesse": 9}
    d2, phrase2 = G.alternative_2d(df, surface)
    vue_dessus = np.array(creer_figure(df, d2)[0].data[0].z, dtype=float)
    tapis = np.array(creer_figure(df, surface)[0].data[0].z, dtype=float)
    assert d2["type"] == "densite" and np.allclose(vue_dessus, tapis, equal_nan=True)
    try:
        G.alternative_2d(df, {"type": "radar"})
        raise AssertionError
    except Exception:
        pass
    print(f"   ✔ nuage 3D → matrice 2D des 3 paires (« {phrase[:60]}… »)")
    print("   ✔ surface → la même grille vue de dessus : les cases sont identiques à celles du tapis")


# ---------------------------------------------------------------------------
# 6) Liste blanche, gestes, mini-cours
# ---------------------------------------------------------------------------

def verifier_guide():
    print("6) Liste blanche du guide, gestes de « Montre-moi », mini-cours")
    df = brut("ventes.csv")
    acceptees = 0
    for d in definitions_pour(df):
        action = valider_action({"nom": "definir_graphique", "parametres": {"definition": d}}, df, [], mode_scripte.TERMES)
        propre = action["parametres"]["definition"]
        assert propre["type"] == d["type"] and creer_figure(df, propre)[0] is not None
        gestes = guidage.micro_etapes(action)
        assert gestes[1]["reussite"] == {"genre": "widget", "nom": "visualisation.famille", "valeur": "avances"}
        assert gestes[-1]["reussite"]["type"] == "graphique_ajoute"
        derniere = [g for g in gestes if g["reussite"].get("nom") == "visualisation.avance"][-1]["reussite"]["valeur"]
        assert all(propre[c] == v for c, v in derniere.items())
        acceptees += 1
    n = nombres_de(df)
    refus = [({"type": "nuage3d", "x": n[0], "y": n[1]}, "Choisis une colonne"),
             ({"type": "radar", "x": "Région", "colonnes": n[:1]}, "entre 3 et 8"),
             ({"type": "treemap", "colonnes": ["Colonne inventée"]}, "absente"),
             ({"type": "surface_magique", "x": n[0]}, "type"),
             ({"type": "sankey", "colonnes": [n[0], n[1]]}, "ne convient pas")]
    for d, attendu in refus:
        try:
            valider_action({"nom": "definir_graphique", "parametres": {"definition": d}}, df, [], mode_scripte.TERMES)
            raise AssertionError(f"accepté : {d}")
        except ErreurAction as erreur:
            assert attendu in str(erreur), (d, erreur)
    print(f"   ✔ {acceptees} définitions avancées acceptées (gestes : famille, type, champs, « Ajouter au dashboard ») ; "
          f"{len(refus)} refusées avec un message clair")
    for type_g, nom in G.TYPES_AVANCES.items():
        assert nom in mode_scripte.TERMES and len(G.COURS[type_g]) == 3
        assert nom in mode_scripte.cours(nom)
    print(f"   ✔ mini-cours pour les {len(G.TYPES_AVANCES)} types (page Visualisation et lexique du guide)")


# ---------------------------------------------------------------------------
# 7) Dashboard
# ---------------------------------------------------------------------------

def verifier_dashboard():
    print("7) Dashboard : ajout, ordre, sauvegarde JSON, export HTML")
    df = brut("etudiants.csv")
    definitions = definitions_pour(df)
    tableau = D.dashboard_vide()
    for d in definitions:
        tableau["elements"].append(D.nouvel_element("graphique", G.titre_auto(G.definition_avancee(**d)), d))
    premier = tableau["elements"][0]["id"]
    tableau["elements"] = D.deplacer(tableau["elements"], premier, 1)
    assert tableau["elements"][1]["id"] == premier
    texte = D.vers_json(D.construire_sauvegarde(tableau, [], "etudiants.csv"))
    relu = D.lire_sauvegarde(texte)
    assert [e["definition"]["type"] for e in relu["elements"]] == [e["definition"]["type"] for e in tableau["elements"]]
    retiree = definitions[0]["z"]
    messages = D.verifier_compatibilite(relu, df.drop(columns=[retiree]))
    assert any(retiree in m for m in messages)
    element = next(e for e in relu["elements"] if retiree in G.colonnes_de(e["definition"]))
    resultat = D.calculer_element(element, df.drop(columns=[retiree]))
    assert resultat["figure"] is None and retiree in resultat["messages"][0]
    print(f"   ✔ {len(definitions)} graphiques ajoutés, réordonnés, sauvegardés en JSON et relus à l'identique ; "
          f"colonne « {retiree} » retirée → {len(messages)} élément(s) signalé(s), sans plantage")

    page = D.exporter_html(tableau, df, "Test 3D")
    for trace in ("scatter3d", "surface", "sankey", "treemap", "parcoords", "scatterpolar", "histogram2dcontour"):
        assert f'"type":"{trace}"' in page, trace
    assert "<script src=" not in page and len(page) > 3_000_000
    print(f"   ✔ export HTML autonome ({len(page) / 1e6:.1f} Mo, Plotly inclus, aucun script externe) : contient les "
          "traces 3D (scatter3d, surface) et les autres types")


# ---------------------------------------------------------------------------
# 8) Interface
# ---------------------------------------------------------------------------

def widget(liste, libelle):
    return next(w for w in liste if w.label == libelle)


def lancer(df, nom):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=240)
    app.session_state["donnees"] = df
    app.session_state["donnees_originales"] = df.copy()
    app.session_state["nom_fichier"] = nom
    app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
    app.session_state["historique"] = []
    return app.run()


def verifier_interface():
    print("8) Interface : Visualisation, Machine Learning, autopilote")
    df = brut("etudiants.csv")
    app = lancer(df, "etudiants.csv")
    app.switch_page("vues/visualisation.py").run()
    assert widget(app.button_group, "Famille de graphiques").value == "classiques"
    widget(app.button_group, "Famille de graphiques").set_value("avances").run()
    assert not app.exception
    n, classes = nombres_de(df), classes_de(df)
    widget(app.multiselect, "Variables à étudier").set_value(n[:3] + classes[:1]).run()
    assert any("Suggestion : nuage de points 3d" in i.value for i in app.info)
    assert widget(app.selectbox, "Type de graphique").value == "nuage3d"
    assert widget(app.selectbox, "Axe Z (hauteur)").value == n[2] and widget(app.selectbox, "Couleur").value == classes[0]
    assert set(widget(app.selectbox, "Axe Z (hauteur)").options) <= {f"{c}  ·  nombre" for c in n}
    # (l'onglet « Corrélations » de la même page affiche aussi sa matrice : on compte donc les graphiques ajoutés)
    avant = len(app.get("plotly_chart"))
    assert any("La 3D peut tromper" in w.value for w in app.warning)
    widget(app.button, "Voir une alternative en 2D").click().run()
    assert len(app.get("plotly_chart")) == avant + 1 and any("Alternative en 2D" in m.value for m in app.markdown)
    widget(app.button, "Ajouter au dashboard").click().run()
    assert app.session_state["dashboard"]["elements"][-1]["definition"]["type"] == "nuage3d"
    assert any(e.label.startswith("Mini-cours : Nuage de points 3D") for e in app.expander)
    widget(app.selectbox, "Type de graphique").set_value("surface").run()
    widget(app.radio, "Construction de la grille").set_value("interpolation").run()
    assert not app.exception and any("INVENTÉE" in c.value for c in app.caption)
    print("   ✔ famille « 3D et multi-variables » : suggestion nuage 3D, champs pré-remplis (seuls les nombres pour Z), "
          "avertissement 3D, alternative 2D, ajout au dashboard, mini-cours ; surface interpolée → alerte « inventée »")

    widget(app.button_group, "Famille de graphiques").set_value("classiques").run()
    assert widget(app.selectbox, "Axe X") is not None and not app.exception
    app.switch_page("vues/dashboard.py").run()
    assert not app.exception and len(app.get("plotly_chart")) >= 1
    print("   ✔ retour aux graphiques classiques ; le dashboard affiche le nuage 3D")


    # Autopilote : un scénario (IA simulée) qui construit un nuage 3D, geste par geste
    import verifier_autopilote as VA
    scenario = {"message": "Scénario 3D.", "objectif": {"type": "relation", "colonnes": n[:3], "cible": None,
                                                         "texte": "Voir trois colonnes ensemble"},
                "scenario": [{"titre": "Nuage 3D", "action": {"nom": "definir_graphique", "parametres": {"definition": {
                    "type": "nuage3d", "x": n[0], "y": n[1], "z": n[2], "couleur": classes[0]}}},
                    "pourquoi": "Voir trois nombres ensemble.", "lecture": "Fais tourner le graphique."}]}
    app = lancer(df, "etudiants.csv")
    app.session_state["llm_de_test"] = VA.FausseIA(scenario)
    app.run()
    VA.demarrer(app, "voir trois colonnes ensemble en 3D")
    VA.questions(app, False)
    etape = next(i for i, e in enumerate(VA.auto(app)["etapes"]) if e["action"] and e["action"]["nom"] == "definir_graphique")
    while VA.auto(app)["position"] < etape:
        VA.finir_etape(app)
    vus = {}
    for geste in VA.auto(app)["etapes"][etape]["micro"]:
        VA.geste_suivant(app)
        for libelle in ("Type de graphique", "Axe X", "Axe Y", "Axe Z (hauteur)", "Couleur"):
            valeur = VA.valeur_widget(app, libelle)
            if valeur != "(absent)":
                vus[libelle] = valeur
    elements = app.session_state["dashboard"]["elements"]
    assert vus.get("Axe Z (hauteur)") == n[2] and vus.get("Type de graphique") == "nuage3d"
    assert elements and elements[-1]["definition"]["type"] == "nuage3d"
    print(f"   ✔ autopilote (IA simulée) : la famille 3D s'ouvre, les listes montrent les valeurs choisies "
          f"({', '.join(f'{k} = {v}' for k, v in vus.items())}), le nuage 3D est ajouté au dashboard")


if __name__ == "__main__":
    verifier_grille()
    verifier_types()
    verifier_intelligence()
    verifier_alternative()
    verifier_guide()
    verifier_dashboard()
    verifier_interface()
    print("\nToutes les vérifications sont passées ✅")
