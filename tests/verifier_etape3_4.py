"""
Vérifications des étapes 3 et 4 : Visualisation et Dashboard.

Lancement (depuis la racine du projet) :  python tests/verifier_etape3_4.py

Les résultats (KPI, valeurs des graphiques, filtres) sont comparés à des
calculs pandas écrits directement ici, sans passer par les fonctions de l'application.
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.chargement import charger_fichier
from modules.dashboard import (
    ErreurDashboard, calculer_element, construire_sauvegarde, dashboard_vide, deplacer, exporter_html,
    lire_sauvegarde, nouvel_element, ranger_en_lignes, supprimer, verifier_compatibilite, vers_json,
)
from modules.filtres import appliquer_filtres, valeurs_possibles
from modules.graphiques import (
    AGREGATIONS, MAX_CATEGORIES, PERIODES, TYPES_GRAPHIQUES, colonnes_groupe, colonnes_par_role, creer_figure,
    definition_par_defaut, suggerer_graphique, types_compatibles,
)
from modules.kpi import calculer_kpi, calculs_possibles
from modules.preparation import appliquer_etape, rejouer_tolerant
from modules.types_colonnes import detecter_type, role_colonne


FICHIERS = sorted(f for f in (RACINE / "data").iterdir() if f.suffix in (".csv", ".xlsx"))
compteur = Counter()


def charger(chemin: Path) -> pd.DataFrame:
    df, _ = charger_fichier(chemin.name, chemin.read_bytes())
    return df


def etapes_conversion(df: pd.DataFrame) -> list[dict]:
    """Étapes qui convertissent les dates et nombres écrits en texte (comme le ferait l'utilisateur)."""
    etapes = []
    for colonne in df.columns:
        if role_colonne(df[colonne]) == "categorie" and detecter_type(df[colonne]) == "Date":
            etapes.append({"action": "changer_type", "colonne": colonne, "nouveau_type": "date"})
        if detecter_type(df[colonne]) == "Nombre (écrit en texte)":
            etapes.append({"action": "changer_type", "colonne": colonne, "nouveau_type": "nombre"})
    return etapes


def preparer(chemin: Path) -> pd.DataFrame:
    df = charger(chemin)
    return rejouer_tolerant(df, etapes_conversion(df))[0]


# ---------------------------------------------------------------------------
# 1) Graphiques
# ---------------------------------------------------------------------------

def valeurs_trace(figure, axe: str) -> np.ndarray:
    """Toutes les valeurs d'un axe, sur toutes les séries du graphique."""
    return np.concatenate([np.asarray(getattr(trace, axe), dtype=float) for trace in figure.data])


def verifier_tous_les_graphiques():
    print("1) Chaque type de graphique, sur chaque fichier (données brutes et préparées)")
    for chemin in FICHIERS:
        for version, df in [("brut", charger(chemin)), ("préparé", preparer(chemin))]:
            types_vus = Counter()
            for x in df.columns:
                for y in [None] + [c for c in colonnes_par_role(df, "nombre") if c != x]:
                    type_suggere, phrase = suggerer_graphique(df, x, y)
                    types = types_compatibles(df, x, y)
                    assert type_suggere in types and phrase, (x, y)
                    for type_g in types:
                        if type_g == "chaleur" and types_vus["chaleur"]:
                            continue  # ne dépend pas de X / Y : une fois suffit
                        figure, messages = creer_figure(df, definition_par_defaut(type=type_g, x=x, y=y))
                        assert figure is not None, (chemin.name, x, y, type_g, messages)
                        types_vus[type_g] += 1
                        compteur["graphiques"] += 1
            assert set(types_vus) == set(TYPES_GRAPHIQUES), f"{chemin.name} : types non testés {set(TYPES_GRAPHIQUES) - set(types_vus)}"
            print(f"   ✔ {chemin.name} ({version}) : {sum(types_vus.values())} graphiques — "
                  + ", ".join(f"{TYPES_GRAPHIQUES[t].lower()} ×{n}" for t, n in sorted(types_vus.items())))


def verifier_options_graphiques():
    print("2) Options (agrégations, couleur, périodes, tri, top N, orientation, étiquettes, palettes)")
    for chemin in FICHIERS:
        df = preparer(chemin)
        categories = [c for c in colonnes_par_role(df, "categorie") if df[c].nunique() <= MAX_CATEGORIES]
        nombres = colonnes_par_role(df, "nombre")
        dates = colonnes_par_role(df, "date")
        x, y = categories[0], nombres[0]

        # Chaque agrégation, comparée à un groupby pandas indépendant
        for agregation, fonction in [("somme", "sum"), ("moyenne", "mean"), ("nombre", "count"),
                                     ("min", "min"), ("max", "max"), ("mediane", "median")]:
            figure, _ = creer_figure(df, definition_par_defaut(type="barres", x=x, y=y, agregation=agregation))
            attendu = df.dropna(subset=[x, y]).groupby(x)[y].agg(fonction).round(2)
            obtenu = dict(zip(figure.data[0].x, figure.data[0].y))
            assert all(np.isclose(obtenu[k], v) for k, v in attendu.items()), (chemin.name, agregation)
            compteur["agrégations vérifiées"] += 1

        # Comptage sans Y = value_counts
        figure, _ = creer_figure(df, definition_par_defaut(type="barres", x=x))
        assert dict(zip(figure.data[0].x, figure.data[0].y)) == df[x].value_counts().to_dict()

        # Tri décroissant + Top 3
        figure, _ = creer_figure(df, definition_par_defaut(type="barres", x=x, y=y, tri="decroissant", top_n=3))
        attendu = df.dropna(subset=[x, y]).groupby(x)[y].sum().round(2).sort_values(ascending=False).head(3)
        assert set(figure.data[0].x) == set(attendu.index)                       # les 3 plus grandes...
        assert list(figure.layout.xaxis.categoryarray) == list(attendu.index)    # ...dans l'ordre décroissant

        # Couleur / groupe : la somme de toutes les séries = le total
        groupe = next(c for c in colonnes_groupe(df) if c not in (x, y))
        figure, _ = creer_figure(df, definition_par_defaut(type="barres", x=x, y=y, couleur=groupe))
        assert np.isclose(valeurs_trace(figure, "y").sum(), df.dropna(subset=[x, y, groupe])[y].sum(), atol=1)
        assert len(figure.data) == df.dropna(subset=[x, y, groupe])[groupe].nunique()

        # Orientation horizontale, étiquettes, palettes, titre
        figure, _ = creer_figure(df, definition_par_defaut(type="barres", x=x, y=y, orientation="horizontale",
                                                          etiquettes=True, palette="Océan", titre="Mon titre"))
        assert figure.data[0].orientation == "h" and figure.data[0].texttemplate
        assert figure.layout.title.text == "Mon titre" and figure.data[0].marker.color == "#00E5FF"
        figure, _ = creer_figure(df, definition_par_defaut(type="boite", x=x, y=y, orientation="horizontale"))
        assert figure.data[0].orientation == "h"

        # Camembert : les parts = value_counts
        figure, _ = creer_figure(df, definition_par_defaut(type="camembert", x=x))
        assert dict(zip(figure.data[0].labels, figure.data[0].values)) == df[x].value_counts().head(10).to_dict()

        # Carte de chaleur = matrice de corrélation pandas
        figure, _ = creer_figure(df, definition_par_defaut(type="chaleur"))
        colonnes = [c for c in nombres if df[c].nunique() > 1]
        assert np.allclose(np.asarray(figure.data[0].z, dtype=float), df[colonnes].corr().round(2).values, equal_nan=True)

        # Dates regroupées par jour / mois / année
        for colonne_date in dates:
            for periode, format_date in [("jour", "%Y-%m-%d"), ("mois", "%Y-%m"), ("annee", "%Y")]:
                figure, _ = creer_figure(df, definition_par_defaut(type="lignes", x=colonne_date, y=y, periode=periode))
                propres = df.dropna(subset=[colonne_date, y])
                attendu = propres.groupby(propres[colonne_date].dt.strftime(format_date))[y].sum().round(2)
                obtenu = pd.Series(figure.data[0].y, index=pd.to_datetime(figure.data[0].x).strftime(format_date))
                assert np.allclose(obtenu.values, attendu.values) and list(obtenu.index) == list(attendu.index)
                assert PERIODES[periode].lower() in figure.layout.title.text
                compteur["périodes vérifiées"] += 1
        print(f"   ✔ {chemin.name} : valeurs des barres, camembert, corrélations et périodes = calcul pandas")


def verifier_messages_graphiques():
    print("3) Messages clairs")
    df = preparer(RACINE / "data" / "etudiants.csv")
    figure, messages = creer_figure(df, definition_par_defaut(type="barres", x="ID étudiant"))
    assert figure is not None and len(figure.data[0].x) == MAX_CATEGORIES and "Trop de catégories" in messages[0]
    print(f"   ✔ trop de catégories : « {messages[0]} »")
    figure, messages = creer_figure(df.iloc[0:0], definition_par_defaut(type="barres", x="Filière"))
    assert figure is None and "Aucune ligne" in messages[0]
    print(f"   ✔ résultat vide : « {messages[0]} »")
    figure, messages = creer_figure(df.drop(columns=["Filière"]), definition_par_defaut(type="barres", x="Filière"))
    assert figure is None and "absente" in messages[0]
    print(f"   ✔ colonne supprimée : « {messages[0]} »")
    figure, messages = creer_figure(df, definition_par_defaut(type="nuage", x="Filière", y="Âge"))
    assert figure is None and "pas adapté" in messages[0]
    print(f"   ✔ type incompatible : « {messages[0]} »")


# ---------------------------------------------------------------------------
# 4) Filtres et KPI
# ---------------------------------------------------------------------------

def verifier_filtres():
    print("4) Filtres (catégories, plage numérique, période, cumul, colonnes absentes)")
    for chemin in FICHIERS:
        df = preparer(chemin)
        categorie = next(c for c in colonnes_par_role(df, "categorie") if 2 <= df[c].nunique() <= 20)
        nombre = colonnes_par_role(df, "nombre")[0]
        valeurs = valeurs_possibles(df[categorie])[:2]
        bas, haut = df[nombre].quantile(0.25), df[nombre].quantile(0.75)

        filtres = [{"colonne": categorie, "type": "categories", "valeurs": valeurs},
                   {"colonne": nombre, "type": "plage", "min": bas, "max": haut}]
        attendu = df[df[categorie].isin(valeurs) & (df[nombre] >= bas) & (df[nombre] <= haut)]
        obtenu, messages = appliquer_filtres(df, filtres)
        assert obtenu.equals(attendu) and messages == []

        for colonne_date in colonnes_par_role(df, "date"):
            # Un mois à partir de la 10e journée des données
            premier_jour = df[colonne_date].min().normalize() + pd.Timedelta(days=10)
            debut, fin = f"{premier_jour:%Y-%m-%d}", f"{premier_jour + pd.Timedelta(days=30):%Y-%m-%d}"
            filtre = {"colonne": colonne_date, "type": "periode", "debut": debut, "fin": fin}
            jours = df[colonne_date].dt.strftime("%Y-%m-%d")
            attendu = df[(jours >= debut) & (jours <= fin)]
            assert appliquer_filtres(df, [filtre])[0].equals(attendu), colonne_date
            compteur["filtres période"] += 1

        # Colonne absente / type changé : ignoré avec un message, données intactes
        obtenu, messages = appliquer_filtres(df, [{"colonne": "Inexistante", "type": "plage", "min": 0, "max": 1},
                                                  {"colonne": categorie, "type": "plage", "min": 0, "max": 1}])
        assert obtenu.equals(df) and len(messages) == 2
        # Aucune valeur choisie : résultat vide
        assert appliquer_filtres(df, [{"colonne": categorie, "type": "categories", "valeurs": []}])[0].empty
        print(f"   ✔ {chemin.name} : {len(attendu)} lignes avec filtre période, cumul catégorie + plage exact")


def verifier_kpi():
    print("5) KPI comparés à un calcul pandas indépendant")
    calculs_pandas = {
        "somme": lambda s: s.sum(), "moyenne": lambda s: s.mean(), "mediane": lambda s: s.median(),
        "min": lambda s: s.min(), "max": lambda s: s.max(), "nombre": lambda s: s.count(), "distinct": lambda s: s.nunique(),
    }
    for chemin in FICHIERS:
        df = preparer(chemin)
        nb = 0
        assert calculer_kpi(df, {"colonne": None, "calcul": "nombre"})["valeur"] == len(df)
        for colonne in df.columns:
            for calcul in calculs_possibles(df, colonne):
                resultat = calculer_kpi(df, {"colonne": colonne, "calcul": calcul})
                attendu = calculs_pandas[calcul](df[colonne])
                if isinstance(attendu, pd.Timestamp):
                    assert resultat["valeur"] == attendu
                else:
                    assert np.isclose(float(resultat["valeur"]), float(attendu)), (colonne, calcul)
                nb += 1
        # Pas de somme sur du texte
        texte = colonnes_par_role(df, "categorie")[0]
        assert "somme" not in calculs_possibles(df, texte)
        assert calculer_kpi(df, {"colonne": texte, "calcul": "somme"})["valeur"] is None
        # KPI avec filtres (via un élément du dashboard)
        nombre = colonnes_par_role(df, "nombre")[0]
        filtre = {"colonne": nombre, "type": "plage", "min": df[nombre].median(), "max": df[nombre].max()}
        element = nouvel_element("kpi", "test", {"colonne": nombre, "calcul": "somme"}, [filtre])
        attendu = df.loc[df[nombre].between(filtre["min"], filtre["max"]), nombre].sum()
        assert np.isclose(calculer_element(element, df)["kpi"]["valeur"], attendu)
        compteur["KPI"] += nb
        print(f"   ✔ {chemin.name} : {nb} KPI exacts (+ KPI filtré, + refus de « somme » sur du texte)")

    from modules.kpi import formater_court
    assert [formater_court(v) for v in [64735550.64, 15300, 9999.5, -2.5e9, 42]] == \
        ["64,74 M", "15,3 k", "9 999,5", "-2,5 Md", "42"]
    print("   ✔ forme courte des grands nombres : 64 735 550,64 → « 64,74 M », 15 300 → « 15,3 k »")

    vide = calculer_kpi(pd.DataFrame({"a": []}), {"colonne": "a", "calcul": "somme"})
    absent = calculer_kpi(pd.DataFrame({"a": [1]}), {"colonne": "b", "calcul": "somme"})
    assert vide["valeur"] is None and absent["valeur"] is None
    print(f"   ✔ messages : « {vide['message']} » / « {absent['message']} »")


# ---------------------------------------------------------------------------
# 6) Dashboard : disposition, sauvegarde, rechargement, export
# ---------------------------------------------------------------------------

def construire_dashboard(df: pd.DataFrame) -> dict:
    """Un dashboard avec 2 KPI et un graphique de chaque type."""
    categorie = next(c for c in colonnes_par_role(df, "categorie") if 2 <= df[c].nunique() <= 20)
    nombres = colonnes_par_role(df, "nombre")
    dashboard = dashboard_vide()
    dashboard["titre"] = "Test <b>échappé</b>"
    dashboard["elements"] = [
        nouvel_element("kpi", "Lignes", {"colonne": None, "calcul": "nombre"}),
        nouvel_element("graphique", "Barres", definition_par_defaut(type="barres", x=categorie, y=nombres[0])),
        nouvel_element("kpi", f"Moyenne {nombres[0]}", {"colonne": nombres[0], "calcul": "moyenne"}),
        nouvel_element("graphique", "Nuage", definition_par_defaut(type="nuage", x=nombres[0], y=nombres[1], couleur=categorie)),
        nouvel_element("graphique", "Histogramme", definition_par_defaut(type="histogramme", x=nombres[1])),
        nouvel_element("graphique", "Boîte", definition_par_defaut(type="boite", x=categorie, y=nombres[0])),
        nouvel_element("graphique", "Camembert", definition_par_defaut(type="camembert", x=categorie)),
        nouvel_element("graphique", "Corrélations", definition_par_defaut(type="chaleur")),
    ]
    dates = colonnes_par_role(df, "date")
    if dates:
        dashboard["elements"].append(nouvel_element(
            "graphique", "Lignes", definition_par_defaut(type="lignes", x=dates[0], y=nombres[0], periode="mois")))
    dashboard["filtres"] = [{"colonne": categorie, "type": "categories", "valeurs": valeurs_possibles(df[categorie])[:2]}]
    return dashboard


def verifier_disposition():
    print("6) Disposition : lignes de 12, réordonner, supprimer")
    elements = [{"id": str(i), "genre": g, "largeur": l} for i, (g, l) in
                enumerate([("kpi", "1/4"), ("graphique", "1/2"), ("kpi", "1/4"), ("graphique", "1/2"),
                           ("graphique", "1/3"), ("graphique", "Pleine")])]
    lignes = ranger_en_lignes([e for e in elements if e["genre"] == "graphique"])
    assert [[e["id"] for e in ligne] for ligne in lignes] == [["1", "3"], ["4"], ["5"]]
    # Monter le 2e KPI : il passe devant le 1er KPI (les graphiques entre eux ne comptent pas)
    assert [e["id"] for e in deplacer(elements, "2", -1)][:3] == ["2", "1", "0"]
    assert deplacer(elements, "0", -1) == elements  # déjà premier : rien ne change
    assert [e["id"] for e in supprimer(elements, "3")] == ["0", "1", "2", "4", "5"]
    print("   ✔ rangement en lignes, déplacement entre éléments de même genre, suppression")


def verifier_sauvegarde_et_export():
    print("7) Sauvegarde JSON, rechargement (même fichier et autre fichier), export HTML")
    for chemin in FICHIERS:
        original = charger(chemin)
        etapes = etapes_conversion(original) + [{"action": "supprimer_doublons"}]
        df, appliquees, _ = rejouer_tolerant(original, etapes)
        dashboard = construire_dashboard(df)

        # Sauvegarde -> texte JSON -> relecture
        texte = vers_json(construire_sauvegarde(dashboard, appliquees, chemin.name))
        json.loads(texte)  # JSON standard, sans type numpy
        relu = lire_sauvegarde(texte)
        assert relu["elements"] == json.loads(json.dumps(dashboard["elements"], default=str))
        assert relu["filtres"] == dashboard["filtres"] and relu["etapes_preparation"] == appliquees

        # Rechargement sur le même fichier : même préparation, aucune colonne manquante
        df_recharge, rejouees, messages = rejouer_tolerant(original, relu["etapes_preparation"])
        assert df_recharge.equals(df) and messages == [] and verifier_compatibilite(relu, df_recharge) == []

        # Export HTML
        debut = time.perf_counter()
        page = exporter_html(dashboard, df, dashboard["titre"])
        duree = time.perf_counter() - debut
        nb_graphiques = sum(1 for e in dashboard["elements"] if e["genre"] == "graphique")
        assert page.count('class="plotly-graph-div"') == nb_graphiques
        assert "<script src=" not in page and "Plotly.newPlot" in page   # plotly.js inclus : pas besoin d'Internet
        assert "Test &lt;b&gt;échappé&lt;/b&gt;" in page                   # texte échappé (pas de HTML injecté)
        donnees = appliquer_filtres(df, dashboard["filtres"])[0]
        assert f">{len(donnees)}<" in page.replace(" ", "")                # KPI « Lignes » = lignes filtrées

        # Rechargement sur un AUTRE fichier : messages clairs, aucun plantage
        autre_chemin = next(f for f in FICHIERS if f != chemin)
        autre = charger(autre_chemin)
        df_autre, rejouees, messages_etapes = rejouer_tolerant(autre, relu["etapes_preparation"])
        messages = verifier_compatibilite(relu, df_autre)
        assert messages, "des colonnes absentes auraient dû être signalées"
        page_autre = exporter_html(relu, df_autre)
        for element in relu["elements"]:
            calculer_element(element, df_autre)
        print(f"   ✔ {chemin.name} : JSON relu à l'identique, préparation rejouée à l'identique, "
              f"HTML {len(page) / 1e6:.1f} Mo en {duree:.1f} s ({nb_graphiques} graphiques) | "
              f"rechargé sur {autre_chemin.name} : {len(messages)} élément(s)/filtre(s) signalé(s), "
              f"{len(messages_etapes)} étape(s) ignorée(s), pas de plantage")

    for contenu, attendu in [("{pas du json", "JSON"), ('{"a": 1}', "PyBI"),
                             ('{"application": "PyBI Studio", "elements": [{"genre": "x"}]}', "mal formé")]:
        try:
            lire_sauvegarde(contenu)
            raise AssertionError(contenu)
        except ErreurDashboard as erreur:
            assert attendu in str(erreur)
            print(f"   ✔ fichier invalide : « {erreur} »")


# ---------------------------------------------------------------------------
# 8) Interface (simulation Streamlit)
# ---------------------------------------------------------------------------

def lancer_app(df: pd.DataFrame, nom: str) -> AppTest:
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=120)
    app.session_state["donnees"] = df
    app.session_state["donnees_originales"] = df.copy()
    app.session_state["nom_fichier"] = nom
    app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
    app.session_state["historique"] = []
    return app.run()


def widget(liste, libelle):
    return next(w for w in liste if w.label == libelle)


def choisir(app, libelle, valeur):
    """Choisit une valeur dans une liste déroulante (par sa vraie valeur, pas son libellé affiché)."""
    widget(app.selectbox, libelle).set_value(valeur).run()
    assert not app.exception, (libelle, valeur, app.exception)


def types_proposes(app) -> list[str]:
    """Types de graphiques proposés (les clés, ex. "barres"), à partir des libellés affichés."""
    libelles = widget(app.selectbox, "Type de graphique").options
    return [cle for cle, nom in TYPES_GRAPHIQUES.items() if nom in libelles]


def verifier_interface():
    print("8) Interface Streamlit")
    for chemin in FICHIERS:
        df = preparer(chemin)
        app = lancer_app(df, chemin.name)
        app.switch_page("vues/visualisation.py").run()
        assert not app.exception, app.exception

        # Chaque colonne en X, puis chaque type proposé pour la première colonne
        for x in df.columns:
            choisir(app, "Axe X", x)
            assert app.get("plotly_chart"), x
        choisir(app, "Axe X", df.columns[0])
        types = types_proposes(app)
        for type_g in types:
            choisir(app, "Type de graphique", type_g)
            assert app.get("plotly_chart"), type_g
            widget(app.button, "Ajouter au dashboard").click().run()
        widget(app.button, "Ajouter le KPI au dashboard").click().run()
        elements = app.session_state["dashboard"]["elements"]
        assert not app.exception and len(elements) == len(types) + 1

        app.switch_page("vues/dashboard.py").run()
        assert not app.exception, app.exception
        assert len(app.get("plotly_chart")) == len(elements) - 1 and len(app.metric) == 1
        print(f"   ✔ {chemin.name} : toutes les colonnes en X, {len(elements) - 1} types ajoutés + 1 KPI, dashboard affiché")

    # Scénario détaillé sur ventes.csv
    df = preparer(RACINE / "data" / "ventes.csv")
    app = lancer_app(df, "ventes.csv")
    app.switch_page("vues/visualisation.py").run()

    # Filtres de la page : choisir « Canal », ne garder que « En ligne »
    widget(app.multiselect, "Filtrer sur les colonnes").select("Canal").run()
    widget(app.multiselect, "Canal").unselect("Magasin").run()
    attendu = (df["Canal"] == "En ligne").sum()
    assert any(f"{attendu} ligne(s) retenue(s)" in c.value for c in app.caption)
    widget(app.button, "Ajouter au dashboard").click().run()
    assert app.session_state["dashboard"]["elements"][0]["filtres"][0]["valeurs"] == ["En ligne"]
    # Tout décocher -> message « aucune ligne » ; réinitialiser -> toutes les lignes
    widget(app.multiselect, "Canal").unselect("En ligne").run()
    assert any("Aucune ligne ne correspond" in w.value for w in app.warning)
    widget(app.button, "Réinitialiser les filtres").click().run()
    assert any(f"{len(df)} ligne(s) retenue(s)" in c.value for c in app.caption)
    print(f"   ✔ filtre Visualisation : {attendu} lignes « En ligne », message si vide, réinitialisation")

    # KPI personnalisé
    choisir(app, "Colonne du KPI", "Chiffre d'affaires (€)")
    widget(app.text_input, "Libellé").input("CA total").run()
    assert app.metric[0].label == "CA total"
    widget(app.button, "Ajouter le KPI au dashboard").click().run()

    # Dashboard : filtre global, édition, suppression de colonne
    app.switch_page("vues/dashboard.py").run()
    kpi = next(m for m in app.metric if m.label == "CA total")
    attendu = calculer_kpi(df, {"colonne": "Chiffre d'affaires (€)", "calcul": "somme"})
    assert kpi.value == attendu["texte_court"] and attendu["texte"] in kpi.help  # forme courte + valeur exacte en aide
    widget(app.multiselect, "Filtrer sur les colonnes").select("Canal").run()
    widget(app.multiselect, "Canal").unselect("En ligne").run()
    attendu = df.loc[df["Canal"] == "Magasin", "Chiffre d'affaires (€)"].sum()
    assert next(m for m in app.metric if m.label == "CA total").value == calculer_kpi(
        df[df["Canal"] == "Magasin"], {"colonne": "Chiffre d'affaires (€)", "calcul": "somme"})["texte_court"]
    print(f"   ✔ filtre global « Magasin » : KPI CA total = {attendu:,.2f} (calcul pandas)")

    widget(app.toggle, "Modifier la disposition").set_value(True).run()
    elements = app.session_state["dashboard"]["elements"]
    id_kpi = next(e["id"] for e in elements if e["genre"] == "kpi")
    widget(app.text_input, "Titre").input("Chiffre d'affaires").run()   # 1er titre = 1er élément affiché (le KPI)
    app.selectbox(key=f"largeur_{id_kpi}").select("1/2").run()
    kpi = next(e for e in app.session_state["dashboard"]["elements"] if e["id"] == id_kpi)
    assert kpi["titre"] == "Chiffre d'affaires" and kpi["largeur"] == "1/2"
    id_graphique = next(e["id"] for e in elements if e["genre"] == "graphique")
    app.button(key=f"supprimer_{id_graphique}").click().run()
    assert all(e["id"] != id_graphique for e in app.session_state["dashboard"]["elements"])
    assert not app.exception
    print("   ✔ édition : renommer, changer la largeur, supprimer")

    # Ajouter un graphique sur « Région », puis supprimer la colonne dans Préparation
    app.switch_page("vues/visualisation.py").run()
    choisir(app, "Axe X", "Région")
    widget(app.button, "Ajouter au dashboard").click().run()
    app.switch_page("vues/preparation.py").run()
    widget(app.selectbox, "Opération").select("Supprimer une colonne").run()
    widget(app.selectbox, "Colonne").select("Région").run()
    widget(app.button, "Appliquer").click().run()
    app.switch_page("vues/dashboard.py").run()
    assert not app.exception
    assert any("Région" in c.value and "absente" in c.value for c in app.caption)
    print("   ✔ colonne supprimée dans Préparation : le dashboard affiche un message, sans planter")


def verifier_gros_fichier():
    print("9) Fluidité sur 50 000 lignes")
    df = preparer(RACINE / "data" / "ventes.csv")
    gros = pd.concat([df] * (50_000 // len(df) + 1)).head(50_000).reset_index(drop=True)

    app = lancer_app(gros, "gros.csv")
    debut = time.perf_counter()
    app.switch_page("vues/visualisation.py").run()
    print(f"   ✔ page Visualisation : {time.perf_counter() - debut:.2f} s")
    # Une colonne de chaque rôle en X, et tous les types proposés pour chacune
    for x in ["Région", "Date", "Quantité"]:
        choisir(app, "Axe X", x)
        for type_g in types_proposes(app):
            debut = time.perf_counter()
            choisir(app, "Type de graphique", type_g)
            print(f"   ✔ X = {x}, {TYPES_GRAPHIQUES[type_g].lower()} : {time.perf_counter() - debut:.2f} s")

    dashboard = construire_dashboard(gros)
    app.session_state["dashboard"] = dashboard
    debut = time.perf_counter()
    app.switch_page("vues/dashboard.py").run()
    assert not app.exception, app.exception
    print(f"   ✔ dashboard de {len(dashboard['elements'])} éléments : {time.perf_counter() - debut:.2f} s")
    debut = time.perf_counter()
    page = exporter_html(dashboard, gros)
    print(f"   ✔ export HTML : {time.perf_counter() - debut:.2f} s, {len(page) / 1e6:.1f} Mo")


if __name__ == "__main__":
    verifier_tous_les_graphiques()
    verifier_options_graphiques()
    verifier_messages_graphiques()
    verifier_filtres()
    verifier_kpi()
    verifier_disposition()
    verifier_sauvegarde_et_export()
    verifier_interface()
    verifier_gros_fichier()
    print(f"\nTotaux : {dict(compteur)}")
    print("Toutes les vérifications des étapes 3 et 4 sont passées ✅")
