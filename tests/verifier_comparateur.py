"""
Vérifications du comparateur de datasets (Phase 3, bloc E).

Lancement (depuis la racine du projet) :  python tests/verifier_comparateur.py

Les chiffres du comparateur (pandas) sont recalculés ici en Python pur (listes, comptes).
"""

import math
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd

from modules.comparaison import comparer
from modules.preparation import rejouer
from verifier_etape3_4 import charger, lancer_app, widget
from verifier_recettes import RECETTES, autre_fichier


def vide(v) -> bool:
    return v is None or (not isinstance(v, str) and pd.isna(v))


def proche(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def verifier_chiffres(a: pd.DataFrame, b: pd.DataFrame, r: dict):
    """Recalcule tout ce qui porte sur les colonnes communes, sans les méthodes pandas du module."""
    lignes = r["lignes"]
    assert (lignes["a"], lignes["b"]) == (len(a), len(b))
    assert lignes["doublons_a"] == len(a) - len(set(map(tuple, a.astype(str).values.tolist())))
    assert lignes["doublons_b"] == len(b) - len(set(map(tuple, b.astype(str).values.tolist())))

    for (col_a, col_b), ligne in zip(r["colonnes"]["communes"], r["manquants"]["tableau"].itertuples(index=False)):
        assert ligne[1] == sum(vide(v) for v in a[col_a].tolist()) and ligne[2] == sum(vide(v) for v in b[col_b].tolist())

    if lignes["identiques"]:
        colonnes = lignes["identiques"]["colonnes"]
        paires = [(ca, cb) for ca, cb in r["colonnes"]["communes"] if cb in colonnes]

        def cle(valeur, nombre):
            if vide(valeur):
                return "∅"
            return float(valeur) if nombre else str(valeur)

        def tuples(df, cote):
            noms = [ca if cote == "a" else cb for ca, cb in paires]
            nombres = [pd.api.types.is_numeric_dtype(df[n]) and not pd.api.types.is_bool_dtype(df[n]) for n in noms]
            return [tuple(cle(v, est) for v, est in zip(ligne, nombres)) for ligne in df[noms].values.tolist()]
        ta, tb = tuples(a, "a"), tuples(b, "b")
        sa, sb = set(ta), set(tb)
        assert lignes["identiques"]["retrouvees"] == sum(t in sa for t in tb)
        assert lignes["identiques"]["disparues"] == sum(t not in sb for t in ta)


def paire(nom, a, b, attendu):
    debut = time.perf_counter()
    r = comparer(a, b)
    duree = time.perf_counter() - debut
    verifier_chiffres(a, b, r)
    attendu(r)
    print(f"   ✔ {nom} ({duree:.2f} s)")
    for phrase in r["en_bref"][:4]:
        print(f"      · {phrase[:150]}")
    return r


def verifier_paires():
    print("1) Plusieurs paires, chiffres recalculés en Python pur")
    ventes = charger(RACINE / "data" / "ventes.csv")
    etudiants = charger(RACINE / "data" / "etudiants.csv")
    ingenierie = charger(RACINE / "data" / "ingenierie.xlsx")

    def original_prepare(r):
        c = r["colonnes"]
        assert c["ajoutees"] == ["CA (€)"] and c["supprimees"] == ["Chiffre d'affaires (€)", "Devise"]
        assert {t["colonne"]: t["apres"] for t in r["structure"]["types"]} == {"Date": "Date"}
        assert r["lignes"]["doublons_b"] == 0 and r["manquants"]["total_b"] < r["manquants"]["total_a"]
        assert "Date" not in r["lignes"]["identiques"]["colonnes"]  # type changé : exclue de la comparaison des lignes
    paire("ventes.csv : original → préparé par une recette", ventes, rejouer(ventes, RECETTES["ventes.csv"]), original_prepare)

    def deux_mois(r):
        assert not r["colonnes"]["ajoutees"] and not r["colonnes"]["supprimees"] and not r["structure"]["types"]
        assert r["lignes"]["identiques"]["retrouvees"] < 5
    paire("ventes.csv : deux fichiers du même type (autre mois)", ventes, autre_fichier("ventes.csv", 2025), deux_mois)

    def aucune_commune(r):
        assert not r["colonnes"]["communes"] and r["lignes"]["identiques"] is None
        assert r["manquants"]["tableau"].empty
        assert r["en_bref"][0].startswith("Aucune colonne en commun")
    paire("ventes.csv / etudiants.csv : aucune colonne commune", ventes, etudiants, aucune_commune)
    paire("ingenierie.xlsx / ventes.csv : aucune colonne commune (Excel / CSV)", ingenierie, ventes, aucune_commune)

    def identiques(r):
        assert r["identiques"] and len(r["en_bref"]) == 1
    paire("etudiants.csv / copie identique", etudiants, etudiants.copy(), identiques)

    renomme = etudiants.rename(columns={c: f"  {c.upper()} " for c in etudiants.columns})
    def rapprochees(r):
        assert len(r["colonnes"]["rapprochees"]) == etudiants.shape[1] and not r["colonnes"]["ajoutees"]
        assert r["lignes"]["identiques"]["nouvelles"] == 0
    paire("etudiants.csv / mêmes colonnes en MAJUSCULES avec espaces : rapprochées", etudiants, renomme, rapprochees)

    modifie = etudiants.drop(columns=["Moyenne", "Admis"]).assign(**{"Bourse": "non", "Âge": etudiants["Âge"].astype(str)})
    modifie = modifie[modifie["Filière"] != modifie["Filière"].mode()[0]]
    def partiel(r):
        assert r["colonnes"]["supprimees"] == ["Moyenne", "Admis"] and r["colonnes"]["ajoutees"] == ["Bourse"]
        assert [t["colonne"] for t in r["structure"]["types"]] == ["Âge"]
    paire("etudiants.csv / colonnes retirées, ajoutée, type changé, une filière retirée", etudiants, modifie, partiel)

    def ingenierie_prepare(r):
        assert [t["colonne"] for t in r["structure"]["types"]] == ["Pression (bar)"]
        assert len(r["lignes"]["identiques"]["colonnes"]) == ingenierie.shape[1] - 1
    paire("ingenierie.xlsx : original → préparé (nombres en texte convertis)", ingenierie,
          rejouer(ingenierie, RECETTES["ingenierie.xlsx"]), ingenierie_prepare)


def verifier_cas_limites():
    print("2) Cas limites : aucun plantage")
    alea = np.random.default_rng(0)
    ventes = charger(RACINE / "data" / "ventes.csv")
    grand = pd.DataFrame({"x": alea.normal(0, 1, 50_000), "cat": alea.choice(list("abcde"), 50_000),
                          "d": pd.Timestamp("2024-01-01") + pd.to_timedelta(alea.integers(0, 300, 50_000), "D")})
    cas = {
        "B sans aucune ligne": (ventes, ventes.head(0)),
        "A sans aucune ligne": (ventes.head(0), ventes),
        "une colonne entièrement vide": (pd.DataFrame({"v": [np.nan] * 10}), pd.DataFrame({"v": [1.0] * 10})),
        "valeurs nulles dans A": (pd.DataFrame({"v": [0, 0, 0]}), pd.DataFrame({"v": [1, 2, 3]})),
        "une colonne chacun, noms différents": (pd.DataFrame({"a": [1]}), pd.DataFrame({"b": ["x"]})),
        "500 valeurs différentes": (pd.DataFrame({"code": [f"c{i}" for i in range(500)]}),
                                    pd.DataFrame({"code": [f"c{i}" for i in range(250, 750)]})),
        "50 000 lignes de chaque côté": (grand, grand.sample(frac=1, random_state=1).assign(x=lambda d: d["x"] + 0.5)),
    }
    for nom, (a, b) in cas.items():
        debut = time.perf_counter()
        r = comparer(a, b)
        verifier_chiffres(a, b, r)
        assert r["en_bref"] and all(isinstance(p, str) and "nan" not in p.lower() for p in r["en_bref"]), r["en_bref"]
        print(f"   ✔ {nom} ({time.perf_counter() - debut:.2f} s) : {r['en_bref'][-1][:110]}")


def verifier_page():
    print("3) Page « Comparateur » (AppTest)")
    ventes = charger(RACINE / "data" / "ventes.csv")
    app = lancer_app(ventes, "ventes.csv")
    app.session_state["donnees"] = rejouer(ventes, RECETTES["ventes.csv"])
    app.switch_page("vues/comparateur.py").run()
    assert not app.exception, app.exception
    bref = [m.value for m in app.markdown if m.value.startswith("- ")]
    assert any("CA (€)" in p for p in bref) and any("change de type" in p for p in bref)
    assert len(app.get("plotly_chart")) >= 2
    assert [t.label.split(": ")[-1] for t in app.tabs] == ["Colonnes", "Lignes", "Valeurs manquantes"]
    print(f"   ✔ données originales (A) / préparées (B) : {len(bref)} phrases, 3 onglets (Colonnes, Lignes, "
          "Valeurs manquantes), graphiques")

    # Sans dataset chargé : seules les sources « fichier » et « exemple » ; deux exemples sans colonne commune
    app = lancer_app(ventes, "ventes.csv")
    app.session_state["donnees"] = None
    app.switch_page("vues/comparateur.py").run()
    assert not app.exception
    assert app.session_state["comp_source_A"] == "exemple"
    widget(app.selectbox, "Exemple").set_value(RACINE / "data" / "ventes.csv").run()
    app.selectbox(key="comp_exemple_B").set_value(RACINE / "data" / "etudiants.csv").run()
    assert not app.exception
    assert any("Aucune colonne en commun" in m.value for m in app.markdown)
    print("   ✔ sans dataset actif : exemples ventes / etudiants comparés, « aucune colonne en commun », pas d'erreur")

    app.segmented_control(key="comp_source_B").set_value("fichier").run()
    assert not app.exception and any("Choisis les deux fichiers" in i.value for i in app.info)
    print("   ✔ un seul fichier choisi : message d'attente, pas d'erreur")


if __name__ == "__main__":
    verifier_paires()
    verifier_cas_limites()
    verifier_page()
    print("\nToutes les vérifications du comparateur sont passées ✅")
