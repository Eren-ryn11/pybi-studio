"""
Vérifications de l'étape 1.

Lancement (depuis la racine du projet) :  python tests/verifier_etape1.py
"""

import io
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))  # pour pouvoir importer modules/ et vues/

import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.chargement import ErreurChargement, charger_fichier, lister_exemples
from modules.types_colonnes import decrire_colonnes


# Pages déclarées dans app.py (chemins relatifs à app.py).
PAGES = ["vues/donnees.py", "vues/qualite.py", "vues/preparation.py",
         "vues/visualisation.py", "vues/dashboard.py", "vues/machine_learning.py"]


def lancer_app(df: pd.DataFrame | None = None, nom: str = "test.csv") -> AppTest:
    """Démarre l'application simulée, éventuellement avec un dataset déjà en mémoire."""
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60)
    if df is not None:
        app.session_state["donnees"] = df
        app.session_state["donnees_originales"] = df.copy()
        app.session_state["nom_fichier"] = nom
        app.session_state["infos_lecture"] = {"format": "CSV", "encodage": "utf-8", "separateur": "virgule"}
    return app.run()


def verifier_datasets_exemples():
    print("1) Chargement des datasets d'exemple")
    exemples = lister_exemples(RACINE / "data")
    assert len(exemples) == 6, f"6 exemples attendus (3 CSV / Excel + 3 JSON), {len(exemples)} trouvés"
    for chemin in exemples:
        df, infos = charger_fichier(chemin.name, chemin.read_bytes())
        types = decrire_colonnes(df)
        assert df.shape[1] > 1, f"{chemin.name} : séparateur mal détecté"
        assert df.isna().sum().sum() > 0, f"{chemin.name} : aucune valeur manquante"
        assert df.duplicated().sum() > 0, f"{chemin.name} : aucun doublon"
        details = {cle: valeur for cle, valeur in infos.items() if cle != "avertissements"}
        print(f"   ✔ {chemin.name}: {df.shape[0]} lignes × {df.shape[1]} colonnes, "
              f"{df.isna().sum().sum()} vides, {df.duplicated().sum()} doublons — {details}")
        for _, ligne in types.iterrows():
            print(f"       - {ligne['Colonne']:<28} {ligne['Type détecté']}")


def verifier_fichiers_invalides():
    print("2) Messages d'erreur sur fichiers invalides")
    cas = {
        "vide.csv": b"",
        "image.png": b"\x89PNG...",
        "ancien.xls": b"abc",
        "casse.xlsx": b"ceci n'est pas un Excel",
        "decale.csv": b"a,b\n1,2\n3,4,5,6\n",
    }
    for nom, contenu in cas.items():
        try:
            charger_fichier(nom, contenu)
        except ErreurChargement as erreur:
            print(f"   ✔ {nom}: {erreur}")
        else:
            raise AssertionError(f"{nom} aurait dû provoquer une erreur")


def verifier_interface():
    print("3) Interface Streamlit : chargement et navigation")
    app = lancer_app()
    assert not app.exception, app.exception

    # Charger chaque exemple via le bouton de l'onglet « Utiliser un exemple »
    for nom in ["etudiants.csv", "ingenierie.xlsx", "ventes.csv"]:
        app.selectbox[0].select(nom).run()
        app.button[0].click().run()
        assert not app.exception, app.exception
        assert not app.error, [e.value for e in app.error]
        assert app.session_state["nom_fichier"] == nom
        # La carte de la barre latérale montre le nouveau dataset dès ce clic
        assert any(nom in texte.value for texte in app.sidebar.markdown), "carte du dataset pas à jour"
        print(f"   ✔ {nom} chargé depuis l'interface, carte de la barre latérale à jour")

    # Chaque page s'affiche, et les données restent en mémoire
    for page in PAGES + ["vues/donnees.py"]:
        app.switch_page(page).run()
        assert not app.exception, f"{page} : {app.exception}"
        assert app.session_state["nom_fichier"] == "ventes.csv"
        print(f"   ✔ {page} OK, données conservées")


def verifier_curseur_apercu():
    print("4) Curseur « Nombre de lignes affichées »")

    # Petits datasets : 1 ligne (pas de curseur) et 3 lignes (curseur 1 → 3)
    app = lancer_app(pd.DataFrame({"a": [1], "b": ["x"]}))
    assert not app.exception, app.exception
    assert len(app.slider) == 0
    print("   ✔ 1 ligne : pas de curseur, la ligne est affichée")

    app = lancer_app(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}))
    assert not app.exception, app.exception
    curseur = app.slider[0]
    assert (curseur.min, curseur.max, curseur.value) == (1, 3, 3), (curseur.min, curseur.max, curseur.value)
    print("   ✔ 3 lignes : curseur de 1 à 3, valeur 3")

    # Gros dataset : 50 000 lignes construites à partir de ventes.csv
    ventes, _ = charger_fichier("ventes.csv", (RACINE / "data" / "ventes.csv").read_bytes())
    gros = pd.concat([ventes] * (50_000 // len(ventes) + 1)).head(50_000).reset_index(drop=True)
    contenu = gros.to_csv(index=False, sep=";", decimal=",").encode("utf-8")

    debut = time.perf_counter()
    gros, _ = charger_fichier("gros.csv", contenu)
    decrire_colonnes(gros)
    print(f"   ✔ 50 000 lignes : lecture + détection des types en {time.perf_counter() - debut:.2f} s")

    debut = time.perf_counter()
    app = lancer_app(gros, "gros.csv")
    assert not app.exception, app.exception
    curseur = app.slider[0]
    assert (curseur.min, curseur.max, curseur.value) == (1, 50_000, 10), (curseur.min, curseur.max, curseur.value)
    print(f"   ✔ 50 000 lignes : curseur de 1 à 50 000, valeur 10, page affichée en {time.perf_counter() - debut:.2f} s")

    debut = time.perf_counter()
    curseur.set_value(50_000).run()
    assert not app.exception, app.exception
    assert len(app.dataframe[0].value) == 50_000
    print(f"   ✔ curseur au maximum : 50 000 lignes affichées en {time.perf_counter() - debut:.2f} s")


if __name__ == "__main__":
    verifier_datasets_exemples()
    verifier_fichiers_invalides()
    verifier_interface()
    verifier_curseur_apercu()
    print("\nToutes les vérifications sont passées ✅")
