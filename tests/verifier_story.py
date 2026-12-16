"""
Vérifications de la Data Story (Phase 3, bloc B).

Lancement (depuis la racine du projet) :  python tests/verifier_story.py

Les chiffres du rapport (calculés avec pandas) sont recalculés ici AUTREMENT :
en Python pur (boucles, dictionnaires, module statistics), sans les méthodes pandas
utilisées par modules/story/points.py. Les deux calculs doivent donner la même chose.
"""

import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

import numpy as np
import pandas as pd
from pptx import Presentation

from modules.guide.llm_groq import ErreurLLM
from modules.story import exports, reformulation
from modules.story.figures import figure_plotly, image_png
from modules.story.points import MIN_LIGNES_GROUPE, analyser, nb
from verifier_etape3_4 import lancer_app, preparer, widget

FICHIERS = ["ventes.csv", "etudiants.csv", "ingenierie.xlsx"]


def proche(a, b, tolerance=1e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance)


def valeurs(df, colonne) -> list:
    """La colonne en simple liste Python, sans les cellules vides."""
    return [v for v in df[colonne].tolist() if not (v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT
                                                     or (not isinstance(v, str) and pd.isna(v)))]


def quartiles(liste) -> tuple[float, float, float]:
    """Q1, médiane, Q3 par interpolation linéaire (méthode « inclusive » = celle de pandas par défaut)."""
    q1, mediane, q3 = statistics.quantiles(liste, n=4, method="inclusive")
    return q1, mediane, q3


def point(rapport, cle):
    return next((p for p in rapport["points"] if p["cle"] == cle), None)


def texte_present(valeur, phrase, decimales=1):
    """Le chiffre recalculé apparaît bien, formaté à la française, dans la phrase."""
    assert nb(valeur, decimales) in phrase, (nb(valeur, decimales), phrase)


# ---------------------------------------------------------------------------
# 1) Chiffres vérifiés par un calcul indépendant
# ---------------------------------------------------------------------------

def verifier_mesure(df, p):
    colonne = p["titre"].split("« ")[1].split(" »")[0]
    liste = [float(v) for v in valeurs(df, colonne)]
    q1, mediane, q3 = quartiles(liste)
    c = p["chiffres"]
    for nom, attendu in [("min", min(liste)), ("max", max(liste)), ("q1", q1), ("mediane", mediane), ("q3", q3),
                         ("moyenne", statistics.fmean(liste))]:
        assert proche(c[nom], attendu), (nom, c[nom], attendu)
        texte_present(attendu, p["phrase"])
    if c["total"] is not None:
        assert proche(c["total"], math.fsum(liste))
        texte_present(math.fsum(liste), p["phrase"])
    assert sum(p["graphique"]["effectifs"]) == len(liste)
    return f"mesure « {colonne} » (médiane {nb(mediane)}, Q1 {nb(q1)}, Q3 {nb(q3)})"


def verifier_repartition(df, p):
    colonne = p["cle"].split(":", 1)[1]
    compte = Counter(str(v) for v in valeurs(df, colonne))
    premiere, effectif = compte.most_common(1)[0]
    total = sum(compte.values())
    c = p["chiffres"]
    assert c["effectif"] == effectif and c["total"] == total and c["nb_valeurs"] == len(compte)
    assert compte[c["premiere"]] == effectif  # en cas d'égalité, une autre valeur ex aequo est acceptable
    assert proche(c["part"], 100 * effectif / total)
    texte_present(100 * effectif / total, p["phrase"])
    assert f"({effectif} sur {total})" in p["phrase"]
    return f"répartition « {colonne} » ({c['premiere']} : {effectif}/{total})"


def verifier_contributeur(df, p):
    c = p["chiffres"]
    mesure = p["phrase"].split("total de « ")[1].split(" »")[0]
    sommes = defaultdict(float)
    for groupe, valeur in zip(df[c["colonne"]].tolist(), df[mesure].tolist()):
        if not pd.isna(groupe) and not pd.isna(valeur):
            sommes[str(groupe)] += float(valeur)
    premier = max(sommes, key=sommes.get)
    total = math.fsum(sommes.values())
    assert c["premier"] == premier and proche(c["somme"], sommes[premier]) and proche(c["total"], total)
    texte_present(sommes[premier], p["phrase"])
    texte_present(100 * sommes[premier] / total, p["phrase"])
    return f"contributeur « {premier} » ({nb(100 * sommes[premier] / total)} % de « {mesure} »)"


def verifier_groupes(df, p):
    c = p["chiffres"]
    mesure = p["phrase"].split("« ")[1].split(" »")[0]
    sommes, nombres = defaultdict(float), defaultdict(int)
    for groupe, valeur in zip(df[c["colonne"]].tolist(), df[mesure].tolist()):
        if not pd.isna(groupe) and not pd.isna(valeur):
            sommes[str(groupe)] += float(valeur)
            nombres[str(groupe)] += 1
    moyennes = {g: sommes[g] / nombres[g] for g in sommes if nombres[g] >= MIN_LIGNES_GROUPE}
    haut, bas = max(moyennes, key=moyennes.get), min(moyennes, key=moyennes.get)
    assert (c["haut"], c["bas"]) == (haut, bas)
    assert proche(c["moyenne_haut"], moyennes[haut]) and proche(c["moyenne_bas"], moyennes[bas])
    texte_present(moyennes[haut], p["phrase"], 2)
    texte_present(moyennes[bas], p["phrase"], 2)
    return f"groupes « {haut} » {nb(moyennes[haut], 2)} / « {bas} » {nb(moyennes[bas], 2)}"


def droite_moindres_carres(ys):
    """Pente et ordonnée à l'origine, avec les formules du cours (pas numpy.polyfit)."""
    n = len(ys)
    xs = list(range(n))
    mx, my = sum(xs) / n, sum(ys) / n
    pente = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return pente, my - pente * mx


def verifier_tendance(df, p, rapport):
    c = p["chiffres"]
    assert c["periode"] == "mois"  # les deux fichiers datés couvrent moins de 3 ans et plus de 2 mois
    colonne_date = next(col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col]))
    mesure = rapport["apercu"]["chiffres"]["mesure"]
    montant = "total de" in p["phrase"]
    par_mois = defaultdict(list)
    for date, valeur in zip(df[colonne_date].tolist(), df[mesure].tolist()):
        if not pd.isna(date):
            par_mois[(date.year, date.month)].append(valeur)
    mois = sorted(par_mois)
    if montant:
        serie = [math.fsum(v for v in par_mois[m] if not pd.isna(v)) for m in mois]
    else:
        serie = [statistics.fmean([v for v in par_mois[m] if not pd.isna(v)]) for m in mois]
    assert len(serie) == c["nb_periodes"] and all(proche(a, b) for a, b in zip(serie, c["valeurs"]))
    pente, origine = droite_moindres_carres(serie)
    debut, fin = origine, origine + pente * (len(serie) - 1)
    assert proche(c["debut_tendance"], debut, 1e-6) and proche(c["fin_tendance"], fin, 1e-6)
    assert proche(c["variation_pct"], 100 * (fin - debut) / abs(debut), 1e-6)
    assert proche(c["valeur_pic"], max(serie)) and proche(c["valeur_creux"], min(serie))
    for v in (debut, fin, max(serie), min(serie)):
        texte_present(v, p["phrase"])
    return f"tendance mensuelle ({len(serie)} mois, {nb(100 * (fin - debut) / abs(debut))} %)"


def pearson(xs, ys) -> float:
    paires = [(x, y) for x, y in zip(xs, ys) if not pd.isna(x) and not pd.isna(y)]
    n = len(paires)
    mx, my = sum(x for x, _ in paires) / n, sum(y for _, y in paires) / n
    cov = sum((x - mx) * (y - my) for x, y in paires)
    return cov / math.sqrt(sum((x - mx) ** 2 for x, _ in paires) * sum((y - my) ** 2 for _, y in paires))


def verifier_correlations(df, p):
    for a, b, r in p["chiffres"]["paires"]:
        attendu = pearson(df[a].tolist(), df[b].tolist())
        assert proche(r, attendu, 1e-9), (a, b, r, attendu)
        texte_present(attendu, p["phrase"], 2)
    a, b, r = p["chiffres"]["paires"][0]
    return f"corrélation « {a} » / « {b} » = {nb(r, 2)}"


def verifier_anomalies(df, p):
    c = p["chiffres"]
    liste = [float(v) for v in valeurs(df, c["colonne"])]
    q1, _, q3 = quartiles(liste)
    bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    hors = [v for v in liste if v < bas or v > haut]
    assert proche(c["borne_basse"], bas) and proche(c["borne_haute"], haut) and c["nombre"] == len(hors)
    assert proche(min(c["exemples"]), min(hors)) and proche(max(c["exemples"]), max(hors))
    assert f"{len(hors)} valeur(s)" in p["phrase"]
    return f"anomalies « {c['colonne']} » ({len(hors)} hors de [{nb(bas, 2)} ; {nb(haut, 2)}])"


def verifier_qualite(df, p):
    c = p["chiffres"]
    lignes = [tuple("∅" if pd.isna(v) else v for v in ligne) for ligne in df.itertuples(index=False)]
    vides = sum(1 for ligne in df.itertuples(index=False) for v in ligne if pd.isna(v))
    doublons = len(lignes) - len(set(lignes))
    completude = 100 * (1 - vides / (df.shape[0] * df.shape[1]))
    unicite = 100 * (1 - doublons / len(df))
    assert c["vides"] == vides and c["doublons"] == doublons
    assert proche(c["completude"], completude) and proche(c["unicite"], unicite)
    assert c["score"] == round((completude + unicite + c["coherence"]) / 3)
    texte_present(completude, p["phrase"])
    assert f"{doublons} ligne(s) en double" in p["phrase"] and f"{c['score']}/100" in p["phrase"]
    return f"qualité {c['score']}/100 ({vides} vides, {doublons} doublons)"


VERIFICATIONS = {"mesure": verifier_mesure, "contributeur": verifier_contributeur, "groupes": verifier_groupes,
                 "correlations": verifier_correlations, "anomalies": verifier_anomalies, "qualite": verifier_qualite}


def verifier_chiffres():
    print("1) Chaque chiffre recalculé indépendamment (Python pur, module statistics)")
    for fichier in FICHIERS:
        df = preparer(RACINE / "data" / fichier)
        rapport = analyser(df, fichier)
        assert proche(rapport["apercu"]["chiffres"]["lignes"], len(df))
        bilans = []
        for p in rapport["points"]:
            if p["cle"].startswith("repartition:"):
                bilans.append(verifier_repartition(df, p))
            elif p["cle"] == "tendance":
                bilans.append(verifier_tendance(df, p, rapport))
            else:
                bilans.append(VERIFICATIONS[p["cle"]](df, p))
        print(f"   ✔ {fichier} : {len(rapport['points'])} points vérifiés")
        for bilan in bilans:
            print(f"      · {bilan}")


# ---------------------------------------------------------------------------
# 2) Le rapport s'adapte au dataset
# ---------------------------------------------------------------------------

def verifier_adaptation():
    print("2) Le rapport s'adapte au contenu (aucun nom de colonne codé en dur)")
    attendus = {
        "ventes.csv": ({"mesure", "contributeur", "groupes", "tendance", "correlations", "anomalies", "qualite"},
                       "Chiffre d'affaires (€)"),
        "etudiants.csv": ({"mesure", "groupes", "correlations", "anomalies", "qualite"}, "Moyenne"),
        "ingenierie.xlsx": ({"mesure", "tendance", "correlations", "anomalies", "qualite"}, "Consommation (kWh)"),
    }
    for fichier, (cles, mesure) in attendus.items():
        rapport = analyser(preparer(RACINE / "data" / fichier), fichier)
        trouvees = {p["cle"] for p in rapport["points"] if not p["cle"].startswith("repartition:")}
        assert trouvees == cles, (fichier, trouvees)
        assert rapport["apercu"]["chiffres"]["mesure"] == mesure
        assert "tendance" not in trouvees or fichier != "etudiants.csv"
        print(f"   ✔ {fichier} : mesure principale « {mesure} », points : {', '.join(sorted(trouvees))}")

    # Renommer toutes les colonnes ne change rien aux chiffres : la logique ne dépend pas des noms
    df = preparer(RACINE / "data" / "ventes.csv")
    renomme = df.rename(columns={c: f"colonne {i}" for i, c in enumerate(df.columns)})
    a, b = analyser(df, "x"), analyser(renomme, "x")
    assert [p["cle"].split(":")[0] for p in a["points"]] == [p["cle"].split(":")[0] for p in b["points"]]
    assert all(proche(x, y) for x, y in zip(point(a, "contributeur")["chiffres"].values(),
                                           point(b, "contributeur")["chiffres"].values())
               if isinstance(x, (int, float)))
    print("   ✔ colonnes renommées « colonne 0, 1, 2... » : mêmes points, mêmes chiffres")


def verifier_cas_limites():
    print("3) Rapport lisible quel que soit le dataset (cas limites)")
    alea = np.random.default_rng(1)
    n = 50_000
    cas = {
        "aucune ligne": pd.DataFrame({"a": pd.Series(dtype=float), "b": pd.Series(dtype=str)}),
        "une seule ligne": pd.DataFrame({"x": [1.5], "y": ["A"]}),
        "seulement des identifiants": pd.DataFrame({"code": [f"ID{i}" for i in range(300)]}),
        "une colonne vide": pd.DataFrame({"vide": [np.nan] * 50, "n": range(50)}),
        "colonnes constantes": pd.DataFrame({"c": [3] * 40, "t": ["x"] * 40}),
        "seulement des dates": pd.DataFrame({"d": pd.date_range("2020-01-01", periods=100, freq="W")}),
        "nombres négatifs et noms spéciaux": pd.DataFrame({
            "Bénéfice ($) *net*": alea.normal(-50, 400, 200), "groupe_1": alea.choice(["a", "b", "c"], 200),
            "[x] taux %": alea.uniform(0, 100, 200)}),
        "noms très longs": pd.DataFrame({
            "Une colonne au nom vraiment très très long pour tester l'affichage des graphiques " + str(i):
                alea.normal(10, 2, 100) if i else alea.choice([f"catégorie numéro {k} au nom long" for k in range(15)], 100)
            for i in range(3)}),
        "500 catégories": pd.DataFrame({"cat": alea.choice([f"c{k}" for k in range(500)], 3000),
                                        "v": alea.exponential(100, 3000)}),
        "plusieurs années": pd.DataFrame({"date": pd.date_range("2015-01-01", periods=400, freq="W"),
                                          "ventes": alea.exponential(100, 400), "zone": alea.choice(["N", "S"], 400)}),
        "50 000 lignes": pd.DataFrame({"date": pd.Timestamp("2024-01-01") + pd.to_timedelta(alea.integers(0, 300, n), "D"),
                                       "montant": alea.exponential(200, n), "qte": alea.integers(1, 20, n),
                                       "canal": alea.choice(["web", "magasin", "tel"], n),
                                       "note": alea.normal(12, 3, n)}),
    }
    for nom, df in cas.items():
        debut = time.perf_counter()
        rapport = analyser(df, nom)
        html_ = exports.exporter_html(rapport)
        pdf = exports.exporter_pdf(rapport)
        pptx = exports.exporter_pptx(rapport)
        duree = time.perf_counter() - debut
        assert rapport["apercu"]["phrase"] and pdf.startswith(b"%PDF") and len(html_) > 1000
        assert len(Presentation(BytesIO(pptx)).slides) == len(rapport["points"]) + 3
        for p in rapport["points"]:
            assert p["phrase"] and p["resume"] and "nan" not in p["phrase"].lower(), (nom, p["phrase"])
        print(f"   ✔ {nom} : {len(rapport['points'])} point(s) "
              f"({', '.join(p['cle'].split(':')[0] for p in rapport['points']) or 'aperçu seul'}), "
              f"3 exports en {duree:.1f} s")
    assert point(analyser(cas["plusieurs années"], "x"), "tendance")["chiffres"]["periode"] == "année"
    assert point(analyser(cas["50 000 lignes"], "x"), "correlations") is None or \
        len(point(analyser(cas["50 000 lignes"], "x"), "correlations")["graphique"]["x"]) <= 1000
    print("   ✔ plus de 3 ans → tendance par année ; gros fichier → nuage limité à 1 000 points")


# ---------------------------------------------------------------------------
# 4) Reformulation par l'IA : jamais de chiffre inventé
# ---------------------------------------------------------------------------

class FausseIA:
    def __init__(self, transformer=None, erreur=None, reponse=None):
        self.transformer, self.erreur, self.reponse, self.envoye = transformer, erreur, reponse, None

    def __call__(self, messages):
        self.envoye = messages
        if self.erreur:
            raise self.erreur
        if self.reponse is not None:
            return self.reponse
        import json
        demande = json.loads(messages[-1]["content"])["phrases"]
        return {"message": "ok", "phrases": {d["cle"]: self.transformer(d) for d in demande}}


def verifier_reformulation():
    print("4) Reformulation par l'IA (fausse IA) : chiffres contrôlés")
    df = preparer(RACINE / "data" / "ventes.csv")
    rapport = analyser(df, "ventes.csv")

    # Ce qui est envoyé : seulement les titres et phrases, aucune ligne du fichier
    ia = FausseIA(lambda d: "En clair : " + d["phrase"])
    resultat = reformulation.reformuler(rapport, ia)
    envoye = ia.envoye[-1]["content"]
    assert not any(v in envoye for v in df["Date"].dt.strftime("%Y-%m-%d").unique()[:50])
    assert len(resultat["phrases"]) == len(rapport["points"]) + 1 and not resultat["refus"]
    nouveau = reformulation.appliquer(rapport, resultat["phrases"])
    assert all(p["phrase"].startswith("En clair") and p.get("reformule") for p in nouveau["points"])
    assert not any(p.get("reformule") for p in rapport["points"])  # l'original n'est pas modifié
    print(f"   ✔ reformulation fidèle : {len(resultat['phrases'])} phrases acceptées ; seules les phrases "
          f"({len(envoye) // 1000} ko) sont envoyées, aucune ligne du fichier")

    pieges = {
        "chiffre inventé": lambda d: d["phrase"] + " Cela représente 12 345 clients.",
        "chiffre modifié": lambda d: d["phrase"].replace(",", ".", 1).replace("1", "7"),
        "calcul en lettres": lambda d: d["phrase"] + " C'est deux fois plus que l'an dernier.",
        "« double »": lambda d: d["phrase"] + " Le total a doublé.",
        "phrase vide": lambda d: "",
        "phrase interminable": lambda d: d["phrase"] * 5,
    }
    for nom, piege in pieges.items():
        resultat = reformulation.reformuler(rapport, FausseIA(piege))
        refusees = len(rapport["points"]) + 1 - len(resultat["phrases"])
        assert refusees >= 1 and len(resultat["refus"]) == refusees, (nom, resultat["refus"][:2])
        print(f"   ✔ {nom} : {refusees} phrase(s) refusée(s), ex. {resultat['refus'][0][:110]}…")

    # Le nombre « 1 234,5 » et « 1234.5 » sont reconnus comme le même chiffre
    assert reformulation.nombres("total : 1 234,5 €") == reformulation.nombres("total de 1234.5") == {1234.5}
    assert reformulation.verifier_phrase("La moitié des valeurs", "Une bonne moitié des valeurs") is None
    assert reformulation.verifier_phrase("Le centre", "Au centre") is None  # « centre » n'est pas « cent »

    for erreur in [ErreurLLM("Impossible de joindre l'IA Groq : vérifie ta connexion internet.", "reseau"),
                   ErreurLLM("Limite d'utilisation gratuite de Groq atteinte : réessaie dans une minute.", "limite")]:
        resultat = reformulation.reformuler(rapport, FausseIA(erreur=erreur))
        assert resultat["phrases"] == {} and resultat["erreur"] == str(erreur)
    resultat = reformulation.reformuler(rapport, FausseIA(reponse={"message": "oups"}))
    assert resultat["phrases"] == {} and resultat["erreur"]
    print("   ✔ IA en panne (réseau, limite 429) ou réponse sans phrases : rapport des règles conservé")


# ---------------------------------------------------------------------------
# 5) Exports
# ---------------------------------------------------------------------------

def textes_pptx(contenu: bytes) -> list[str]:
    presentation = Presentation(BytesIO(contenu))
    return [" ".join(forme.text_frame.text for forme in diapo.shapes if forme.has_text_frame)
            for diapo in presentation.slides]


def verifier_exports():
    print("5) Exports HTML, PDF et PowerPoint")
    for fichier in FICHIERS:
        rapport = analyser(preparer(RACINE / "data" / fichier), fichier)
        nb_points = len(rapport["points"])

        page = exports.exporter_html(rapport)
        import html as module_html
        assert all(module_html.escape(p["phrase"]) in page for p in rapport["points"])
        assert page.count('class="plotly-graph-div"') == nb_points and "https://" not in page.split("<script>")[0]
        assert "Plotly" in page and "#FF2D95" in page

        pdf = exports.exporter_pdf(rapport)
        assert pdf.startswith(b"%PDF") and pdf.count(b"/Subtype /Image") == nb_points

        diapos = textes_pptx(exports.exporter_pptx(rapport))
        assert len(diapos) == nb_points + 3
        assert all(p["phrase"] in diapos[2 + i] and p["titre"] in diapos[2 + i] for i, p in enumerate(rapport["points"]))
        assert all(phrase in diapos[1] for phrase in rapport["en_bref"])
        images = sum(1 for d in Presentation(BytesIO(exports.exporter_pptx(rapport))).slides
                     for f in d.shapes if f.shape_type == 13)  # 13 = image
        assert images == nb_points
        print(f"   ✔ {fichier} : HTML ({len(page) // 1024} ko, {nb_points} graphiques interactifs, sans Internet), "
              f"PDF ({len(pdf) // 1024} ko, {nb_points} images), PowerPoint ({len(diapos)} diapositives, textes identiques)")

    # Reformulation signalée dans les exports
    rapport = analyser(preparer(RACINE / "data" / "etudiants.csv"), "etudiants.csv")
    reformule = reformulation.appliquer(rapport, {"qualite": "Qualité : " + point(rapport, "qualite")["phrase"]})
    assert "reformulé par l'IA" in exports.exporter_html(reformule) and "reformulées par l'IA" in exports.methode(reformule)
    assert any("reformulée par l'IA" in t for t in textes_pptx(exports.exporter_pptx(reformule)))
    assert "IA" not in exports.methode(rapport)
    print("   ✔ phrase reformulée : signalée dans le HTML, le PDF, le PowerPoint et la note de méthode")

    # Les deux moteurs de dessin acceptent tous les types de graphiques
    for p in rapport["points"]:
        figure_plotly(p["graphique"])
        assert image_png(p["graphique"]).startswith(b"\x89PNG")


# ---------------------------------------------------------------------------
# 6) Page Streamlit
# ---------------------------------------------------------------------------

def verifier_page():
    print("6) Page « Data Story »")
    for fichier in FICHIERS:
        df = preparer(RACINE / "data" / fichier)
        app = lancer_app(df, fichier)
        app.switch_page("vues/data_story.py").run()
        assert not app.exception, app.exception
        rapport = analyser(df, fichier)
        titres = [s.value for s in app.subheader]
        assert titres == ["En bref"] + [p["titre"] for p in rapport["points"]], titres
        assert len(app.get("plotly_chart")) == len(rapport["points"])
        assert {b.label for b in app.get("download_button")} == {"Rapport HTML", "Rapport PDF", "Présentation PowerPoint"}
        assert any("mode sans IA" in c.value for c in app.caption)
        print(f"   ✔ {fichier} : {len(rapport['points'])} points affichés avec leur graphique, 3 boutons d'export, mode sans IA")

    # Avec une fausse IA : bouton, phrases reformulées, refus affichés, retour aux règles possible
    df = preparer(RACINE / "data" / "ventes.csv")
    app = lancer_app(df, "ventes.csv")
    app.session_state["llm_de_test"] = FausseIA(
        lambda d: d["phrase"] + (" Soit 999 de plus." if d["cle"] == "tendance" else ""))
    app.switch_page("vues/data_story.py").run()
    widget(app.button, "Reformuler avec l'IA").click().run()
    assert not app.exception
    badges = [c for c in app.caption if "reformulée par l'IA" in c.value]
    refus = [c for c in app.caption if "chiffre(s) absent(s)" in c.value]
    assert len(refus) == 1 and len(badges) == len(analyser(df, "x")["points"]) - 1
    bascule = next(t for t in app.toggle if t.label.startswith("Utiliser les"))
    bascule.set_value(False).run()
    assert not [c for c in app.caption if "reformulée par l'IA" in c.value]
    print(f"   ✔ fausse IA : {len(badges)} phrases reformulées affichées, 1 refusée (chiffre inventé « 999 ») ; "
          "l'interrupteur revient au texte des règles")

    app = lancer_app(df, "ventes.csv")
    app.session_state["llm_de_test"] = FausseIA(erreur=ErreurLLM("Impossible de joindre l'IA Groq.", "reseau"))
    app.switch_page("vues/data_story.py").run()
    widget(app.button, "Reformuler avec l'IA").click().run()
    assert not app.exception and any("Impossible de joindre" in w.value for w in app.warning)
    assert len(app.get("plotly_chart")) == len(analyser(df, "x")["points"])
    print("   ✔ IA hors ligne : avertissement clair, rapport complet affiché quand même")


if __name__ == "__main__":
    verifier_chiffres()
    verifier_adaptation()
    verifier_cas_limites()
    verifier_reformulation()
    verifier_exports()
    verifier_page()
    print("\nToutes les vérifications de la Data Story sont passées ✅")
