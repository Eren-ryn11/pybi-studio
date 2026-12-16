"""
Les points clés d'un dataset. Chaque point est un dictionnaire :

    {"cle": "tendance", "titre": "...", "phrase": "...", "resume": "...",
     "chiffres": {...}, "graphique": {...}}

- Les chiffres sont TOUS calculés ici, par pandas / numpy.
- La phrase est écrite par des règles Python à partir de ces chiffres (pas d'IA).
- Le graphique est décrit par un petit dictionnaire (voir figures.py) : la même description
  sert à l'écran, au HTML, au PDF et au PowerPoint.

Aucun nom de colonne n'est écrit dans ce fichier : le rôle de chaque colonne
(nombre, catégorie, date, montant...) est déduit de son contenu.
"""

import numpy as np
import pandas as pd

from modules.qualite import bornes_iqr, calculer_score, detecter_problemes, format_nombre, masque_aberrantes
from modules.types_colonnes import role_colonne


MAX_MODALITES = 20            # au-delà, un texte n'est pas une catégorie à répartir (identifiant, texte libre)
MAX_BARRES = 10               # barres affichées ; les autres catégories sont regroupées dans « Autres »
SEUIL_MONTANT = 0.8           # écart-type ≥ 0,8 × moyenne : valeurs très dispersées (ventes, montants...)
SEUIL_CORRELATION = 0.5       # |r| à partir duquel un lien est signalé
SEUIL_ECART_GROUPES = 0.5     # écart entre groupes signalé s'il dépasse un demi écart-type
MIN_LIGNES_GROUPE = 5         # un groupe plus petit n'est pas comparé (moyenne trop fragile)
SEUIL_TENDANCE = 10           # variation (en %) en dessous de laquelle on parle de stabilité
MAX_POINTS_NUAGE = 1000       # nuage de points : échantillon (lisibilité et poids des exports)
NB_INTERVALLES = 20           # histogrammes
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


# ---------------------------------------------------------------------------
# Petits outils
# ---------------------------------------------------------------------------

def nb(valeur, decimales: int = 1) -> str:
    """Nombre lisible à la française : 1234.56 -> « 1 234,6 »."""
    return format_nombre(round(float(valeur), decimales))


def pct(partie, total) -> float:
    return 100 * partie / total if total else 0.0


def court(texte, longueur: int = 30) -> str:
    """Raccourcit une étiquette trop longue pour un graphique."""
    texte = str(texte)
    return texte if len(texte) <= longueur else texte[:longueur - 1] + "…"


def barres_triees(serie: pd.Series, format_texte) -> dict:
    """Graphique en barres (du plus grand au plus petit), au-delà de MAX_BARRES : « Autres »."""
    serie = serie.sort_values(ascending=False)
    if len(serie) > MAX_BARRES:
        serie = pd.concat([serie.iloc[:MAX_BARRES - 1], pd.Series({"Autres": serie.iloc[MAX_BARRES - 1:].sum()})])
    return {"type": "barres", "etiquettes": [court(e) for e in serie.index],
            "valeurs": [float(v) for v in serie.values], "textes": [format_texte(v) for v in serie.values]}


# ---------------------------------------------------------------------------
# Rôle des colonnes (déduit du contenu)
# ---------------------------------------------------------------------------

def colonnes_nombres(df: pd.DataFrame) -> list[str]:
    """Nombres utiles : au moins 3 valeurs différentes (pas un oui/non codé 0/1), pas un numéro de ligne."""
    colonnes = []
    for colonne in df.columns:
        serie = df[colonne].dropna()
        if role_colonne(df[colonne]) != "nombre" or serie.nunique() < 3:
            continue
        numero_de_ligne = (pd.api.types.is_integer_dtype(serie) and serie.is_unique and serie.is_monotonic_increasing
                           and len(serie) > 20)
        if not numero_de_ligne:
            colonnes.append(colonne)
    return colonnes


def colonnes_categories(df: pd.DataFrame) -> list[str]:
    """Catégories : texte (ou nombre à 2 valeurs, ex. 0/1) avec 2 à MAX_MODALITES valeurs différentes."""
    colonnes = []
    for colonne in df.columns:
        nb_valeurs = df[colonne].nunique()
        role = role_colonne(df[colonne])
        if (role == "categorie" and 2 <= nb_valeurs <= MAX_MODALITES) or (role == "nombre" and nb_valeurs == 2):
            colonnes.append(colonne)
    return colonnes


def colonnes_dates(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if role_colonne(df[c]) == "date" and df[c].nunique() >= 2]


def est_montant(serie: pd.Series, colonne: str) -> bool:
    """
    Un « montant » (chiffre d'affaires, quantité vendue...) peut s'additionner : valeurs positives
    et très dispersées. Un âge, une note ou une température, peu dispersés, ne s'additionnent pas.
    Un pourcentage (signe % dans le nom) ne s'additionne jamais.
    """
    serie = serie.dropna()
    if serie.empty or (serie < 0).any() or "%" in colonne or serie.mean() == 0:
        return False
    return serie.std() / serie.mean() >= SEUIL_MONTANT


def mesure_principale(df: pd.DataFrame, nombres: list[str]) -> tuple[str | None, bool, str]:
    """
    La colonne au cœur du rapport : (colonne, est-ce un montant ?, raison).
    1. le montant le plus dispersé, s'il y en a un (on peut parler de total, de contributeur) ;
    2. sinon, la dernière colonne numérique (souvent le résultat : moyenne, consommation...).
    """
    montants = [c for c in nombres if est_montant(df[c], c)]
    if montants:
        colonne = max(montants, key=lambda c: df[c].std() / df[c].mean())
        return colonne, True, "valeurs positives très dispersées, qui s'additionnent comme un montant"
    if nombres:
        return nombres[-1], False, "dernière colonne numérique du fichier, souvent le résultat mesuré"
    return None, False, ""


# ---------------------------------------------------------------------------
# Les points clés
# ---------------------------------------------------------------------------

def point_mesure(df: pd.DataFrame, colonne: str, montant: bool) -> dict:
    serie = df[colonne].dropna().astype(float)
    q1, mediane, q3 = serie.quantile([0.25, 0.5, 0.75])
    chiffres = {"min": serie.min(), "q1": q1, "mediane": mediane, "q3": q3, "max": serie.max(),
                "moyenne": serie.mean(), "total": serie.sum() if montant else None}
    phrase = (f"« {colonne} » va de {nb(chiffres['min'])} à {nb(chiffres['max'])}. La moitié des valeurs se situe "
              f"entre {nb(q1)} et {nb(q3)}, autour d'une médiane de {nb(mediane)} (moyenne : {nb(chiffres['moyenne'])}).")
    if mediane > 0 and chiffres["moyenne"] > 1.2 * mediane:
        phrase += " La moyenne dépasse nettement la médiane : quelques très grandes valeurs la tirent vers le haut."
    if montant:
        phrase += f" Total : {nb(chiffres['total'])}."

    effectifs, bords = np.histogram(serie, bins=min(NB_INTERVALLES, serie.nunique()))
    return {
        "cle": "mesure", "titre": f"Répartition de « {colonne} »", "phrase": phrase, "chiffres": chiffres,
        "resume": f"« {colonne} » : médiane {nb(mediane)}, la moitié des valeurs entre {nb(q1)} et {nb(q3)}.",
        "graphique": {"type": "histogramme", "bords": bords.tolist(), "effectifs": effectifs.tolist(),
                      "titre_x": colonne, "verticales": [[float(mediane), "médiane"]]},
    }


def point_repartition(df: pd.DataFrame, colonne: str) -> dict:
    serie = df[colonne].dropna().astype(str)
    effectifs = serie.value_counts()
    total, nb_vides = len(serie), int(df[colonne].isna().sum())
    premiere, part = effectifs.index[0], pct(effectifs.iloc[0], total)
    chiffres = {"nb_valeurs": len(effectifs), "premiere": premiere, "effectif": int(effectifs.iloc[0]),
                "total": total, "part": part, "vides": nb_vides}

    phrase = (f"« {colonne} » prend {len(effectifs)} valeurs différentes. La plus fréquente est « {premiere} », "
              f"avec {nb(part)} % des lignes ({effectifs.iloc[0]} sur {total})")
    if len(effectifs) >= 3:
        phrase += f", devant « {effectifs.index[1]} » ({nb(pct(effectifs.iloc[1], total))} %)"
    phrase += "."
    if part >= 60:
        phrase += " Cette valeur domine à elle seule."
    elif effectifs.iloc[0] <= 1.5 * effectifs.iloc[-1]:
        phrase += " La répartition est plutôt équilibrée."
    if nb_vides:
        phrase += f" {nb_vides} cellule(s) vide(s) ne sont pas comptées."

    graphique = barres_triees(effectifs, lambda v: f"{nb(pct(v, total))} %")
    graphique["titre_x"] = "Nombre de lignes"
    return {"cle": f"repartition:{colonne}", "titre": f"Qui compose « {colonne} » ?", "phrase": phrase,
            "chiffres": chiffres, "graphique": graphique,
            "resume": f"« {premiere} » est la valeur la plus fréquente de « {colonne} » ({nb(part)} % des lignes)."}


def point_contributeur(df: pd.DataFrame, mesure: str, categories: list[str]) -> dict | None:
    """Le groupe qui pèse le plus dans le total du montant (choisi là où il dépasse le plus une part égale)."""
    meilleur = None
    for colonne in categories:
        sommes = df.groupby(df[colonne].astype("string"), dropna=True)[mesure].sum()
        if len(sommes) < 2 or sommes.sum() <= 0:
            continue
        part = pct(sommes.max(), sommes.sum())
        exces = part - 100 / len(sommes)
        if meilleur is None or exces > meilleur[0]:
            meilleur = (exces, colonne, sommes)
    if meilleur is None:
        return None

    _, colonne, sommes = meilleur
    sommes = sommes.sort_values(ascending=False)
    total, premier = sommes.sum(), sommes.index[0]
    chiffres = {"colonne": colonne, "premier": premier, "somme": sommes.iloc[0], "total": total,
                "part": pct(sommes.iloc[0], total), "part_top3": pct(sommes.iloc[:3].sum(), total)}
    phrase = (f"« {premier} » est le plus grand contributeur au total de « {mesure} » (selon « {colonne} ») : "
              f"{nb(chiffres['somme'])} sur {nb(total)}, soit {nb(chiffres['part'])} %.")
    if len(sommes) > 3:
        phrase += f" Les 3 premiers groupes réunissent {nb(chiffres['part_top3'])} % du total."
    if df[colonne].isna().any():
        phrase += f" Les lignes où « {colonne} » est vide ne sont pas comptées."

    graphique = barres_triees(sommes, lambda v: f"{nb(pct(v, total))} %")
    graphique["titre_x"] = f"Total de « {court(mesure)} »"
    return {"cle": "contributeur", "titre": "Le plus grand contributeur", "phrase": phrase, "chiffres": chiffres,
            "graphique": graphique,
            "resume": f"« {premier} » apporte {nb(chiffres['part'])} % du total de « {mesure} »."}


def point_groupes(df: pd.DataFrame, mesure: str, categories: list[str]) -> dict | None:
    """La catégorie qui fait le plus varier la moyenne de la mesure (s'il y a un vrai écart)."""
    ecart_type = df[mesure].std()
    meilleur = None
    for colonne in categories:
        groupes = df.groupby(df[colonne].astype("string"), dropna=True)[mesure].agg(["mean", "count"])
        groupes = groupes[groupes["count"] >= MIN_LIGNES_GROUPE].dropna()
        if len(groupes) < 2 or not ecart_type:
            continue
        ecart = (groupes["mean"].max() - groupes["mean"].min()) / ecart_type
        if meilleur is None or ecart > meilleur[0]:
            meilleur = (ecart, colonne, groupes["mean"])
    if meilleur is None or meilleur[0] < SEUIL_ECART_GROUPES:
        return None

    ecart, colonne, moyennes = meilleur
    haut, bas = moyennes.idxmax(), moyennes.idxmin()
    chiffres = {"colonne": colonne, "haut": haut, "moyenne_haut": moyennes.max(), "bas": bas,
                "moyenne_bas": moyennes.min(), "ecart_en_ecarts_types": ecart}
    phrase = (f"« {mesure} » change nettement selon « {colonne} » : en moyenne {nb(moyennes.max(), 2)} pour "
              f"« {haut} », contre {nb(moyennes.min(), 2)} pour « {bas} »")
    if moyennes.min() > 0:
        chiffres["rapport"] = moyennes.max() / moyennes.min()
        chiffres["hausse_pct"] = pct(moyennes.max() - moyennes.min(), moyennes.min())
        # « 46,8 fois plus » se lit mieux que « 4 578,5 % de plus »
        phrase += (f" ({nb(chiffres['rapport'])} fois plus)" if chiffres["rapport"] >= 2
                   else f" ({nb(chiffres['hausse_pct'])} % de plus)")
    phrase += f". Seuls les groupes d'au moins {MIN_LIGNES_GROUPE} lignes sont comparés."

    graphique = barres_triees(moyennes, lambda v: nb(v, 2))
    graphique["titre_x"] = f"Moyenne de « {court(mesure)} »"
    return {"cle": "groupes", "titre": f"« {court(mesure)} » selon « {court(colonne)} »", "phrase": phrase,
            "chiffres": chiffres, "graphique": graphique,
            "resume": f"Selon « {colonne} », « {mesure} » est en moyenne le plus haut pour « {haut} », "
                      f"le plus bas pour « {bas} »."}


def nom_periode(periode: pd.Period, code: str) -> str:
    if code == "M":
        return f"{MOIS[periode.month - 1]} {periode.year}"
    if code == "D":
        return periode.strftime("%d/%m/%Y")
    return str(periode.year)


def point_tendance(df: pd.DataFrame, colonne_date: str, mesure: str | None, montant: bool) -> dict | None:
    """Évolution par jour, mois ou année (selon la durée couverte), avec une droite de tendance."""
    dates = df[colonne_date].dropna()
    duree = (dates.max() - dates.min()).days
    code, mot = ("D", "jour") if duree <= 62 else ("M", "mois") if duree <= 1100 else ("Y", "année")

    donnees = df.dropna(subset=[colonne_date])
    periodes = donnees[colonne_date].dt.to_period(code)
    toutes = pd.period_range(periodes.min(), periodes.max(), freq=code)  # les périodes vides comptent aussi
    if mesure is None:
        valeurs, libelle = periodes.value_counts().reindex(toutes, fill_value=0), "le nombre de lignes"
    elif montant:
        valeurs = donnees[mesure].groupby(periodes).sum().reindex(toutes, fill_value=0)
        libelle = f"le total de « {mesure} »"
    else:
        valeurs = donnees[mesure].groupby(periodes).mean().reindex(toutes).dropna()
        libelle = f"la moyenne de « {mesure} »"
    if len(valeurs) < 3:
        return None

    # Droite de tendance (moindres carrés) : plus robuste que comparer la première et la dernière période
    x = np.arange(len(valeurs))
    pente, origine = np.polyfit(x, valeurs.values.astype(float), 1)
    debut, fin = origine, origine + pente * (len(valeurs) - 1)
    variation = pct(fin - debut, abs(debut)) if debut else 0.0
    sens = "plutôt stable" if abs(variation) < SEUIL_TENDANCE else "en hausse" if variation > 0 else "en baisse"
    pic, creux = valeurs.idxmax(), valeurs.idxmin()
    noms = [nom_periode(p, code) for p in valeurs.index]

    chiffres = {"periode": mot, "nb_periodes": len(valeurs), "debut_tendance": debut, "fin_tendance": fin,
                "variation_pct": variation, "pic": nom_periode(pic, code), "valeur_pic": valeurs.max(),
                "creux": nom_periode(creux, code), "valeur_creux": valeurs.min(), "valeurs": valeurs.tolist()}
    phrase = (f"Par {mot}, {libelle} est {sens} entre {noms[0]} et {noms[-1]} : la droite de tendance passe de "
              f"{nb(debut)} à {nb(fin)} ({'+' if variation > 0 else ''}{nb(variation)} %). Le plus haut est atteint "
              f"en {chiffres['pic']} ({nb(valeurs.max())}), le plus bas en {chiffres['creux']} ({nb(valeurs.min())}).")
    return {"cle": "tendance", "titre": f"Évolution par {mot}", "phrase": phrase, "chiffres": chiffres,
            "resume": f"Par {mot}, {libelle} est {sens} ({'+' if variation > 0 else ''}{nb(variation)} % selon la tendance).",
            "graphique": {"type": "lignes", "etiquettes": noms, "valeurs": [float(v) for v in valeurs],
                          "tendance": [float(origine + pente * i) for i in x],
                          "titre_y": libelle[0].upper() + libelle[1:]}}


def point_correlations(df: pd.DataFrame, nombres: list[str]) -> dict | None:
    if len(nombres) < 2:
        return None
    matrice = df[nombres].corr()
    paires = []
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            r = matrice.loc[a, b]
            if pd.notna(r) and abs(r) >= SEUIL_CORRELATION:
                paires.append((a, b, float(r)))
    if not paires:
        return None
    paires.sort(key=lambda p: -abs(p[2]))
    a, b, r = paires[0]
    force = "très fort" if abs(r) >= 0.8 else "net"
    phrase = (f"Le lien le plus fort relie « {a} » et « {b} » (corrélation de {nb(r, 2)}, lien {force}) : quand l'une "
              f"augmente, l'autre a tendance à {'augmenter' if r > 0 else 'diminuer'}.")
    if len(paires) > 1:
        phrase += " Autres liens notables : " + " ; ".join(f"« {x} » et « {y} » ({nb(v, 2)})" for x, y, v in paires[1:3]) + "."
    phrase += " Une corrélation ne prouve pas que l'une est la cause de l'autre."

    nuage = df[[a, b]].dropna()
    if len(nuage) > MAX_POINTS_NUAGE:
        nuage = nuage.sample(MAX_POINTS_NUAGE, random_state=0)
    return {"cle": "correlations", "titre": "Liens entre colonnes", "phrase": phrase,
            "chiffres": {"paires": paires[:3]},
            "resume": f"« {a} » et « {b} » évoluent ensemble (corrélation de {nb(r, 2)}).",
            "graphique": {"type": "nuage", "x": nuage[a].astype(float).tolist(), "y": nuage[b].astype(float).tolist(),
                          "titre_x": a, "titre_y": b}}


def point_anomalies(df: pd.DataFrame, nombres: list[str]) -> dict | None:
    """Valeurs hors des bornes IQR (la même méthode que la page Qualité)."""
    comptes = {c: int(masque_aberrantes(df[c]).sum()) for c in nombres}
    comptes = {c: n for c, n in comptes.items() if n}
    if not comptes:
        return None
    colonne = max(comptes, key=comptes.get)
    bas, haut = bornes_iqr(df[colonne])
    hors = df.loc[masque_aberrantes(df[colonne]), colonne].astype(float)
    exemples = sorted({hors.min(), hors.max()})
    total = sum(comptes.values())
    chiffres = {"total": total, "nb_colonnes": len(comptes), "colonne": colonne, "nombre": comptes[colonne],
                "borne_basse": bas, "borne_haute": haut, "exemples": exemples}
    if hors.min() > haut:      # toutes trop grandes : inutile de citer une borne basse (parfois négative)
        ou = f"au-dessus de {nb(haut, 2)}"
    elif hors.max() < bas:
        ou = f"en dessous de {nb(bas, 2)}"
    else:
        ou = f"hors de l'intervalle [{nb(bas, 2)} ; {nb(haut, 2)}]"
    phrase = (f"{total} valeur(s) sortent des bornes habituelles (méthode IQR), dans {len(comptes)} colonne(s). "
              f"La plus touchée est « {colonne} » : {comptes[colonne]} valeur(s) {ou}, "
              f"par exemple {' et '.join(nb(v, 2) for v in exemples)}. "
              "Ce sont peut-être des erreurs de saisie, ou de vrais cas exceptionnels : à vérifier avant de conclure.")

    serie = df[colonne].dropna().astype(float)
    effectifs, bords = np.histogram(serie, bins=min(NB_INTERVALLES * 2, serie.nunique()))
    return {"cle": "anomalies", "titre": "Valeurs inhabituelles", "phrase": phrase, "chiffres": chiffres,
            "resume": f"{total} valeur(s) inhabituelle(s), surtout dans « {colonne} ».",
            "graphique": {"type": "histogramme", "bords": bords.tolist(), "effectifs": effectifs.tolist(),
                          "titre_x": colonne,
                          # une borne en dehors des données (ex. négative pour des montants) n'est pas tracée
                          "verticales": [[float(x), libelle] for x, libelle in [(bas, "borne basse"), (haut, "borne haute")]
                                         if serie.min() <= x <= serie.max()]}}


def point_qualite(df: pd.DataFrame) -> dict:
    problemes = detecter_problemes(df)
    score = calculer_score(df, problemes)
    chiffres = {"score": score["score"], "completude": score["completude"], "unicite": score["unicite"],
                "coherence": score["coherence"], "vides": score["nb_vides"], "doublons": score["nb_doublons"],
                "nb_problemes": len(problemes)}
    phrase = (f"Score de qualité : {score['score']}/100. {nb(score['completude'])} % des cellules sont remplies, "
              f"{score['nb_doublons']} ligne(s) en double, {len(problemes)} problème(s) détecté(s)")
    if problemes:
        phrase += " ; les principaux : " + ", ".join(
            f"{p['type'].lower()}" + (f" dans « {p['colonne']} »" if p["colonne"] else "") for p in problemes[:3])
    phrase += "."
    if score["score"] >= 90:
        phrase += " Les données sont propres : les constats ci-dessus reposent sur une base solide."
    elif score["score"] >= 70:
        phrase += " Quelques défauts restent : les constats sont utiles, mais à vérifier."
    else:
        phrase += " Prudence : beaucoup de défauts, les constats sont fragiles. Passe par la page Préparation."
    return {"cle": "qualite", "titre": "Qualité des données", "phrase": phrase, "chiffres": chiffres,
            "resume": f"Qualité des données : {score['score']}/100.",
            "graphique": {"type": "barres", "etiquettes": ["Complétude", "Unicité", "Cohérence"],
                          "valeurs": [score["completude"], score["unicite"], score["coherence"]],
                          "textes": [f"{nb(v)} %" for v in (score["completude"], score["unicite"], score["coherence"])],
                          "titre_x": "Note sur 100", "maximum": 100}}


# ---------------------------------------------------------------------------
# Le rapport complet
# ---------------------------------------------------------------------------

def apercu(df: pd.DataFrame, nom: str, mesure: str | None, raison: str, dates: list[str]) -> dict:
    roles = [role_colonne(df[c]) for c in df.columns]
    phrase = (f"Le fichier « {nom} » contient {len(df)} lignes et {df.shape[1]} colonnes : {roles.count('nombre')} "
              f"numérique(s), {roles.count('categorie')} texte(s) ou catégorie(s), {roles.count('date')} date(s).")
    if dates:
        debut, fin = df[dates[0]].min(), df[dates[0]].max()
        phrase += f" Les données couvrent la période du {debut:%d/%m/%Y} au {fin:%d/%m/%Y}."
    if mesure:
        phrase += f" Mesure principale retenue : « {mesure} » ({raison})."
    return {"cle": "apercu", "titre": "Aperçu", "phrase": phrase,
            "chiffres": {"lignes": len(df), "colonnes": df.shape[1], "mesure": mesure}}


def analyser(df: pd.DataFrame, nom: str = "données") -> dict:
    """Le rapport : {"titre", "apercu", "points": [...], "en_bref": [phrases courtes]}."""
    nombres, categories, dates = colonnes_nombres(df), colonnes_categories(df), colonnes_dates(df)
    mesure, montant, raison = mesure_principale(df, nombres)
    rapport = {"titre": f"Data Story — {nom}", "nom": nom, "apercu": apercu(df, nom, mesure, raison, dates),
               "points": [], "en_bref": []}
    if df.empty:
        rapport["apercu"]["phrase"] += " Il n'y a aucune ligne à analyser."
        return rapport

    points = []
    if mesure:
        points.append(point_mesure(df, mesure, montant))
    # Deux catégories au plus : celles qui ont le moins de valeurs différentes d'abord (plus lisibles)
    for colonne in sorted(categories, key=lambda c: df[c].nunique())[:2]:
        points.append(point_repartition(df, colonne))
    if mesure and montant:
        points.append(point_contributeur(df, mesure, categories))
    if mesure:
        points.append(point_groupes(df, mesure, [c for c in categories if c != mesure]))
    if dates:
        points.append(point_tendance(df, dates[0], mesure, montant))
    points.append(point_correlations(df, nombres))
    points.append(point_anomalies(df, nombres))
    points.append(point_qualite(df))

    rapport["points"] = [p for p in points if p is not None]
    # En bref : les constats les plus parlants d'abord (tendance, contributeur, groupes...), puis la qualité
    ordre = ["tendance", "contributeur", "groupes", "correlations", "anomalies", "mesure"]
    principaux = sorted((p for p in rapport["points"] if p["cle"] in ordre), key=lambda p: ordre.index(p["cle"]))
    rapport["en_bref"] = [p["resume"] for p in principaux[:4]] + [rapport["points"][-1]["resume"]]
    return rapport
