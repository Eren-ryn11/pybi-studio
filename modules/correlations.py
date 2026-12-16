"""
Corrélations : la force du lien entre chaque paire de colonnes, avec une mesure adaptée au type de la paire.
Ce module ne dépend PAS de Streamlit.

Trois mesures, toutes ramenées entre 0 (aucun lien) et 1 (lien parfait) — la « force du lien » :
- nombre / nombre       : corrélation de Pearson r (lien en ligne droite), ou de Spearman (calculée sur les
                          rangs : capte aussi une relation qui monte toujours sans être droite).
                          Force = |r| ; le signe (+ : montent ensemble, − : l'une monte quand l'autre baisse) est gardé.
- catégorie / nombre    : rapport de corrélation η (êta) = racine de (variation ENTRE les groupes / variation totale).
                          η = 0 : toutes les catégories ont la même moyenne ; η = 1 : la catégorie fixe le nombre.
- catégorie / catégorie : V de Cramér, tiré du khi-deux du tableau croisé. V = 0 : les deux colonnes sont
                          indépendantes ; V = 1 : l'une donne l'autre.

Chaque paire est calculée sur les lignes où les DEUX cellules sont remplies (calcul « par paire ») ;
le nombre de lignes utilisées est gardé.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from modules.theme import FOND_SECONDAIRE, ROSE_NEON, TEXTE
from modules.types_colonnes import role_colonne

MIN_LIGNES = 10            # en dessous, une corrélation ne veut rien dire
MIN_LIGNES_PAIRE = 5       # une paire calculée sur moins de lignes reste vide
MAX_COLONNES = 40          # au-delà, la matrice devient illisible
MAX_MODALITES = 30         # une catégorie avec plus de valeurs est un identifiant ou un texte libre : ignorée
                           # (le V de Cramér grossit artificiellement avec le nombre de catégories)
SEUIL_REDONDANCE = 0.85    # deux colonnes explicatives aussi liées sont redondantes
SEUIL_FUITE = 0.95         # une colonne aussi liée à la cible donne probablement la réponse
NIVEAUX = [(0.6, "fort"), (0.3, "moyen"), (0.1, "faible"), (0.0, "très faible")]
METHODES = {"pearson": "Pearson (lien en ligne droite)", "spearman": "Spearman (lien qui monte ou descend toujours)"}
MESURES = {
    "nombre / nombre": "corrélation de {methode} (|r|, avec son signe + ou −)",
    "catégorie / nombre": "rapport de corrélation η (êta)",
    "catégorie / catégorie": "V de Cramér",
}
COULEURS_NIVEAUX = {"fort": ROSE_NEON, "moyen": "#B388FF", "faible": "#00E5FF", "très faible": "#5A5A6A"}


class ErreurCorrelations(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


# ---------------------------------------------------------------------------
# 1) Les colonnes analysables
# ---------------------------------------------------------------------------

def genre(serie: pd.Series) -> str:
    """« nombre » ou « categorie » (texte, oui/non, booléen)."""
    return "nombre" if role_colonne(serie) == "nombre" else "categorie"


def raison_exclusion(serie: pd.Series) -> str | None:
    """Pourquoi une colonne n'entre pas dans l'analyse (ou None si elle y entre)."""
    remplies = serie.dropna()
    nb_valeurs = remplies.nunique()
    if role_colonne(serie) == "date":
        return "colonne de dates (ignorée : une date n'est ni un nombre ni une catégorie)"
    if nb_valeurs <= 1:
        return "colonne constante (une seule valeur : aucun lien possible)"
    if genre(serie) == "categorie":
        if nb_valeurs == len(remplies) and nb_valeurs > MIN_LIGNES:
            return "identifiant (une valeur différente par ligne)"
        if nb_valeurs > MAX_MODALITES:
            return f"identifiant ou texte libre ({nb_valeurs} valeurs différentes)"
    elif nb_valeurs == len(remplies) > MIN_LIGNES and (remplies == remplies.round()).all() \
            and (remplies.sort_values().diff().dropna() == 1).all():
        return "identifiant (numéros qui se suivent)"
    return None


def colonnes_analysables(df: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Renvoie (colonnes gardées, {colonne exclue: raison})."""
    gardees, exclues = [], {}
    for colonne in df.columns:
        raison = raison_exclusion(df[colonne])
        if raison:
            exclues[colonne] = raison
        else:
            gardees.append(colonne)
    return gardees, exclues


# ---------------------------------------------------------------------------
# 2) Les trois mesures
# ---------------------------------------------------------------------------

def correlation(x: pd.Series, y: pd.Series, methode: str = "pearson") -> float:
    """Pearson (ou Spearman = Pearson calculé sur les rangs). Entre −1 et 1."""
    if methode == "spearman":
        x, y = x.rank(), y.rank()
    x, y = x.astype(float), y.astype(float)
    ecart_x, ecart_y = x - x.mean(), y - y.mean()
    denominateur = np.sqrt((ecart_x ** 2).sum() * (ecart_y ** 2).sum())
    return float((ecart_x * ecart_y).sum() / denominateur) if denominateur else float("nan")


def eta(categories: pd.Series, valeurs: pd.Series) -> float:
    """Rapport de corrélation : racine de (variation entre les groupes / variation totale). Entre 0 et 1."""
    valeurs = valeurs.astype(float)
    moyenne = valeurs.mean()
    totale = ((valeurs - moyenne) ** 2).sum()
    if not totale:
        return float("nan")
    groupes = valeurs.groupby(categories.astype(str))
    entre = (groupes.count() * (groupes.mean() - moyenne) ** 2).sum()
    return float(np.sqrt(entre / totale))


def cramer(a: pd.Series, b: pd.Series) -> float:
    """V de Cramér : racine de (khi-deux / (nombre de lignes × (plus petite dimension − 1))). Entre 0 et 1."""
    observes = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(dtype=float)
    lignes, colonnes = observes.shape
    if min(lignes, colonnes) < 2:
        return float("nan")
    total = observes.sum()
    # Effectifs attendus si les deux colonnes étaient indépendantes : total de la ligne × total de la colonne / total
    attendus = observes.sum(axis=1, keepdims=True) * observes.sum(axis=0, keepdims=True) / total
    khi_deux = ((observes - attendus) ** 2 / attendus).sum()
    return float(min(1.0, np.sqrt(khi_deux / (total * (min(lignes, colonnes) - 1)))))


def mesurer(df: pd.DataFrame, a: str, b: str, genres: dict, methode: str) -> dict:
    """Le lien entre deux colonnes : {"force" (0 à 1), "valeur" (signée pour nombre / nombre), "mesure", "lignes"}."""
    paire = df[[a, b]].dropna()
    n = len(paire)
    if genres[a] == "nombre" and genres[b] == "nombre":
        nom = "Spearman" if methode == "spearman" else "Pearson"
        valeur = correlation(paire[a], paire[b], methode) if n >= MIN_LIGNES_PAIRE else float("nan")
        return {"force": abs(valeur), "valeur": valeur, "mesure": nom, "lignes": n}
    if genres[a] == "categorie" and genres[b] == "categorie":
        valeur = cramer(paire[a], paire[b]) if n >= MIN_LIGNES_PAIRE else float("nan")
        return {"force": valeur, "valeur": valeur, "mesure": "V de Cramér", "lignes": n}
    categorie, nombre = (a, b) if genres[a] == "categorie" else (b, a)
    valeur = eta(paire[categorie], paire[nombre]) if n >= MIN_LIGNES_PAIRE else float("nan")
    return {"force": valeur, "valeur": valeur, "mesure": "η (êta)", "lignes": n}


# ---------------------------------------------------------------------------
# 3) La matrice et ce qu'on en tire
# ---------------------------------------------------------------------------

def niveau(force: float) -> str:
    """Lecture des valeurs : 0,1 faible / 0,3 moyen / 0,6 fort."""
    if pd.isna(force):
        return "non calculable"
    return next(nom for seuil, nom in NIVEAUX if force >= seuil)


def analyser(df: pd.DataFrame, colonnes: list[str], cible: str | None = None, methode: str = "pearson") -> dict:
    """
    Calcule la matrice de toutes les paires. Renvoie :
    {"colonnes", "genres", "force", "valeur", "mesure", "lignes" (4 tableaux carrés), "methode", "cible",
     "mesures_utilisees": {type de paire: mesure}}.
    """
    if len(df) < MIN_LIGNES:
        raise ErreurCorrelations(f"Seulement {len(df)} ligne(s) : il en faut au moins {MIN_LIGNES} pour qu'une "
                                 "corrélation ait un sens.")
    colonnes = [c for c in dict.fromkeys(colonnes) if c in df.columns]
    if cible and cible not in colonnes:
        colonnes.append(cible)
    if len(colonnes) < 2:
        raise ErreurCorrelations("Choisis au moins deux colonnes à analyser.")
    if len(colonnes) > MAX_COLONNES:
        raise ErreurCorrelations(f"{len(colonnes)} colonnes : c'est trop pour une matrice lisible (maximum "
                                 f"{MAX_COLONNES}). Choisis les colonnes à garder.")
    genres = {c: genre(df[c]) for c in colonnes}
    tableaux = {nom: pd.DataFrame(np.nan, index=colonnes, columns=colonnes, dtype=float) for nom in ("force", "valeur")}
    mesure = pd.DataFrame("", index=colonnes, columns=colonnes)
    lignes = pd.DataFrame(0, index=colonnes, columns=colonnes)
    for i, a in enumerate(colonnes):
        tableaux["force"].loc[a, a], tableaux["valeur"].loc[a, a] = 1.0, 1.0
        mesure.loc[a, a], lignes.loc[a, a] = "—", int(df[a].notna().sum())
        for b in colonnes[i + 1:]:
            lien = mesurer(df, a, b, genres, methode)
            for x, y in ((a, b), (b, a)):
                tableaux["force"].loc[x, y], tableaux["valeur"].loc[x, y] = lien["force"], lien["valeur"]
                mesure.loc[x, y], lignes.loc[x, y] = lien["mesure"], lien["lignes"]
    types_presents = {types_paire(genres[a], genres[b]) for i, a in enumerate(colonnes) for b in colonnes[i + 1:]}
    mesures_utilisees = {t: MESURES[t].format(methode="Spearman" if methode == "spearman" else "Pearson")
                         for t in MESURES if t in types_presents}
    return {"colonnes": colonnes, "genres": genres, "force": tableaux["force"], "valeur": tableaux["valeur"],
            "mesure": mesure, "lignes": lignes, "methode": methode, "cible": cible,
            "mesures_utilisees": mesures_utilisees}


def types_paire(genre_a: str, genre_b: str) -> str:
    if genre_a == genre_b == "nombre":
        return "nombre / nombre"
    if genre_a == genre_b == "categorie":
        return "catégorie / catégorie"
    return "catégorie / nombre"


def lien_avec_cible(resultat: dict) -> pd.DataFrame:
    """Classement des colonnes par force du lien avec la cible (de la plus liée à la moins liée)."""
    cible = resultat["cible"]
    lignes = []
    for colonne in resultat["colonnes"]:
        if colonne == cible:
            continue
        force = resultat["force"].loc[colonne, cible]
        valeur = resultat["valeur"].loc[colonne, cible]
        signe = "" if resultat["mesure"].loc[colonne, cible] not in ("Pearson", "Spearman") or pd.isna(valeur) \
            else ("+" if valeur >= 0 else "−")
        lignes.append({"Variable": colonne, "Force du lien": force, "Signe": signe, "Niveau": niveau(force),
                       "Mesure": resultat["mesure"].loc[colonne, cible],
                       "Lignes utilisées": int(resultat["lignes"].loc[colonne, cible])})
    tableau = pd.DataFrame(lignes, columns=["Variable", "Force du lien", "Signe", "Niveau", "Mesure", "Lignes utilisées"])
    return tableau.sort_values("Force du lien", ascending=False, na_position="last").reset_index(drop=True)


def phrase_lien(ligne: dict, cible: str) -> str:
    """Une phrase en français simple pour une variable liée à la cible."""
    force = f"{ligne['Force du lien']:.2f}".replace(".", ",")
    debut = f"« {ligne['Variable']} » a un lien **{ligne['Niveau']}** avec « {cible} » ({ligne['Mesure']} = {force})"
    if ligne["Signe"] == "+":
        return debut + f" : quand « {ligne['Variable']} » augmente, « {cible} » a tendance à augmenter aussi."
    if ligne["Signe"] == "−":
        return debut + f" : quand « {ligne['Variable']} » augmente, « {cible} » a tendance à diminuer."
    if ligne["Mesure"] == "η (êta)":
        return debut + " : les groupes ont des valeurs moyennes nettement différentes." \
            if ligne["Force du lien"] >= 0.3 else debut + " : les groupes ont des valeurs moyennes assez proches."
    return debut + " : connaître l'une renseigne sur l'autre." if ligne["Force du lien"] >= 0.3 \
        else debut + " : les deux colonnes sont presque indépendantes."


def paires_redondantes(resultat: dict) -> list[dict]:
    """Paires de colonnes explicatives (hors cible) liées à ≥ 0,85 : le modèle n'apprend rien de plus des deux."""
    colonnes = [c for c in resultat["colonnes"] if c != resultat["cible"]]
    paires = []
    for i, a in enumerate(colonnes):
        for b in colonnes[i + 1:]:
            force = resultat["force"].loc[a, b]
            if not pd.isna(force) and force >= SEUIL_REDONDANCE:
                paires.append({"a": a, "b": b, "force": float(force), "mesure": resultat["mesure"].loc[a, b]})
    return sorted(paires, key=lambda p: -p["force"])


def fuites(resultat: dict) -> list[dict]:
    """Colonnes liées à la cible à plus de 0,95 : elles donnent probablement la réponse (fuite de données)."""
    if not resultat["cible"]:
        return []
    classement = lien_avec_cible(resultat)
    return [{"colonne": l["Variable"], "force": float(l["Force du lien"]), "mesure": l["Mesure"]}
            for l in classement.to_dict("records") if not pd.isna(l["Force du lien"]) and l["Force du lien"] > SEUIL_FUITE]


def variables_pour_ml(resultat: dict, maximum: int = 10) -> list[str]:
    """Les variables les plus liées à la cible (au moins un lien faible), sans les fuites : pour le Machine Learning."""
    a_ecarter = {f["colonne"] for f in fuites(resultat)}
    classement = lien_avec_cible(resultat)
    garder = classement[(classement["Force du lien"] >= 0.1) & ~classement["Variable"].isin(a_ecarter)]
    return garder["Variable"].head(maximum).tolist()


def tableau_paires(resultat: dict) -> pd.DataFrame:
    """Une ligne par paire (pour le téléchargement CSV)."""
    colonnes = resultat["colonnes"]
    lignes = []
    for i, a in enumerate(colonnes):
        for b in colonnes[i + 1:]:
            force = resultat["force"].loc[a, b]
            lignes.append({"Colonne A": a, "Colonne B": b, "Mesure": resultat["mesure"].loc[a, b],
                           "Force du lien (0 à 1)": round(float(force), 4) if not pd.isna(force) else None,
                           "Valeur (signée si nombre / nombre)": round(float(resultat["valeur"].loc[a, b]), 4)
                           if not pd.isna(resultat["valeur"].loc[a, b]) else None,
                           "Niveau": niveau(force), "Lignes utilisées": int(resultat["lignes"].loc[a, b])})
    return pd.DataFrame(lignes).sort_values("Force du lien (0 à 1)", ascending=False, na_position="last")


# ---------------------------------------------------------------------------
# 4) Les graphiques (Plotly, thème sombre / rose néon)
# ---------------------------------------------------------------------------

def figure_matrice(resultat: dict, masquer_haut: bool = False) -> go.Figure:
    """Heatmap de la force du lien ; le survol donne la mesure, la valeur signée et le nombre de lignes."""
    colonnes = resultat["colonnes"]
    force = resultat["force"].to_numpy(copy=True)
    if masquer_haut:   # la matrice est symétrique : la moitié du haut répète celle du bas
        force[np.triu_indices(len(colonnes), k=1)] = np.nan
    valeurs = resultat["valeur"].to_numpy()
    survol = [[f"{colonnes[i]} × {colonnes[j]}<br>{resultat['mesure'].iat[i, j]} : "
               f"{'—' if np.isnan(valeurs[i, j]) else f'{valeurs[i, j]:+.2f}' if resultat['mesure'].iat[i, j] in ('Pearson', 'Spearman') else f'{valeurs[i, j]:.2f}'}"
               f"<br>Force du lien : {niveau(resultat['force'].iat[i, j])}<br>{resultat['lignes'].iat[i, j]} ligne(s) utilisée(s)"
               for j in range(len(colonnes))] for i in range(len(colonnes))]
    figure = go.Figure(go.Heatmap(
        z=force, x=colonnes, y=colonnes, zmin=0, zmax=1, customdata=survol, hovertemplate="%{customdata}<extra></extra>",
        colorscale=[[0, FOND_SECONDAIRE], [0.3, "#5A2D82"], [0.6, "#B0247A"], [1, ROSE_NEON]],
        colorbar=dict(title="Force"), xgap=1, ygap=1,
        text=np.where(np.isnan(force), "", np.round(force, 2).astype(str)) if len(colonnes) <= 15 else None,
        texttemplate="%{text}" if len(colonnes) <= 15 else None))
    figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color=TEXTE), height=max(420, 26 * len(colonnes) + 160),
                         margin=dict(l=10, r=10, t=40, b=10), title="Force du lien entre les colonnes (0 à 1)")
    figure.update_yaxes(autorange="reversed")
    return figure


def figure_cible(classement: pd.DataFrame, cible: str) -> go.Figure:
    """Barres horizontales : force du lien avec la cible, colorées par niveau (fort / moyen / faible)."""
    donnees = classement.dropna(subset=["Force du lien"]).iloc[::-1]   # la plus liée en haut
    figure = go.Figure(go.Bar(
        x=donnees["Force du lien"], y=donnees["Variable"], orientation="h",
        marker=dict(color=[COULEURS_NIVEAUX[n] for n in donnees["Niveau"]]),
        customdata=donnees[["Niveau", "Mesure", "Signe", "Lignes utilisées"]].to_numpy(),
        text=[f"{v:.2f}{(' ' + s) if s else ''}".replace(".", ",") for v, s in zip(donnees["Force du lien"], donnees["Signe"])],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Force : %{x:.2f} (%{customdata[0]})<br>%{customdata[1]} %{customdata[2]}"
                      "<br>%{customdata[3]} ligne(s)<extra></extra>"))
    figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color=TEXTE), height=max(300, 30 * len(donnees) + 120),
                         margin=dict(l=10, r=40, t=40, b=10), title=f"Force du lien avec « {cible} »",
                         xaxis=dict(range=[0, 1.1], title="Force du lien (0 à 1)", gridcolor="rgba(255,255,255,0.08)"))
    for seuil in (0.1, 0.3, 0.6):
        figure.add_vline(x=seuil, line=dict(color="rgba(255,255,255,0.25)", dash="dot"))
    return figure
