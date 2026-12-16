"""
Graphiques Plotly aux couleurs de PyBI Studio.

Ce module ne dépend PAS de Streamlit : chaque fonction renvoie une figure
Plotly, que l'interface affiche ensuite (st.plotly_chart) ou exporte en HTML.

Un graphique est décrit par un simple dictionnaire, par exemple :
    {"type": "barres", "x": "Région", "y": "Chiffre d'affaires (€)",
     "agregation": "somme", "couleur": None, "periode": None,
     "titre": "", "palette": "Néon", "tri": "decroissant", "top_n": 0,
     "orientation": "verticale", "etiquettes": False}
Cette définition suffit à recréer le graphique : on peut la sauvegarder
dans le dashboard, puis la réappliquer à d'autres données.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.theme import ROSE_NEON, TEXTE, TEXTE_DISCRET
from modules.types_colonnes import role_colonne


# ---------------------------------------------------------------------------
# Catalogue : types de graphiques et options
# ---------------------------------------------------------------------------

TYPES_GRAPHIQUES = {
    "barres": "Barres",
    "lignes": "Lignes",
    "nuage": "Nuage de points",
    "histogramme": "Histogramme",
    "boite": "Boîte à moustaches",
    "camembert": "Camembert",
    "chaleur": "Carte de chaleur des corrélations",
}

# Combinaisons de rôles (axe X, axe Y) acceptées par chaque type.
# None = pas de colonne Y (on compte alors les lignes).
COMPATIBILITES = {
    "barres": [("categorie", None), ("categorie", "nombre"), ("date", None), ("date", "nombre"),
               ("nombre", None), ("nombre", "nombre")],
    "lignes": [("date", None), ("date", "nombre"), ("nombre", None), ("nombre", "nombre")],
    "nuage": [("nombre", "nombre"), ("date", "nombre")],
    "histogramme": [("nombre", None), ("date", None)],
    "boite": [("categorie", "nombre"), ("nombre", None)],
    "camembert": [("categorie", None), ("categorie", "nombre")],
    # "chaleur" n'utilise pas X / Y : il prend toutes les colonnes de nombres.
}

# Quelles options proposer pour quel type
TYPES_AGREGES = {"barres", "lignes", "camembert"}       # une valeur par X : somme, moyenne...
TYPES_AVEC_COULEUR = {"barres", "lignes", "nuage", "histogramme", "boite"}
TYPES_AVEC_TRI = {"barres", "camembert"}
TYPES_AVEC_ORIENTATION = {"barres", "boite"}
TYPES_AVEC_ETIQUETTES = {"barres", "lignes", "histogramme", "camembert", "chaleur"}

AGREGATIONS = {"somme": "Somme", "moyenne": "Moyenne", "nombre": "Nombre",
               "min": "Minimum", "max": "Maximum", "mediane": "Médiane"}
FONCTIONS_PANDAS = {"somme": "sum", "moyenne": "mean", "nombre": "count",
                    "min": "min", "max": "max", "mediane": "median"}
PERIODES = {"jour": "Jour", "mois": "Mois", "annee": "Année"}
CODES_PERIODE = {"jour": "D", "mois": "M", "annee": "Y"}
TRIS = {"aucun": "Ordre naturel", "decroissant": "Du plus grand au plus petit", "croissant": "Du plus petit au plus grand"}

PALETTES = {
    "Néon": [ROSE_NEON, "#00E5FF", "#B388FF", "#FFD166", "#06D6A0", "#FF8A5B", "#4D96FF", "#F15BB5"],
    "Rose": [ROSE_NEON, "#FF6FB5", "#C2185B", "#FFA8D3", "#880E4F", "#FF4DA6", "#F8BBD0", "#AD1457"],
    "Océan": ["#00E5FF", "#0096C7", "#48CAE4", "#0077B6", "#90E0EF", "#023E8A", "#ADE8F4", "#03045E"],
    "Classique": px.colors.qualitative.Plotly,
}
# Corrélations : -1 en cyan, 0 sombre, +1 en rose
ECHELLE_CORRELATION = [[0, "#00E5FF"], [0.5, "#17171F"], [1, ROSE_NEON]]

# Limites de lisibilité
MAX_CATEGORIES = 30            # barres
MAX_PARTS_CAMEMBERT = 10
MAX_GROUPES_COULEUR = 20       # une colonne « couleur » au-delà devient illisible
MAX_COLONNES_CHALEUR = 20


class ErreurGraphique(Exception):
    """Erreur dont le message est destiné directement à l'utilisateur."""


def definition_par_defaut(**valeurs) -> dict:
    """Une définition complète, avec des valeurs par défaut pour tout ce qui n'est pas précisé."""
    definition = {"type": "barres", "x": None, "y": None, "agregation": "somme", "couleur": None,
                  "periode": None, "titre": "", "palette": "Néon", "tri": "aucun", "top_n": 0,
                  "orientation": "verticale", "etiquettes": False}
    definition.update(valeurs)
    return definition


# ---------------------------------------------------------------------------
# Quelles colonnes et quels graphiques proposer
# ---------------------------------------------------------------------------

def colonnes_par_role(df: pd.DataFrame, role: str) -> list[str]:
    return [c for c in df.columns if role_colonne(df[c]) == role]


def colonnes_groupe(df: pd.DataFrame) -> list[str]:
    """Colonnes utilisables comme « couleur / groupe » : pas de date, entre 2 et 20 valeurs différentes."""
    return [c for c in df.columns
            if role_colonne(df[c]) != "date" and 2 <= df[c].nunique() <= MAX_GROUPES_COULEUR]


def types_compatibles(df: pd.DataFrame, x: str, y: str | None) -> list[str]:
    """Types de graphiques possibles pour les colonnes choisies."""
    roles = (role_colonne(df[x]), role_colonne(df[y]) if y else None)
    types = [t for t, combinaisons in COMPATIBILITES.items() if roles in combinaisons]
    if len(colonnes_par_role(df, "nombre")) >= 2:
        types.append("chaleur")
    return types


def suggerer_graphique(df: pd.DataFrame, x: str, y: str | None) -> tuple[str, str]:
    """Propose le graphique le plus adapté, avec une phrase d'explication."""
    role_x = role_colonne(df[x])
    role_y = role_colonne(df[y]) if y else None
    nb_valeurs_x = df[x].nunique()

    if role_x == "date":
        if role_y == "nombre":
            return "lignes", f"« {x} » est une date : une courbe montre l'évolution de « {y} » dans le temps."
        return "lignes", f"« {x} » est une date : une courbe montre l'évolution du nombre de lignes dans le temps."
    if role_x == "nombre" and role_y == "nombre":
        return "nuage", (f"Deux colonnes de nombres : le nuage de points montre si « {y} » "
                         f"augmente (ou diminue) quand « {x} » augmente.")
    if role_x == "nombre":
        return "histogramme", f"Une colonne de nombres seule : l'histogramme montre comment ses valeurs se répartissent."
    # X est une catégorie
    if role_y == "nombre":
        return "barres", f"Comparer « {y} » entre les catégories de « {x} » : les barres sont le plus lisible."
    if nb_valeurs_x <= 5:
        return "camembert", f"« {x} » a seulement {nb_valeurs_x} catégories : le camembert montre la part de chacune."
    return "barres", f"Compter les lignes par catégorie de « {x} » : les barres sont le plus lisible."


def colonnes_utilisees(definition: dict) -> list[str]:
    """Colonnes dont le graphique a besoin (pour vérifier qu'elles existent), y compris celles des types avancés."""
    simples = [definition.get(cle) for cle in ("x", "y", "couleur", "z", "taille", "temps") if definition.get(cle)]
    return list(dict.fromkeys(simples + list(definition.get("colonnes") or [])))


def titre_automatique(definition: dict) -> str:
    """Titre construit à partir de la définition, ex. « Somme de CA par Région »."""
    type_g, x, y = definition["type"], definition.get("x"), definition.get("y")
    from modules import graphiques_avances   # importé ici (voir creer_figure)
    if type_g in graphiques_avances.TYPES_AVANCES:
        return graphiques_avances.titre_auto(graphiques_avances.definition_avancee(**definition))
    if type_g == "chaleur":
        return "Corrélations entre les colonnes numériques"
    if type_g == "nuage":
        return f"{y} selon {x}"
    if type_g == "histogramme":
        return f"Répartition de {x}"
    if type_g == "boite":
        return f"Distribution de {y} par {x}" if y else f"Distribution de {x}"
    periode = f" ({PERIODES[definition['periode']].lower()})" if definition.get("periode") else ""
    if y is None:
        return f"Nombre de lignes par {x}{periode}"
    return f"{AGREGATIONS[definition['agregation']]} de {y} par {x}{periode}"


# ---------------------------------------------------------------------------
# Préparation des données d'un graphique
# ---------------------------------------------------------------------------

def preparer_donnees(df: pd.DataFrame, definition: dict) -> tuple[pd.DataFrame, str, list[str]]:
    """
    Renvoie (données prêtes à tracer, nom de la colonne des valeurs, messages).
    Pour les barres, lignes et camemberts, les données sont agrégées :
    une ligne par valeur de X (et de couleur), avec la somme / moyenne / ...
    """
    type_g, x, y, couleur = definition["type"], definition.get("x"), definition.get("y"), definition.get("couleur")
    messages = []

    if y is not None and y == x:
        raise ErreurGraphique("Choisissez deux colonnes différentes pour X et Y.")
    if couleur is not None and couleur in (x, y):
        raise ErreurGraphique("La colonne « couleur » doit être différente des axes.")

    colonnes = colonnes_utilisees(definition)
    donnees = df[colonnes].dropna()
    if len(donnees) < len(df):
        messages.append(f"{len(df) - len(donnees)} ligne(s) avec des cellules vides ne sont pas représentées.")
    if couleur:
        donnees[couleur] = donnees[couleur].astype(str)  # couleurs distinctes, même pour 0 / 1

    # Dates regroupées par jour, mois ou année
    if definition.get("periode") and role_colonne(df[x]) == "date":
        donnees[x] = donnees[x].dt.to_period(CODES_PERIODE[definition["periode"]]).dt.to_timestamp()

    if type_g not in TYPES_AGREGES:
        return donnees, y or x, messages

    # Agrégation : une ligne par X (et par couleur)
    groupes = [x] + ([couleur] if couleur else [])
    if y is None:
        resultat = donnees.groupby(groupes).size().reset_index(name="Nombre de lignes")
        valeur = "Nombre de lignes"
    else:
        resultat = donnees.groupby(groupes)[y].agg(FONCTIONS_PANDAS[definition["agregation"]]).reset_index()
        valeur = y
    resultat[valeur] = resultat[valeur].round(2)

    # Tri, Top N et limite du nombre de catégories (pas pour les dates : ordre chronologique)
    if role_colonne(df[x]) != "date":
        totaux = resultat.groupby(x)[valeur].sum()
        limite = MAX_PARTS_CAMEMBERT if type_g == "camembert" else MAX_CATEGORIES
        top_n = definition.get("top_n") or 0
        if top_n > 0 or len(totaux) > limite:
            if not top_n:
                messages.append(f"Trop de catégories ({len(totaux)}) : seules les {limite} plus grandes sont "
                                "affichées. Utilisez « Top N » ou un filtre pour choisir.")
            gardees = totaux.sort_values(ascending=False).head(top_n or limite).index
            resultat = resultat[resultat[x].isin(gardees)]
    return resultat, valeur, messages


def ordre_categories(donnees: pd.DataFrame, x: str, valeur: str, tri: str) -> list:
    """Ordre des catégories sur l'axe X selon le tri choisi."""
    totaux = donnees.groupby(x)[valeur].sum()
    if tri == "croissant":
        return totaux.sort_values().index.tolist()
    if tri == "decroissant":
        return totaux.sort_values(ascending=False).index.tolist()
    return sorted(totaux.index.tolist(), key=str)


# ---------------------------------------------------------------------------
# Création de la figure
# ---------------------------------------------------------------------------

def creer_figure(df: pd.DataFrame, definition: dict, hauteur: int = 420) -> tuple[go.Figure | None, list[str]]:
    """
    Construit le graphique décrit par la définition.
    Renvoie (figure, messages). La figure vaut None si le graphique est
    impossible ; les messages expliquent alors pourquoi, en langage simple.
    """
    # Graphiques 3D et multi-variables : construits par modules/graphiques_avances.py
    # (importé ici, car ce module utilise lui-même appliquer_theme et les palettes définis plus bas)
    from modules import graphiques_avances
    if definition.get("type") in graphiques_avances.TYPES_AVANCES:
        absentes = [c for c in colonnes_utilisees(definition) if c not in df.columns]
        if absentes:
            return None, [f"Colonne « {c} » absente des données (supprimée ou renommée ?)." for c in absentes]
        if df.empty:
            return None, ["Aucune ligne ne correspond aux filtres : rien à afficher."]
        return graphiques_avances.creer(df, definition, hauteur)

    definition = definition_par_defaut(**definition)
    type_g = definition["type"]

    absentes = [c for c in colonnes_utilisees(definition) if c not in df.columns]
    if absentes:
        return None, [f"Colonne « {c} » absente des données (supprimée ou renommée ?)." for c in absentes]
    if df.empty:
        return None, ["Aucune ligne ne correspond aux filtres : rien à afficher."]

    try:
        if type_g == "chaleur":
            figure, messages = figure_chaleur(df, definition)
        else:
            figure, messages = figure_classique(df, definition)
    except ErreurGraphique as erreur:
        return None, [str(erreur)]

    if figure is None:
        return None, messages
    figure.update_layout(height=hauteur,
                         title=dict(text=definition["titre"] or titre_automatique(definition), font=dict(size=16)))
    return appliquer_theme(figure), messages


def figure_classique(df: pd.DataFrame, definition: dict) -> tuple[go.Figure | None, list[str]]:
    """Tous les graphiques sauf la carte de chaleur."""
    type_g, x, y, couleur = definition["type"], definition["x"], definition["y"], definition["couleur"]
    if not x:
        raise ErreurGraphique("Choisissez une colonne pour l'axe X.")
    roles = (role_colonne(df[x]), role_colonne(df[y]) if y else None)
    if roles not in COMPATIBILITES[type_g]:
        raise ErreurGraphique(f"Le graphique « {TYPES_GRAPHIQUES[type_g]} » n'est pas adapté à ces colonnes.")
    if couleur and type_g not in TYPES_AVEC_COULEUR:
        couleur = None

    donnees, valeur, messages = preparer_donnees(df, definition)
    if donnees.empty:
        return None, messages + ["Aucune donnée à afficher (toutes les lignes ont des cellules vides)."]

    palette = PALETTES.get(definition["palette"], PALETTES["Néon"])
    horizontal = definition["orientation"] == "horizontale" and type_g in TYPES_AVEC_ORIENTATION
    etiquettes = definition["etiquettes"] and type_g in TYPES_AVEC_ETIQUETTES
    # Nom affiché sur l'axe des valeurs, ex. « Somme de Chiffre d'affaires »
    nom_valeur = f"{AGREGATIONS[definition['agregation']]} de {y}" if y and type_g in TYPES_AGREGES else valeur
    options = dict(color=couleur, color_discrete_sequence=palette, labels={valeur: nom_valeur})

    if type_g == "barres":
        ordre = {x: ordre_categories(donnees, x, valeur, definition["tri"])} if roles[0] != "date" else {}
        if horizontal:
            figure = px.bar(donnees, x=valeur, y=x, orientation="h", category_orders=ordre, text_auto=etiquettes, **options)
            figure.update_yaxes(autorange="reversed")  # 1re catégorie en haut
        else:
            figure = px.bar(donnees, x=x, y=valeur, category_orders=ordre, text_auto=etiquettes, **options)
        # X numérique (ex. Quantité 1..9) : une barre par valeur, comme des catégories
        if roles[0] == "nombre" and horizontal:
            figure.update_yaxes(type="category")
        elif roles[0] == "nombre":
            figure.update_xaxes(type="category")

    elif type_g == "lignes":
        donnees = donnees.sort_values(x)
        figure = px.line(donnees, x=x, y=valeur, markers=True, text=valeur if etiquettes else None, **options)
        if etiquettes:
            figure.update_traces(textposition="top center")

    elif type_g == "nuage":
        figure = px.scatter(donnees, x=x, y=y, opacity=0.75, **options)

    elif type_g == "histogramme":
        figure = px.histogram(donnees, x=x, text_auto=etiquettes, barmode="overlay", opacity=0.85, **options)
        figure.update_yaxes(title="Nombre de lignes")

    elif type_g == "boite":
        axe_valeurs = y or x
        axe_groupes = x if y else None
        if horizontal:
            figure = px.box(donnees, x=axe_valeurs, y=axe_groupes, orientation="h", **options)
        else:
            figure = px.box(donnees, x=axe_groupes, y=axe_valeurs, **options)

    else:  # camembert
        ordre = ordre_categories(donnees, x, valeur, definition["tri"] if definition["tri"] != "aucun" else "decroissant")
        figure = px.pie(donnees, names=x, values=valeur, hole=0.45, color_discrete_sequence=palette,
                        category_orders={x: ordre})
        figure.update_traces(textinfo="label+percent+value" if etiquettes else "percent",
                             marker=dict(line=dict(color="#0B0B10", width=2)), sort=False)

    return figure, messages


def figure_chaleur(df: pd.DataFrame, definition: dict) -> tuple[go.Figure | None, list[str]]:
    """Carte de chaleur des corrélations entre toutes les colonnes de nombres."""
    messages = []
    colonnes = [c for c in colonnes_par_role(df, "nombre") if df[c].nunique() > 1]
    if len(colonnes) < 2:
        return None, ["Il faut au moins deux colonnes de nombres (non constantes) pour calculer des corrélations."]
    if len(colonnes) > MAX_COLONNES_CHALEUR:
        messages.append(f"{len(colonnes)} colonnes de nombres : seules les {MAX_COLONNES_CHALEUR} premières sont affichées.")
        colonnes = colonnes[:MAX_COLONNES_CHALEUR]

    correlations = df[colonnes].corr().round(2)
    figure = px.imshow(correlations, zmin=-1, zmax=1, color_continuous_scale=ECHELLE_CORRELATION,
                       text_auto=definition["etiquettes"] or len(colonnes) <= 10, aspect="auto")
    figure.update_layout(coloraxis_colorbar=dict(title="Corrélation"))
    return figure, messages


# ---------------------------------------------------------------------------
# Thème et graphique de la page Qualité
# ---------------------------------------------------------------------------

def appliquer_theme(figure: go.Figure) -> go.Figure:
    """Fond transparent, texte clair, grille discrète : s'accorde au thème sombre."""
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTE),
        margin=dict(l=10, r=30, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    figure.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    figure.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return figure


def graphique_manquants(df: pd.DataFrame) -> go.Figure | None:
    """
    Barres horizontales : % de valeurs manquantes par colonne.
    Seules les colonnes avec des manquants sont affichées.
    Renvoie None s'il n'y a aucune valeur manquante.
    """
    pourcentages = (100 * df.isna().mean()).sort_values()
    pourcentages = pourcentages[pourcentages > 0]
    if pourcentages.empty:
        return None

    nombres = df.isna().sum()[pourcentages.index]
    figure = go.Figure(go.Bar(
        x=pourcentages.values,
        y=[str(nom) for nom in pourcentages.index],
        orientation="h",
        marker=dict(color=ROSE_NEON, line=dict(color=ROSE_NEON, width=1)),
        text=[f"{p:.1f} %" for p in pourcentages.values],
        textposition="outside",
        customdata=nombres.values,
        hovertemplate="<b>%{y}</b><br>%{customdata} cellule(s) vide(s) — %{x:.1f} %<extra></extra>",
    ))
    figure.update_layout(height=80 + 36 * len(pourcentages))
    figure.update_xaxes(title=dict(text="% de valeurs manquantes", font=dict(color=TEXTE_DISCRET)),
                        range=[0, max(pourcentages.max() * 1.25, 5)])
    appliquer_theme(figure)
    figure.update_layout(margin=dict(l=10, r=30, t=10, b=10))
    return figure


# ---------------------------------------------------------------------------
# Graphiques de la page Machine Learning
# ---------------------------------------------------------------------------

def graphique_matrice_confusion(matrice, classes: list[str]) -> go.Figure:
    """Lignes = catégories réelles, colonnes = catégories prédites. La diagonale = bonnes réponses."""
    figure = px.imshow(matrice, x=[str(c) for c in classes], y=[str(c) for c in classes], text_auto=True,
                       color_continuous_scale=[[0, "#17171F"], [1, ROSE_NEON]], aspect="auto",
                       labels=dict(x="Catégorie prédite", y="Catégorie réelle", color="Nombre"))
    figure.update_xaxes(side="bottom", type="category")
    figure.update_yaxes(type="category")
    figure.update_layout(height=120 + 60 * len(classes), coloraxis_showscale=False)
    return appliquer_theme(figure)


def graphique_reel_predit(y_reel, y_predit, cible: str) -> go.Figure:
    """Nuage réel / prédit : plus les points sont proches de la diagonale, meilleur est le modèle."""
    figure = px.scatter(x=y_reel, y=y_predit, opacity=0.6, color_discrete_sequence=[ROSE_NEON],
                        labels=dict(x=f"{cible} réel", y=f"{cible} prédit"))
    mini, maxi = float(min(min(y_reel), min(y_predit))), float(max(max(y_reel), max(y_predit)))
    figure.add_scatter(x=[mini, maxi], y=[mini, maxi], mode="lines", name="Prédiction parfaite",
                       line=dict(color="#00E5FF", dash="dash"))
    figure.update_layout(height=420, legend=dict(orientation="h", y=1.08))
    return appliquer_theme(figure)


def graphique_ajustements(df: pd.DataFrame, x: str, cible: str, ajustements: list[dict]) -> go.Figure:
    """Nuage des données (x, cible) + la droite de la régression simple + la courbe de la régression polynomiale."""
    points = df[[x, cible]].dropna()
    if len(points) > 3000:   # au-delà, le nuage devient illisible et lourd : un échantillon suffit
        points = points.sample(3000, random_state=0)
    figure = go.Figure(go.Scatter(x=points[x], y=points[cible], mode="markers", name="Données",
                                  marker=dict(color=ROSE_NEON, opacity=0.45, size=6)))
    for ajustement, couleur in zip(ajustements, ["#00E5FF", "#FFD600"]):
        nom = "Régression simple (droite)" if ajustement["degre"] == 1 else f"Polynomiale (degré {ajustement['degre']})"
        figure.add_scatter(x=ajustement["x"], y=ajustement["y"], mode="lines", name=nom,
                           line=dict(color=couleur, width=3))
    figure.update_layout(height=440, legend=dict(orientation="h", y=1.1))
    figure.update_xaxes(title=x)
    figure.update_yaxes(title=cible)
    return appliquer_theme(figure)


def graphique_importances(importances: pd.DataFrame, nom_score: str) -> go.Figure:
    """Barres horizontales : baisse du score quand on mélange chaque colonne."""
    donnees = importances.sort_values("Importance")
    figure = go.Figure(go.Bar(
        x=donnees["Importance"], y=donnees["Colonne"], orientation="h",
        error_x=dict(type="data", array=donnees["Écart"], color=TEXTE_DISCRET),
        marker=dict(color=ROSE_NEON),
        hovertemplate=f"<b>%{{y}}</b><br>Baisse du {nom_score} : %{{x:.3f}}<extra></extra>",
    ))
    figure.update_layout(height=80 + 32 * len(donnees))
    figure.update_xaxes(title=f"Baisse du {nom_score} quand la colonne est mélangée")
    return appliquer_theme(figure)


def graphique_probabilites(probabilites: dict) -> go.Figure:
    """Barres : probabilité (en %) de chaque catégorie pour un cas prédit."""
    donnees = pd.Series(probabilites).sort_values()
    figure = go.Figure(go.Bar(x=donnees.values, y=[str(c) for c in donnees.index], orientation="h",
                              marker=dict(color=ROSE_NEON), text=[f"{v:.1f} %" for v in donnees.values],
                              textposition="outside"))
    figure.update_layout(height=80 + 40 * len(donnees))
    figure.update_xaxes(range=[0, 110], title="Probabilité (%)")
    return appliquer_theme(figure)


def graphique_effet_variable(effet: pd.DataFrame, colonne: str, role: str, nom_valeur: str,
                             actuel: tuple, depart: tuple, pourcentage: bool) -> go.Figure:
    """
    Simulation « Et si ? » : valeur suivie (prédiction ou probabilité) quand on fait varier UNE colonne.
    actuel et depart : (valeur de la colonne, valeur suivie) pour placer les deux cas sur le graphique.
    Nombres et dates : une courbe. Catégories : des barres (la catégorie actuelle en rose).
    """
    survol = "%{y:.1f} %" if pourcentage else "%{y:.4g}"
    if role == "categorie":
        couleurs = [ROSE_NEON if v == actuel[0] else TEXTE_DISCRET for v in effet["valeur testée"]]
        figure = go.Figure(go.Bar(x=effet["valeur testée"].astype(str), y=effet["valeur"], marker=dict(color=couleurs),
                                  hovertemplate=f"<b>%{{x}}</b><br>{nom_valeur} : {survol}<extra></extra>"))
    else:
        figure = go.Figure(go.Scatter(x=effet["valeur testée"], y=effet["valeur"], mode="lines",
                                      line=dict(color=ROSE_NEON, width=3), name="Effet de la variable",
                                      hovertemplate=f"{colonne} : %{{x}}<br>{nom_valeur} : {survol}<extra></extra>"))
        figure.add_scatter(x=[depart[0]], y=[depart[1]], mode="markers", name="Valeur de départ",
                           marker=dict(color=TEXTE_DISCRET, size=12, symbol="diamond"))
        figure.add_scatter(x=[actuel[0]], y=[actuel[1]], mode="markers", name="Cas actuel",
                           marker=dict(color="#00E5FF", size=13, line=dict(color=TEXTE, width=1)))
    figure.update_layout(height=380, showlegend=role != "categorie", legend=dict(orientation="h", y=1.12))
    figure.update_xaxes(title=colonne)
    figure.update_yaxes(title=nom_valeur, range=[0, 105] if pourcentage else None)
    return appliquer_theme(figure)


def graphique_avant_apres(etiquettes: list, valeurs_a: list, valeurs_b: list, nom_a: str, nom_b: str,
                          titre_x: str) -> go.Figure:
    """Comparateur : barres horizontales groupées, A (cyan) et B (rose), avec la valeur écrite au bout."""
    figure = go.Figure()
    for nom, valeurs, couleur in [(nom_a, valeurs_a, "#00E5FF"), (nom_b, valeurs_b, ROSE_NEON)]:
        figure.add_bar(y=[str(e) for e in etiquettes][::-1], x=list(valeurs)[::-1], name=nom, orientation="h",
                       marker_color=couleur, text=[f"{v:.1f}".replace(".", ",") for v in list(valeurs)[::-1]],
                       textposition="outside", cliponaxis=False)
    figure.update_layout(barmode="group", height=110 + 46 * len(etiquettes), legend=dict(orientation="h", y=1.08))
    figure.update_xaxes(title=titre_x)
    return appliquer_theme(figure)


def graphique_courbe_alpha(courbe: pd.DataFrame, meilleur: float, nom_score: str, nom_modele: str) -> go.Figure:
    """Score de validation croisée pour chaque alpha (axe logarithmique), avec le meilleur alpha marqué."""
    figure = go.Figure(go.Scatter(
        x=courbe["alpha"], y=courbe["score"], mode="lines+markers", name=f"{nom_score} moyen",
        line=dict(color=ROSE_NEON, width=3),
        error_y=dict(type="data", array=courbe["écart"], color=TEXTE_DISCRET, thickness=1),
        hovertemplate=f"alpha = %{{x:.3g}}<br>{nom_score} = %{{y:.3f}}<extra></extra>"))
    score_meilleur = courbe.loc[(courbe["alpha"] - meilleur).abs().idxmin(), "score"]
    figure.add_scatter(x=[meilleur], y=[score_meilleur], mode="markers", name=f"Meilleur alpha ({meilleur:.3g})",
                       marker=dict(color="#00E5FF", size=16, symbol="star", line=dict(color=TEXTE, width=1)))
    figure.add_vline(x=meilleur, line=dict(color="#00E5FF", dash="dot"))
    figure.update_layout(height=340, title=nom_modele, legend=dict(orientation="h", y=-0.3))
    figure.update_xaxes(type="log", title="alpha (force de la pénalité, échelle logarithmique)")
    figure.update_yaxes(title=f"{nom_score} en validation croisée")
    return appliquer_theme(figure)


def graphique_chemin(chemin: pd.DataFrame, alpha_choisi: float, titre_y: str, max_lignes: int = 12) -> go.Figure:
    """
    Chemin de régularisation : une courbe par colonne, son coefficient selon alpha.
    Seules les colonnes aux plus gros coefficients sont tracées (lisibilité).
    """
    principales = chemin.abs().max().sort_values(ascending=False).index[:max_lignes]
    couleurs = PALETTES["Néon"] + px.colors.qualitative.Pastel  # mêmes couleurs que les graphiques de l'application
    figure = go.Figure()
    for numero, colonne in enumerate(principales):
        figure.add_scatter(x=chemin.index, y=chemin[colonne], mode="lines+markers", name=str(colonne),
                           line=dict(color=couleurs[numero % len(couleurs)], width=2), marker=dict(size=5),
                           hovertemplate=f"<b>{colonne}</b><br>alpha = %{{x:.3g}}<br>coefficient = %{{y:.3g}}<extra></extra>")
    figure.add_hline(y=0, line=dict(color=TEXTE_DISCRET))
    figure.add_vline(x=alpha_choisi, line=dict(color="#00E5FF", dash="dot"),
                     annotation_text="alpha choisi", annotation_font_color="#00E5FF")
    figure.update_layout(height=440, legend=dict(font=dict(size=11)))
    figure.update_xaxes(type="log", title="alpha (force de la pénalité, échelle logarithmique)")
    figure.update_yaxes(title=titre_y)
    return appliquer_theme(figure)


def graphique_erreur_iterations(erreurs, erreur_minimale: float, nom_erreur: str) -> go.Figure:
    """L'erreur après chaque pas de la descente, et la meilleure erreur possible (scikit-learn) en pointillés."""
    figure = go.Figure(go.Scatter(x=list(range(len(erreurs))), y=erreurs, mode="lines", name="Descente de gradient",
                                  line=dict(color=ROSE_NEON, width=3),
                                  hovertemplate=f"itération %{{x}}<br>{nom_erreur} = %{{y:.4g}}<extra></extra>"))
    figure.add_hline(y=erreur_minimale, line=dict(color="#00E5FF", dash="dash"),
                     annotation_text="minimum (scikit-learn)", annotation_font_color="#00E5FF")
    figure.update_layout(height=340, showlegend=False)
    figure.update_xaxes(title="Itération")
    figure.update_yaxes(type="log", title=f"{nom_erreur} (échelle logarithmique)")
    return appliquer_theme(figure)


def graphique_coefficients_iterations(historique, noms: list[str], finaux) -> go.Figure:
    """Chaque coefficient au fil des itérations ; un losange marque la valeur de scikit-learn à la fin."""
    couleurs = PALETTES["Néon"] + px.colors.qualitative.Pastel  # mêmes couleurs que les graphiques de l'application
    figure = go.Figure()
    fin = len(historique) - 1
    for numero, nom in enumerate(noms):
        couleur = couleurs[numero % len(couleurs)]
        figure.add_scatter(x=list(range(len(historique))), y=historique[:, numero], mode="lines", name=nom,
                           line=dict(color=couleur, width=2), legendgroup=nom,
                           hovertemplate=f"<b>{nom}</b><br>itération %{{x}}<br>coefficient = %{{y:.4g}}<extra></extra>")
        figure.add_scatter(x=[fin], y=[finaux[numero]], mode="markers", showlegend=False, legendgroup=nom,
                           marker=dict(color=couleur, size=11, symbol="diamond-open", line=dict(width=2)),
                           hovertemplate=f"<b>{nom}</b><br>scikit-learn : %{{y:.4g}}<extra></extra>")
    figure.update_layout(height=380, legend=dict(font=dict(size=11)))
    figure.update_xaxes(title="Itération")
    figure.update_yaxes(title="Coefficient (colonne mise à l'échelle)")
    return appliquer_theme(figure)
