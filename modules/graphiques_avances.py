"""
Graphiques 3D et multi-variables (Plotly). Ce module ne dépend PAS de Streamlit.

Même principe que modules/graphiques.py : un graphique est un simple dictionnaire, par exemple
    {"type": "nuage3d", "x": "Âge", "y": "Revenu", "z": "Score", "couleur": "Région", "taille": None, "titre": ""}
Champs possibles (CHAMPS dit lesquels chaque type utilise, et quel rôle de colonne il accepte) :
    x, y, z, couleur, taille, temps : UNE colonne
    colonnes                         : une LISTE de colonnes (matrice, parallèles, radar, treemap, sunburst, sankey)
    methode, finesse                 : la grille d'une surface ou d'une carte de densité

modules/graphiques.creer_figure appelle creer() pour ces types : le dashboard, l'export HTML, le guide et
l'autopilote les dessinent donc avec le même code que les graphiques classiques.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from modules.graphiques import PALETTES, ErreurGraphique, appliquer_theme
from modules.theme import ROSE_NEON, TEXTE_DISCRET
from modules.types_colonnes import role_colonne

# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

TYPES_AVANCES = {
    "nuage3d": "Nuage de points 3D",
    "surface": "Surface (« tapis »)",
    "bulles": "Bulles animées",
    "matrice": "Matrice de nuages de points",
    "paralleles": "Coordonnées parallèles",
    "densite": "Contours / densité 2D",
    "radar": "Radar",
    "treemap": "Treemap (rectangles imbriqués)",
    "sunburst": "Sunburst (anneaux imbriqués)",
    "sankey": "Sankey (flux)",
}
TYPES_3D = {"nuage3d", "surface"}

# Rôles acceptés : "nombre", "categorie", "classe" (catégorie de 2 à 20 valeurs : une couleur par valeur),
# "temps" (date, nombre ou catégorie : ce qui s'ordonne) ou "groupe" (classe ou nombre, pour la couleur). Un champ simple : (rôle, obligatoire). Le champ « colonnes » :
# (rôle, nombre minimum, nombre maximum).
CHAMPS = {
    "nuage3d": {"x": ("nombre", True), "y": ("nombre", True), "z": ("nombre", True),
                "couleur": ("groupe", False), "taille": ("nombre", False)},
    "surface": {"x": ("nombre", True), "y": ("nombre", True), "z": ("nombre", True)},
    "bulles": {"x": ("nombre", True), "y": ("nombre", True), "temps": ("temps", True),
               "taille": ("nombre", False), "couleur": ("classe", False)},
    "matrice": {"colonnes": ("nombre", 2, 6), "couleur": ("classe", False)},
    "paralleles": {"colonnes": ("nombre", 2, 8), "couleur": ("nombre", False)},
    "densite": {"x": ("nombre", True), "y": ("nombre", True), "z": ("nombre", False)},
    "radar": {"x": ("categorie", True), "colonnes": ("nombre", 3, 8)},
    "treemap": {"colonnes": ("categorie", 1, 3), "y": ("nombre", False)},
    "sunburst": {"colonnes": ("categorie", 1, 3), "y": ("nombre", False)},
    "sankey": {"colonnes": ("categorie", 2, 3), "y": ("nombre", False)},
}
NOMS_CHAMPS = {"x": "Axe X", "y": "Axe Y", "z": "Axe Z (hauteur)", "couleur": "Couleur", "taille": "Taille",
               "temps": "Temps (curseur)", "colonnes": "Colonnes"}
# Libellés propres à certains types (ce que le champ veut dire pour CE graphique)
NOMS_PARTICULIERS = {("radar", "x"): "Catégories comparées", ("radar", "colonnes"): "Variables (axes du radar)",
                     ("treemap", "colonnes"): "Niveaux (du plus grand au plus fin)", ("treemap", "y"): "Taille des rectangles",
                     ("sunburst", "colonnes"): "Niveaux (du centre vers l'extérieur)", ("sunburst", "y"): "Taille des parts",
                     ("sankey", "colonnes"): "Étapes du flux (dans l'ordre)", ("sankey", "y"): "Épaisseur des flux",
                     ("densite", "z"): "Valeur moyenne par case (facultatif)",
                     ("matrice", "colonnes"): "Colonnes de nombres", ("paralleles", "colonnes"): "Axes (colonnes de nombres)"}
METHODES = {"cases": "Moyenne par case (regroupement)", "interpolation": "Interpolation (surface lissée)"}

# Garde-fous
MAX_POINTS = {"nuage3d": 5000, "bulles": 5000, "matrice": 3000, "paralleles": 3000, "densite": 20000,
              "surface": 20000}
MAX_GROUPES = 20               # couleurs distinctes
MAX_CATEGORIES_RADAR = 8
MAX_PAR_ETAPE_SANKEY = 12      # au-delà : « Autres »
MAX_FEUILLES = 300             # rectangles d'un treemap / parts d'un sunburst
MAX_IMAGES = 60                # images du curseur de temps des bulles
FINESSE = (5, 60, 20)          # cases par côté : minimum, maximum, par défaut
PEU_DE_LIGNES = 20
GRAINE = 0                     # même échantillon à chaque affichage

AVERTISSEMENT_3D = ("La 3D peut tromper : la perspective cache des points derrière d'autres, et les distances "
                    "apparentes dépendent de l'angle de vue. Fais tourner le graphique et compare avec une vue 2D.")

# Mini-cours de chaque type : (à quoi il sert, comment le lire, le piège à éviter)
COURS = {
    "nuage3d": ("Placer chaque ligne dans l'espace selon trois nombres (X, Y, Z), avec en option une couleur et une "
                "taille : jusqu'à cinq variables sur une seule image.",
                "Fais-le tourner : des points alignés dans un plan ou sur une courbe signalent un lien entre les trois.",
                "Les points du fond sont cachés et les distances trompent : vérifie avec la matrice de nuages en 2D."),
    "surface": ("Montrer comment une valeur (Z, la hauteur) change selon deux autres (X et Y), comme un tapis "
                "posé sur une grille.",
                "Chaque case de la grille reçoit la moyenne de Z des lignes qui y tombent (ou une valeur interpolée). "
                "Une bosse = Z élevé pour ces X et Y.",
                "Là où il n'y a pas de données, une interpolation INVENTE la surface : regarde les points réels."),
    "bulles": ("Raconter une évolution : chaque bulle bouge (X, Y), grossit (taille) et garde sa couleur, quand on "
               "fait défiler le temps.",
               "Lance l'animation ou déplace le curseur : suis une couleur pour voir son trajet.",
               "Une bulle deux fois plus large représente une valeur environ deux fois plus grande (c'est la surface "
               "qui compte, pas le diamètre)."),
    "matrice": ("Tous les nuages de points entre plusieurs colonnes de nombres, rangés en tableau.",
                "La case (ligne A, colonne B) montre A selon B : cherche les cases où les points forment une ligne.",
                "Au-delà de 5 ou 6 colonnes, les cases deviennent trop petites : choisis les colonnes utiles."),
    "paralleles": ("Comparer beaucoup de colonnes de nombres à la fois : chaque ligne du fichier devient un trait qui "
                   "traverse un axe vertical par colonne.",
                   "Des traits qui se croisent en X entre deux axes = lien négatif ; des traits parallèles = lien positif. "
                   "Fais glisser sur un axe pour filtrer.",
                   "L'ordre des axes change ce qu'on voit : seuls les axes voisins se comparent facilement."),
    "densite": ("Voir où les points se concentrent quand ils sont trop nombreux pour un nuage lisible.",
                "Les zones claires et les lignes de niveau serrées = beaucoup de lignes. Avec une valeur Z : la couleur "
                "de chaque case est la moyenne de Z (la surface vue de dessus, en 2D).",
                "Les contours lissent : un petit groupe de points isolés peut disparaître."),
    "radar": ("Comparer le PROFIL de quelques catégories sur plusieurs variables : un polygone par catégorie.",
              "Chaque axe va de la plus petite moyenne (centre) à la plus grande (bord) : un polygone large = "
              "au-dessus des autres sur ces variables. Survole pour les vraies moyennes.",
              "Les axes sont remis à l'échelle (unités différentes) et la surface dépend de l'ordre des axes."),
    "treemap": ("Montrer des parts IMBRIQUÉES : chaque rectangle est une catégorie, découpé en sous-catégories.",
                "La surface d'un rectangle est proportionnelle à sa valeur (somme ou nombre de lignes). Clique pour zoomer.",
                "Les surfaces se comparent mal à l'œil : pour des valeurs précises, préfère les barres."),
    "sunburst": ("Les mêmes parts imbriquées qu'un treemap, en anneaux : le centre est le premier niveau.",
                 "L'angle de chaque part est proportionnel à sa valeur. Clique sur une part pour l'agrandir.",
                 "Les parts des anneaux extérieurs paraissent plus grandes qu'elles ne sont."),
    "sankey": ("Montrer des FLUX : combien de lignes (ou quelle somme) passent d'une catégorie à une autre.",
               "L'épaisseur d'un flux est proportionnelle à sa valeur ; chaque colonne de rectangles est une étape.",
               "Un flux n'est pas un trajet dans le temps : il croise seulement les colonnes choisies."),
}


def finesse_conseillee(nb_lignes: int) -> int:
    """Cases par côté : environ 4 lignes par case en moyenne (sinon la grille n'est faite que de trous)."""
    return int(min(30, max(FINESSE[0], round((nb_lignes / 4) ** 0.5))))


def libelle_champ(type_g: str, champ: str) -> str:
    return NOMS_PARTICULIERS.get((type_g, champ), NOMS_CHAMPS[champ])


def definition_avancee(**valeurs) -> dict:
    """Une définition complète pour un type avancé (valeurs par défaut pour ce qui n'est pas précisé)."""
    definition = {"type": "nuage3d", "x": None, "y": None, "z": None, "couleur": None, "taille": None,
                  "temps": None, "colonnes": [], "methode": "cases", "finesse": FINESSE[2], "titre": "",
                  "palette": "Néon"}
    definition.update(valeurs)
    return definition


def colonnes_de(definition: dict) -> list[str]:
    """Colonnes utilisées par la définition (pour vérifier qu'elles existent)."""
    simples = [definition.get(c) for c in ("x", "y", "z", "couleur", "taille", "temps") if definition.get(c)]
    return list(dict.fromkeys(simples + list(definition.get("colonnes") or [])))


# ---------------------------------------------------------------------------
# Quelles colonnes pour quel champ ? Quels types pour ce fichier ?
# ---------------------------------------------------------------------------

def roles_colonnes(df: pd.DataFrame) -> dict[str, str]:
    """Le rôle de chaque colonne, calculé une seule fois (fichier de 50 000 lignes : on évite de le refaire)."""
    return {c: role_colonne(df[c]) for c in df.columns}


def accepte(df: pd.DataFrame, colonne: str, role: str, roles: dict) -> bool:
    """La colonne convient-elle au rôle demandé ?"""
    if roles[colonne] == "nombre":
        return role in ("nombre", "temps", "groupe")
    if roles[colonne] == "date":
        return role == "temps"
    # catégorie : utilisable si ses valeurs ne sont pas toutes différentes (sinon ce n'est qu'un identifiant)
    if role in ("categorie", "classe", "groupe", "temps"):
        nb = df[colonne].nunique()
        maximum = {"classe": MAX_GROUPES, "groupe": MAX_GROUPES, "temps": MAX_IMAGES}.get(role, max(2, len(df) // 2))
        return 2 <= nb <= maximum
    return False


def colonnes_possibles(df: pd.DataFrame, type_g: str, champ: str, roles: dict | None = None) -> list[str]:
    """Les colonnes qu'on peut choisir pour ce champ de ce type (les autres ne sont pas proposées)."""
    roles = roles or roles_colonnes(df)
    role = CHAMPS[type_g][champ][0]
    return [c for c in df.columns if accepte(df, c, role, roles)]


def types_possibles(df: pd.DataFrame, roles: dict | None = None) -> dict[str, str]:
    """{type: raison} : vide si le type est possible, sinon la raison (en clair) pour laquelle il ne l'est pas."""
    roles = roles or roles_colonnes(df)
    raisons = {}
    for type_g, champs in CHAMPS.items():
        raison = ""
        besoins = {}
        for champ, regle in champs.items():
            minimum = regle[1] if champ == "colonnes" else (1 if regle[1] else 0)
            if minimum:
                besoins[regle[0]] = besoins.get(regle[0], 0) + minimum
        for role, nombre in besoins.items():
            disponibles = [c for c in df.columns if accepte(df, c, role, roles)]
            if len(disponibles) < nombre:
                noms = {"nombre": "colonne(s) de nombres", "categorie": "colonne(s) de catégories",
                        "temps": "colonne de temps (date, nombre ou catégorie)"}
                raison = f"il faut {nombre} {noms.get(role, role)}, le fichier en a {len(disponibles)}"
        raisons[type_g] = raison
    return raisons


def suggerer(df: pd.DataFrame, variables: list[str], roles: dict | None = None) -> tuple[str | None, dict, str]:
    """
    Suggestion selon le NOMBRE et le TYPE des variables choisies. Renvoie (type, définition, phrase).
    type = None si un graphique classique convient mieux (la phrase le dit).
    """
    roles = roles or roles_colonnes(df)
    nombres = [v for v in variables if roles[v] == "nombre" and df[v].nunique() > 1]
    categories = [v for v in variables if accepte(df, v, "categorie", roles) and roles[v] == "categorie"]
    dates = [v for v in variables if roles[v] == "date"]
    classes = [v for v in categories if accepte(df, v, "classe", roles)]   # utilisables comme couleur
    n, c, d = len(nombres), len(categories), len(dates)
    compte = f"Tu as choisi {n} nombre(s), {c} catégorie(s) et {d} date(s)"
    if not variables:
        tous = [col for col in df.columns if roles[col] == "nombre" and df[col].nunique() > 1]
        if len(tous) >= 3:
            return ("nuage3d", definition_avancee(type="nuage3d", x=tous[0], y=tous[1], z=tous[2]),
                    "Choisis les variables à étudier. En attendant : ton fichier a au moins trois colonnes de nombres, "
                    "un nuage 3D les montre ensemble.")
        return None, {}, "Choisis les variables à étudier : je te proposerai le graphique le plus adapté."
    if d and n >= 2:
        temps = dates[0]
        couleur = classes[0] if classes else None
        return ("bulles", definition_avancee(type="bulles", x=nombres[0], y=nombres[1], temps=temps, couleur=couleur,
                                             taille=nombres[2] if n >= 3 else None),
                f"{compte} : une date et deux nombres, les bulles animées montrent comment « {nombres[1]} » et "
                f"« {nombres[0]} » évoluent ensemble dans le temps.")
    if n == 3 and c <= 1:
        return ("nuage3d", definition_avancee(type="nuage3d", x=nombres[0], y=nombres[1], z=nombres[2],
                                              couleur=classes[0] if classes else None),
                f"{compte} : trois nombres se placent dans l'espace avec un nuage 3D"
                + (f", la couleur montre « {classes[0]} »." if classes else ". Si « " + nombres[2] + " » dépend des "
                   "deux autres, essaie aussi la surface."))
    if n >= 3 and c == 1 and df[categories[0]].nunique() <= MAX_CATEGORIES_RADAR:
        return ("radar", definition_avancee(type="radar", x=categories[0], colonnes=nombres[:8]),
                f"{compte} : le radar compare le profil moyen de chaque « {categories[0]} » sur ces {min(n, 8)} variables.")
    if n >= 4 or (n >= 2 and c == 1):
        if n > 6:
            return ("paralleles", definition_avancee(type="paralleles", colonnes=nombres[:8]),
                    f"{compte} : avec autant de nombres, les coordonnées parallèles restent lisibles (une ligne du "
                    "fichier = un trait).")
        return ("matrice", definition_avancee(type="matrice", colonnes=nombres[:6],
                                              couleur=classes[0] if classes else None),
                f"{compte} : la matrice montre le nuage de points de chaque paire de colonnes, en 2D.")
    if n == 2 and c == 0:
        return ("densite", definition_avancee(type="densite", x=nombres[0], y=nombres[1]),
                f"{compte} : la densité 2D montre où se concentrent les points (utile quand ils sont nombreux). "
                "Le nuage de points classique convient aussi.")
    if c >= 2 and n <= 1:
        if n == 0:
            return ("sankey", definition_avancee(type="sankey", colonnes=categories[:3]),
                    f"{compte} : le Sankey montre combien de lignes passent de chaque « {categories[0]} » à chaque "
                    f"« {categories[1]} ».")
        return ("treemap", definition_avancee(type="treemap", colonnes=categories[:3], y=nombres[0]),
                f"{compte} : le treemap montre « {nombres[0]} » découpé par « {categories[0]} » puis par "
                f"« {categories[1]} » (parts imbriquées).")
    if c == 1 and n <= 1:
        return ("treemap", definition_avancee(type="treemap", colonnes=categories, y=nombres[0] if n else None),
                f"{compte} : un treemap montre la part de chaque catégorie. Les barres classiques sont souvent plus "
                "précises pour une seule catégorie.")
    return None, {}, (f"{compte} : un graphique classique suffit (histogramme pour un nombre, barres pour une "
                      "catégorie). Les graphiques multi-variables demandent au moins deux variables.")


# ---------------------------------------------------------------------------
# Validation et garde-fous
# ---------------------------------------------------------------------------

def valider(df: pd.DataFrame, definition: dict, roles: dict | None = None) -> dict:
    """
    Vérifie la définition (colonnes existantes, du bon rôle, sans doublon) et renvoie une définition propre.
    Lève ErreurGraphique avec un message clair. Utilisée par la page et par la liste blanche du guide.
    """
    type_g = definition.get("type")
    if type_g not in CHAMPS:
        raise ErreurGraphique(f"Type de graphique inconnu : « {type_g} ».")
    roles = roles or roles_colonnes(df)
    propre = definition_avancee(type=type_g, titre=str(definition.get("titre") or "")[:100],
                                palette=definition.get("palette") if definition.get("palette") in PALETTES else "Néon")
    for champ, regle in CHAMPS[type_g].items():
        valeur = definition.get(champ)
        if champ == "colonnes":
            valeur = list(valeur or [])
            if not regle[1] <= len(valeur) <= regle[2]:
                raise ErreurGraphique(f"« {TYPES_AVANCES[type_g]} » demande entre {regle[1]} et {regle[2]} colonnes "
                                      f"({libelle_champ(type_g, champ).lower()}), {len(valeur)} choisie(s).")
            for colonne in valeur:
                verifier_colonne(df, colonne, regle[0], roles, type_g, champ)
        elif valeur:
            verifier_colonne(df, valeur, regle[0], roles, type_g, champ)
        elif regle[1]:
            raise ErreurGraphique(f"Choisis une colonne pour « {libelle_champ(type_g, champ)} ».")
        propre[champ] = valeur or ([] if champ == "colonnes" else None)
    utilisees = [v for c, v in propre.items() if c in CHAMPS[type_g] and c != "colonnes" and v] + propre["colonnes"]
    if len(utilisees) != len(set(utilisees)):
        raise ErreurGraphique("Une même colonne est choisie deux fois : choisis des colonnes différentes.")
    if type_g in ("surface", "densite"):
        propre["methode"] = definition.get("methode") if definition.get("methode") in METHODES else "cases"
        propre["finesse"] = int(min(FINESSE[1], max(FINESSE[0], int(definition.get("finesse") or FINESSE[2]))))
    return propre


def verifier_colonne(df, colonne, role, roles, type_g, champ):
    if colonne not in df.columns:
        raise ErreurGraphique(f"Colonne « {colonne} » absente des données (supprimée ou renommée ?).")
    if not accepte(df, colonne, role, roles):
        attendus = {"nombre": "une colonne de nombres", "categorie": "une colonne de catégories (2 valeurs au moins, "
                    "pas un identifiant)", "temps": f"une date, un nombre ou une catégorie de {MAX_IMAGES} valeurs au plus",
                    "groupe": f"une colonne de nombres ou une catégorie de {MAX_GROUPES} valeurs au plus",
                    "classe": f"une catégorie de 2 à {MAX_GROUPES} valeurs (une couleur par valeur)"}
        raise ErreurGraphique(f"« {libelle_champ(type_g, champ)} » attend {attendus[role]} : « {colonne} » ne convient pas.")
    if role == "nombre" and champ in ("x", "y", "z", "colonnes") and df[colonne].nunique() <= 1:
        raise ErreurGraphique(f"« {colonne} » est constante (une seule valeur) : elle ne peut pas servir d'axe.")


def lignes_completes(df: pd.DataFrame, colonnes: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Les lignes sans cellule vide sur les colonnes utilisées, et les messages (manquants, peu de lignes)."""
    donnees = df[colonnes].dropna().copy()
    messages = []
    if len(donnees) < len(df):
        messages.append(f"{len(df) - len(donnees)} ligne(s) avec des cellules vides ne sont pas représentées.")
    if len(donnees) < 3:
        raise ErreurGraphique(f"Seulement {len(donnees)} ligne(s) complète(s) : trop peu pour ce graphique.")
    if len(donnees) < PEU_DE_LIGNES:
        messages.append(f"Peu de lignes ({len(donnees)}) : le graphique est fragile, à interpréter avec prudence.")
    return donnees, messages


def echantillonner(donnees: pd.DataFrame, maximum: int) -> tuple[pd.DataFrame, list[str]]:
    """Au-delà de maximum lignes : un échantillon tiré au hasard (toujours le même), et un message qui l'explique."""
    if len(donnees) <= maximum:
        return donnees, []
    echantillon = donnees.sample(maximum, random_state=GRAINE)
    return echantillon, [f"Échantillon affiché : {maximum:,} lignes tirées au hasard sur {len(donnees):,} (toujours "
                         "le même tirage) : au-delà, ce graphique devient lent et illisible.".replace(",", " ")]


# ---------------------------------------------------------------------------
# La grille d'une surface
# ---------------------------------------------------------------------------

def grille_surface(df: pd.DataFrame, x: str, y: str, z: str, methode: str = "cases",
                   finesse: int = FINESSE[2]) -> dict:
    """
    La grille finesse × finesse d'une surface. Renvoie {"x", "y" (centres), "z" (tableau [ligne y][colonne x]),
    "nb" (lignes par case, méthode cases), "inventees" (cases sans donnée proche, interpolation), "messages"}.

    cases         : on découpe X et Y en finesse intervalles égaux ; chaque case reçoit la MOYENNE de Z des lignes
                    qui y tombent ; une case sans ligne reste vide (un trou dans le tapis).
    interpolation : X et Y sont ramenés entre 0 et 1 (unités différentes), puis Z est estimé à chaque nœud de la
                    grille à partir des trois points réels voisins (triangles, interpolation linéaire). Un nœud
                    éloigné de tout point réel est signalé : là, la surface est INVENTÉE.
    """
    donnees = df[[x, y, z]].dropna()
    vx, vy, vz = (donnees[c].to_numpy(dtype=float) for c in (x, y, z))
    bords_x = np.linspace(vx.min(), vx.max(), finesse + 1)
    bords_y = np.linspace(vy.min(), vy.max(), finesse + 1)
    centres_x, centres_y = (bords_x[:-1] + bords_x[1:]) / 2, (bords_y[:-1] + bords_y[1:]) / 2
    messages = []

    if methode == "cases":
        # Numéro de case de chaque ligne (la valeur maximale tombe dans la dernière case)
        ix = np.clip(np.searchsorted(bords_x, vx, side="right") - 1, 0, finesse - 1)
        iy = np.clip(np.searchsorted(bords_y, vy, side="right") - 1, 0, finesse - 1)
        cases = pd.DataFrame({"iy": iy, "ix": ix, "z": vz}).groupby(["iy", "ix"])["z"].agg(["mean", "count"])
        hauteurs = np.full((finesse, finesse), np.nan)
        nb = np.zeros((finesse, finesse), dtype=int)
        lignes, colonnes = cases.index.get_level_values(0), cases.index.get_level_values(1)
        hauteurs[lignes, colonnes] = cases["mean"].to_numpy()
        nb[lignes, colonnes] = cases["count"].to_numpy()
        vides = int((nb == 0).sum())
        if vides:
            messages.append(f"{vides} case(s) sur {finesse * finesse} ne contiennent aucune ligne : elles restent "
                            "vides (trous) plutôt que d'inventer une valeur.")
        return {"x": centres_x, "y": centres_y, "z": hauteurs, "nb": nb, "inventees": None, "messages": messages}

    # Interpolation, sur les coordonnées ramenées entre 0 et 1
    etendue_x, etendue_y = vx.max() - vx.min(), vy.max() - vy.min()
    nx, ny = (vx - vx.min()) / etendue_x, (vy - vy.min()) / etendue_y
    noeuds = (np.arange(finesse) + 0.5) / finesse          # mêmes positions que les centres des cases
    gx, gy = np.meshgrid(noeuds, noeuds)
    try:
        hauteurs = griddata((nx, ny), vz, (gx, gy), method="linear")
    except Exception:   # points tous alignés : pas de triangles possibles
        raise ErreurGraphique("Interpolation impossible : les points sont alignés. Utilise la moyenne par case.")
    distances, _ = cKDTree(np.column_stack([nx, ny])).query(np.column_stack([gx.ravel(), gy.ravel()]))
    seuil = 1.5 / finesse                                  # plus d'une case et demie du point réel le plus proche
    inventees = (distances.reshape(finesse, finesse) > seuil) & ~np.isnan(hauteurs)
    if inventees.any():
        part = 100 * inventees.sum() / max(1, (~np.isnan(hauteurs)).sum())
        messages.append(f"Attention : {part:.0f} % de la surface est INVENTÉE par l'interpolation (aucune donnée à "
                        "moins d'une case et demie). Ces zones sont marquées par des croix ; ne les interprète pas.")
    if np.isnan(hauteurs).any():
        messages.append("Les zones hors du nuage de points (en dehors de son contour) restent vides.")
    return {"x": centres_x, "y": centres_y, "z": hauteurs, "nb": None, "inventees": inventees, "messages": messages}


# ---------------------------------------------------------------------------
# Création des figures
# ---------------------------------------------------------------------------

def titre_auto(definition: dict) -> str:
    t, x, y, z = definition["type"], definition.get("x"), definition.get("y"), definition.get("z")
    colonnes = definition.get("colonnes") or []
    titres = {
        "nuage3d": f"{z} selon {x} et {y}",
        "surface": f"Surface : {z} selon {x} et {y}",
        "bulles": f"{y} selon {x} au fil de {definition.get('temps')}",
        "matrice": "Nuages de points entre " + ", ".join(colonnes),
        "paralleles": "Coordonnées parallèles : " + ", ".join(colonnes),
        "densite": f"Moyenne de {z} selon {x} et {y}" if z else f"Densité des points : {y} selon {x}",
        "radar": f"Profil moyen par {x}",
        "treemap": (f"{y} par " if y else "Nombre de lignes par ") + " › ".join(colonnes),
        "sunburst": (f"{y} par " if y else "Nombre de lignes par ") + " › ".join(colonnes),
        "sankey": "Flux " + " → ".join(colonnes),
    }
    return titres[t]


def couper_titre(texte: str, largeur: int = 50) -> str:
    """Plotly ne passe pas à la ligne tout seul : on coupe un titre long en lignes d'environ « largeur » caractères."""
    lignes, ligne = [], ""
    for mot in texte.split(" "):
        if ligne and len(ligne) + len(mot) + 1 > largeur:
            lignes.append(ligne)
            ligne = mot
        else:
            ligne = f"{ligne} {mot}".strip()
    return "<br>".join(lignes + [ligne])


def creer(df: pd.DataFrame, definition: dict, hauteur: int = 420) -> tuple[go.Figure | None, list[str]]:
    """Construit le graphique. Renvoie (figure, messages) ; figure = None si impossible (messages : pourquoi)."""
    try:
        propre = valider(df, definition)
        constructeur = {"nuage3d": figure_nuage3d, "surface": figure_surface, "bulles": figure_bulles,
                        "matrice": figure_matrice, "paralleles": figure_paralleles, "densite": figure_densite,
                        "radar": figure_radar, "treemap": figure_hierarchie, "sunburst": figure_hierarchie,
                        "sankey": figure_sankey}[propre["type"]]
        figure, messages = constructeur(df, propre)
    except ErreurGraphique as erreur:
        return None, [str(erreur)]
    figure.update_layout(height=hauteur, title=dict(text=couper_titre(propre["titre"] or titre_auto(propre)),
                                                    font=dict(size=16)))
    appliquer_theme(figure)
    if propre["type"] in TYPES_3D:
        axe = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.15)", showbackground=True)
        figure.update_scenes(xaxis=axe, yaxis=axe, zaxis=axe)
        figure.update_layout(margin=dict(l=0, r=0, t=50, b=0))
    return figure, messages


def palette(definition: dict) -> list[str]:
    return PALETTES.get(definition.get("palette"), PALETTES["Néon"])


def taille_affichee(serie: pd.Series) -> pd.Series:
    """Plotly n'accepte que des tailles positives : on ramène la colonne entre 1 et 10 (l'ordre est conservé)."""
    mini, maxi = serie.min(), serie.max()
    return pd.Series(5.5, index=serie.index) if maxi == mini else 1 + 9 * (serie - mini) / (maxi - mini)


def figure_nuage3d(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    donnees, info = echantillonner(donnees, MAX_POINTS["nuage3d"])
    options = {"color_discrete_sequence": [ROSE_NEON]}
    if d["couleur"]:
        if role_colonne(df[d["couleur"]]) == "nombre" and df[d["couleur"]].nunique() > MAX_GROUPES:
            options["color_continuous_scale"] = [[0, "#00E5FF"], [1, ROSE_NEON]]
        else:
            donnees[d["couleur"]] = donnees[d["couleur"]].astype(str)
            options["color_discrete_sequence"] = palette(d)
    if d["taille"]:
        donnees["Taille (affichée)"] = taille_affichee(donnees[d["taille"]])
        options.update(size="Taille (affichée)", size_max=18, hover_data={d["taille"]: True, "Taille (affichée)": False})
    figure = px.scatter_3d(donnees, x=d["x"], y=d["y"], z=d["z"], color=d["couleur"], opacity=0.8, **options)
    if not d["taille"]:
        figure.update_traces(marker=dict(size=3.5))
    return figure, messages + info


def figure_surface(df, d):
    donnees, messages = lignes_completes(df, [d["x"], d["y"], d["z"]])
    # Moyenne par case : calculée sur TOUTES les lignes. Interpolation : sur un échantillon (triangles coûteux)
    calcul, info = echantillonner(donnees, MAX_POINTS["surface"]) if d["methode"] == "interpolation" else (donnees, [])
    grille = grille_surface(calcul, d["x"], d["y"], d["z"], d["methode"], d["finesse"])
    figure = go.Figure(go.Surface(x=grille["x"], y=grille["y"], z=grille["z"], name="Surface", opacity=0.9,
                                  colorscale=[[0, "#00E5FF"], [0.5, "#B388FF"], [1, ROSE_NEON]],
                                  colorbar=dict(title=d["z"]),
                                  hovertemplate=f"{d['x']} ≈ %{{x:.3g}}<br>{d['y']} ≈ %{{y:.3g}}<br>"
                                                f"{d['z']} = %{{z:.3g}}<extra>surface</extra>"))
    points, _ = echantillonner(donnees, 1500)
    figure.add_scatter3d(x=points[d["x"]], y=points[d["y"]], z=points[d["z"]], mode="markers", name="Points réels",
                         marker=dict(size=2.5, color="#FFFFFF", opacity=0.6))
    if grille["inventees"] is not None and grille["inventees"].any():
        iy, ix = np.nonzero(grille["inventees"])
        figure.add_scatter3d(x=grille["x"][ix], y=grille["y"][iy], z=grille["z"][iy, ix], mode="markers",
                             name="Zone inventée (aucune donnée proche)", marker=dict(symbol="x", size=4, color="#FFB86B"))
    figure.update_layout(scene=dict(xaxis_title=d["x"], yaxis_title=d["y"], zaxis_title=d["z"]),
                         legend=dict(orientation="h", y=-0.05))
    texte = (f"Grille de {d['finesse']} × {d['finesse']} cases : "
             + ("moyenne de « " + d["z"] + " » dans chaque case." if d["methode"] == "cases"
                else "valeurs interpolées entre les points réels."))
    return figure, messages + info + [texte] + grille["messages"]


def figure_bulles(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    temps = d["temps"]
    if role_colonne(df[temps]) == "date":
        dates = pd.to_datetime(donnees[temps])
        annees = (dates.max() - dates.min()).days / 365
        code, nom = ("Y", "année") if annees > 3 else ("M", "mois")
        donnees["Période"] = dates.dt.to_period(code).astype(str)
        messages.append(f"Dates regroupées par {nom} : une image du curseur par {nom}.")
    elif role_colonne(df[temps]) == "nombre" and donnees[temps].nunique() > MAX_IMAGES:
        intervalles = pd.cut(donnees[temps], 30)
        donnees["Période"] = intervalles.map(lambda i: f"{i.left:.4g} – {i.right:.4g}").astype(str)
        donnees["_ordre"] = intervalles.cat.codes
        messages.append(f"« {temps} » a trop de valeurs : regroupée en 30 intervalles pour le curseur.")
    else:
        donnees["Période"] = donnees[temps]
    ordre = "_ordre" if "_ordre" in donnees else "Période"
    taille = d["taille"]
    if d["couleur"]:
        # Une bulle par couleur et par période : moyenne de X et Y, taille = somme (ou nombre de lignes)
        groupes = donnees.groupby([ordre, "Période", d["couleur"]], observed=True) if ordre != "Période" else \
            donnees.groupby(["Période", d["couleur"]], observed=True)
        agregees = groupes.agg(**{d["x"]: (d["x"], "mean"), d["y"]: (d["y"], "mean"),
                                  "Nombre de lignes": (d["x"], "size"),
                                  **({taille: (taille, "sum")} if taille else {})}).reset_index()
        donnees = agregees
        taille = taille or "Nombre de lignes"
        messages.append(f"Une bulle par « {d['couleur']} » et par période : moyenne de « {d['x']} » et de « {d['y']} », "
                        f"taille = {'somme de « ' + d['taille'] + ' »' if d['taille'] else 'nombre de lignes'}.")
    else:
        donnees, info = echantillonner(donnees, MAX_POINTS["bulles"])
        messages += info
    donnees = donnees.sort_values(ordre)
    donnees["Période"] = donnees["Période"].astype(str)
    if donnees["Période"].nunique() > MAX_IMAGES:
        raise ErreurGraphique(f"Trop d'images pour le curseur ({donnees['Période'].nunique()}, maximum {MAX_IMAGES}).")
    if taille:
        donnees["Taille (affichée)"] = taille_affichee(donnees[taille].clip(lower=0))
    marge = lambda s: [s.min() - 0.05 * (s.max() - s.min() or 1), s.max() + 0.05 * (s.max() - s.min() or 1)]
    figure = px.scatter(donnees, x=d["x"], y=d["y"], animation_frame="Période", color=d["couleur"],
                        animation_group=d["couleur"], size="Taille (affichée)" if taille else None, size_max=45,
                        hover_data={taille: True, "Taille (affichée)": False} if taille else None,
                        range_x=marge(donnees[d["x"]]), range_y=marge(donnees[d["y"]]),
                        color_discrete_sequence=palette(d), opacity=0.8)
    return figure, messages


def figure_matrice(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    donnees, info = echantillonner(donnees, MAX_POINTS["matrice"])
    if d["couleur"]:
        donnees[d["couleur"]] = donnees[d["couleur"]].astype(str)
    figure = px.scatter_matrix(donnees, dimensions=d["colonnes"], color=d["couleur"],
                               color_discrete_sequence=palette(d) if d["couleur"] else [ROSE_NEON])
    figure.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=3, opacity=0.6))
    figure.update_layout(height=max(420, 150 * len(d["colonnes"])))
    return figure, messages + info


def figure_paralleles(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    donnees, info = echantillonner(donnees, MAX_POINTS["paralleles"])
    couleur = d["couleur"] or d["colonnes"][0]
    figure = px.parallel_coordinates(donnees, dimensions=d["colonnes"], color=couleur,
                                     color_continuous_scale=[[0, "#00E5FF"], [0.5, "#B388FF"], [1, ROSE_NEON]])
    messages.append(f"La couleur des traits suit « {couleur} ». Fais glisser sur un axe pour ne garder qu'une plage.")
    return figure, messages + info


def figure_densite(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    if d["z"]:
        # La surface vue de dessus : moyenne de Z dans chaque case de la même grille (calculée par pandas)
        grille = grille_surface(donnees, d["x"], d["y"], d["z"], "cases", d["finesse"])
        figure = go.Figure(go.Heatmap(x=grille["x"], y=grille["y"], z=grille["z"], colorbar=dict(title=d["z"]),
                                      colorscale=[[0, "#00E5FF"], [0.5, "#17171F"], [1, ROSE_NEON]],
                                      customdata=grille["nb"],
                                      hovertemplate=f"{d['x']} ≈ %{{x:.3g}}<br>{d['y']} ≈ %{{y:.3g}}<br>moyenne de "
                                                    f"{d['z']} = %{{z:.3g}}<br>%{{customdata}} ligne(s)<extra></extra>"))
        messages.append(f"Grille de {d['finesse']} × {d['finesse']} cases ; couleur = moyenne de « {d['z']} ».")
        messages += grille["messages"]
    else:
        donnees, info = echantillonner(donnees, MAX_POINTS["densite"])
        messages += info
        figure = go.Figure(go.Histogram2dContour(x=donnees[d["x"]], y=donnees[d["y"]], ncontours=14,
                                                 colorscale=[[0, "rgba(0,0,0,0)"], [0.4, "#6A1B9A"], [1, ROSE_NEON]],
                                                 contours=dict(coloring="fill", showlines=True),
                                                 colorbar=dict(title="Nombre de lignes"), name="Densité"))
        points, _ = echantillonner(donnees, 1500)
        figure.add_scatter(x=points[d["x"]], y=points[d["y"]], mode="markers", name="Points",
                           marker=dict(size=3, color="#FFFFFF", opacity=0.35))
    figure.update_xaxes(title=d["x"])
    figure.update_yaxes(title=d["y"])
    return figure, messages


def figure_radar(df, d):
    donnees, messages = lignes_completes(df, colonnes_de(d))
    frequentes = donnees[d["x"]].astype(str).value_counts()
    if len(frequentes) > MAX_CATEGORIES_RADAR:
        messages.append(f"{len(frequentes)} catégories : seules les {MAX_CATEGORIES_RADAR} plus fréquentes sont "
                        "comparées (au-delà, les polygones se superposent).")
    donnees[d["x"]] = donnees[d["x"]].astype(str)
    moyennes = donnees[donnees[d["x"]].isin(frequentes.index[:MAX_CATEGORIES_RADAR])].groupby(d["x"])[d["colonnes"]].mean()
    # Chaque axe ramené de 0 (plus petite moyenne) à 1 (plus grande) : les colonnes ont des unités différentes
    etendue = (moyennes.max() - moyennes.min()).replace(0, np.nan)
    echelle = ((moyennes - moyennes.min()) / etendue).fillna(0.5)
    figure = go.Figure()
    axes = d["colonnes"] + d["colonnes"][:1]           # on referme le polygone
    for numero, categorie in enumerate(moyennes.index):
        figure.add_scatterpolar(r=list(echelle.loc[categorie, axes]), theta=axes, fill="toself", name=str(categorie),
                                customdata=list(moyennes.loc[categorie, axes].round(3)),
                                line=dict(color=palette(d)[numero % len(palette(d))]), opacity=0.75,
                                hovertemplate="%{theta} : moyenne %{customdata}<extra>" + str(categorie) + "</extra>")
    figure.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], showticklabels=False,
                                                                             gridcolor="rgba(255,255,255,0.15)"),
                                    angularaxis=dict(gridcolor="rgba(255,255,255,0.15)")))
    messages.append("Chaque axe va de la plus petite moyenne (centre) à la plus grande (bord). Survole un point pour "
                    "lire la vraie moyenne.")
    return figure, messages


def texte_categorie(serie: pd.Series) -> pd.Series:
    """Catégories en texte ; un texte vide devient « (vide) » (Plotly prendrait « » pour un niveau absent)."""
    return serie.astype(str).str.strip().replace("", "(vide)")


def figure_hierarchie(df, d):
    colonnes, valeur = d["colonnes"], d["y"]
    donnees, messages = lignes_completes(df, colonnes + ([valeur] if valeur else []))
    for colonne in colonnes:
        donnees[colonne] = texte_categorie(donnees[colonne])
    if valeur:
        feuilles = donnees.groupby(colonnes)[valeur].sum().reset_index()
        negatives = int((feuilles[valeur] <= 0).sum())
        if negatives:
            messages.append(f"{negatives} groupe(s) de somme nulle ou négative ne peuvent pas avoir de surface : retirés.")
            feuilles = feuilles[feuilles[valeur] > 0]
    else:
        valeur = "Nombre de lignes"
        feuilles = donnees.groupby(colonnes).size().reset_index(name=valeur)
    if feuilles.empty:
        raise ErreurGraphique("Aucune valeur positive à représenter.")
    if len(feuilles) > MAX_FEUILLES:
        messages.append(f"{len(feuilles)} groupes : seuls les {MAX_FEUILLES} plus grands sont affichés.")
        feuilles = feuilles.nlargest(MAX_FEUILLES, valeur)
    fonction = px.treemap if d["type"] == "treemap" else px.sunburst
    figure = fonction(feuilles, path=colonnes, values=valeur, color=colonnes[0], color_discrete_sequence=palette(d))
    figure.update_traces(marker=dict(line=dict(color="#0B0B10", width=1)),
                         hovertemplate="<b>%{label}</b><br>" + valeur + " : %{value:,.4g}<br>%{percentRoot:.1%} du "
                                       "total<extra></extra>")
    return figure, messages


def figure_sankey(df, d):
    colonnes, valeur = d["colonnes"], d["y"]
    donnees, messages = lignes_completes(df, colonnes + ([valeur] if valeur else []))
    for colonne in colonnes:
        donnees[colonne] = texte_categorie(donnees[colonne])
        gardees = donnees[colonne].value_counts().index[:MAX_PAR_ETAPE_SANKEY]
        if donnees[colonne].nunique() > MAX_PAR_ETAPE_SANKEY:
            messages.append(f"« {colonne} » : les {MAX_PAR_ETAPE_SANKEY} valeurs les plus fréquentes sont gardées, "
                            "les autres sont regroupées dans « Autres ».")
            donnees.loc[~donnees[colonne].isin(gardees), colonne] = "Autres"
    if valeur and (donnees[valeur] < 0).any():
        messages.append("Les valeurs négatives ne peuvent pas faire un flux : elles sont ignorées.")
        donnees = donnees[donnees[valeur] >= 0]
    # Un nœud par (étape, valeur) : la même valeur peut apparaître à deux étapes
    noeuds = [(etape, v) for etape, colonne in enumerate(colonnes) for v in sorted(donnees[colonne].unique())]
    numero = {noeud: i for i, noeud in enumerate(noeuds)}
    sources, cibles, valeurs = [], [], []
    for etape in range(len(colonnes) - 1):
        a, b = colonnes[etape], colonnes[etape + 1]
        flux = donnees.groupby([a, b])[valeur].sum() if valeur else donnees.groupby([a, b]).size()
        for (va, vb), quantite in flux.items():
            if quantite > 0:
                sources.append(numero[(etape, va)])
                cibles.append(numero[(etape + 1, vb)])
                valeurs.append(float(quantite))
    couleurs = palette(d)
    figure = go.Figure(go.Sankey(
        node=dict(label=[v for _, v in noeuds], pad=14, thickness=16,
                  color=[couleurs[i % len(couleurs)] for i in range(len(noeuds))], line=dict(color="#0B0B10", width=1)),
        link=dict(source=sources, target=cibles, value=valeurs, color="rgba(255, 45, 149, 0.28)",
                  hovertemplate="%{source.label} → %{target.label} : %{value:,.4g}<extra></extra>")))
    messages.append(f"Épaisseur d'un flux = {'somme de « ' + valeur + ' »' if valeur else 'nombre de lignes'}.")
    return figure, messages


# ---------------------------------------------------------------------------
# L'alternative en 2D d'un graphique 3D
# ---------------------------------------------------------------------------

def alternative_2d(df: pd.DataFrame, definition: dict) -> tuple[dict, str]:
    """Une définition 2D qui montre la même chose sans perspective, et la phrase qui l'explique."""
    if definition["type"] == "nuage3d":
        couleur = definition.get("couleur")
        if couleur and role_colonne(df[couleur]) != "categorie":
            couleur = None
        return (definition_avancee(type="matrice", colonnes=[definition["x"], definition["y"], definition["z"]],
                                   couleur=couleur, palette=definition.get("palette", "Néon")),
                "La matrice montre les trois paires de colonnes de face : aucun point n'est caché par la perspective.")
    if definition["type"] == "surface":
        return (definition_avancee(type="densite", x=definition["x"], y=definition["y"], z=definition["z"],
                                   finesse=definition.get("finesse", FINESSE[2])),
                "La même grille vue de dessus : la couleur de chaque case est la moyenne de Z, sans perspective.")
    raise ErreurGraphique("Ce graphique est déjà en 2D.")
