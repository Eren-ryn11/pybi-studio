"""
Vérifications des ajustements du guide : « Montre-moi » avec flèches, conversation colorée et découpée par étapes.

Lancement (depuis la racine du projet) :  python tests/verifier_guidage.py

Le parcours complet est fait comme un utilisateur : à chaque micro-étape, le test fait EXACTEMENT ce que
la flèche désigne (choisir l'option, cliquer le bouton...), sans jamais utiliser « Fais-le pour moi ».
La flèche elle-même (JavaScript) est vérifiée dans le navigateur : voir tests/verifier_guidage_navigateur.py.
"""

import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "tests"))

from modules.guide import conversation, guidage, moteur, plan
from modules.guide.plan import PAGES
from verifier_etape3_4 import preparer
from verifier_guide import FICHIERS, brut, cliquer, guide, lancer, textes, textes_page, widget


def commence_par(texte: str, attendu: str) -> bool:
    """Même règle que assets/guidage.js."""
    texte = " ".join(texte.split())
    return texte == attendu or any(texte.startswith(attendu + suite) for suite in (" (", " ·", " —"))


def faire(app, etape: dict):
    """Fait ce que la flèche désigne, avec les widgets de la page (comme l'utilisateur)."""
    cible, reussite = etape["cible"], etape["reussite"]
    genre, libelle = cible["genre"], cible["libelle"]
    if genre == "page":
        app.switch_page(PAGES[reussite["page"]]["fichier"]).run()   # clic sur le lien du menu
    elif reussite["genre"] == "lu":
        cliquer(app, "C'est vu, suivant")
    elif genre == "bouton":
        cliquer(app, libelle)
    elif genre == "liste" and any(m.label == libelle for m in app.multiselect):
        widget(app.multiselect, libelle).set_value(reussite["valeur"]).run()
    elif genre == "liste":
        liste = widget(app.selectbox, libelle)
        # Le texte que la flèche cherchera dans la liste ouverte existe bien...
        assert any(commence_par(texte, cible["option"]) for texte in liste.options), (cible, liste.options)
        # ...et on choisit la valeur correspondante (le dernier champ réglé, si la page déclare un dictionnaire)
        valeur = reussite["valeur"]
        liste.set_value(list(valeur.values())[-1] if isinstance(valeur, dict) else valeur).run()
    elif genre == "choix":
        widget(app.radio, libelle).set_value(reussite["valeur"]).run()
    elif genre == "texte":
        widget(app.text_input, libelle).set_value(reussite["valeur"]).run()
    else:
        raise AssertionError(f"Micro-étape non prévue : {etape}")
    assert not app.exception, (etape, app.exception)


def suivre_les_fleches(app) -> int:
    """Suit le guidage jusqu'à « Étape terminée ». Renvoie le nombre de micro-étapes faites."""
    faites = 0
    while guide(app)["guidage"]:
        g = guide(app)["guidage"]
        position, numero = g["position"], g["numero"]
        indications = guidage.indications(g, app.session_state["page_ouverte"])
        assert indications, g
        # Les onglets et panneaux (« ecran ») se règlent dans le navigateur : AppTest affiche tout, on passe à la suite
        faire(app, indications[-1])
        faites += 1
        apres = guide(app)["guidage"]
        assert apres is None or apres["numero"] != numero or apres["position"] > position, \
            f"La flèche n'a pas avancé après : {indications[-1]['consigne']}"
        assert faites < 60
    return faites


def script_fleche(app) -> str:
    """Le HTML envoyé au navigateur pour la flèche (repère + script avec sa configuration)."""
    return next(str(h.proto.body) for h in app.get("html") if "pybi-guidage-ancre" in str(h.proto.body))


def repondre_question(app):
    g = guide(app)
    widget(app.radio, "Ta réponse").set_value(g["question"]["bonne"]).run()
    cliquer(app, "Valider ma réponse")


# ---------------------------------------------------------------------------
# 1) Micro-étapes : format et libellés
# ---------------------------------------------------------------------------

def verifier_micro_etapes():
    print("1) Micro-étapes : format, et libellés qui existent vraiment dans les pages")
    noms_pages = {p["titre"] for p in PAGES.values()}
    vus = 0
    for fichier in FICHIERS:
        df = brut(fichier)
        app = lancer(df, fichier)
        for numero in range(3):
            cliquer(app, "Recommencer") if guide(app)["phase"] != "inactif" else cliquer(app, "Démarrer une analyse")
            cliquer(app, "Non, aide-moi")
            cliquer(app, f"Objectif {numero + 1}")
            g = guide(app)
            etat = {"df": df, "journal": [], "exemples": FICHIERS, "historique": [], "dashboard": {"elements": []}}
            for etape in [e for e in g["plan"] if e["statut"] != "sautee"]:  # une étape sautée n'est jamais montrée
                action = moteur.action_pour_etape(g | {"plan": [dict(etape, statut="a_faire")]}, etape["cle"], etat)
                suivi = guidage.nouveau_guidage(etape["cle"], action, 0, 1)
                assert suivi and suivi["micro"], etape
                for m in suivi["micro"]:
                    assert set(m) == {"page", "cible", "explication", "consigne", "reussite"}
                    assert m["cible"]["libelle"] in guidage.ELEMENTS_INTERFACE or m["cible"]["libelle"] in noms_pages
                    assert m["explication"] and m["consigne"]
                    assert m["reussite"]["genre"] in ("widget", "evenement", "page", "lu", "ecran")
                    vus += 1
    print(f"   ✔ {vus} micro-étapes construites (3 objectifs × 3 datasets × toutes les étapes) : format complet, "
          "libellés connus")

    # Chaque libellé cité existe vraiment dans une page de l'application
    df = preparer(RACINE / "data" / "ventes.csv")  # avec une vraie colonne date (pour « Regrouper les dates par »)
    app = lancer(df, "ventes.csv")
    visibles = set()
    for page in PAGES.values():
        app.switch_page(page["fichier"]).run()
        visibles |= textes_page(app) | {m.label for m in app.metric}
    app.switch_page(PAGES["visualisation"]["fichier"]).run()
    widget(app.selectbox, "Axe X").set_value(next(c for c in df.columns if str(df[c].dtype).startswith("datetime"))).run()
    visibles |= textes_page(app)
    app.switch_page(PAGES["preparation"]["fichier"]).run()
    for operation in ["Valeurs manquantes", "Valeurs aberrantes", "Harmoniser les textes",
                      "Changer le type d'une colonne", "Renommer une colonne"]:
        widget(app.selectbox, "Opération").set_value(operation).run()
        if operation == "Valeurs aberrantes":  # le choix n'apparaît que pour une colonne qui a des aberrantes
            colonne = widget(app.selectbox, "Colonne")
            colonne.select_index(next(i for i, o in enumerate(colonne.options) if "(0 " not in o)).run()
        visibles |= textes_page(app)
    cliquer(app, "Démarrer une analyse")  # les boutons du guide
    visibles |= textes_page(app)
    absents = [l for l in guidage.ELEMENTS_INTERFACE if not any(commence_par(v.replace(":material/", "").split(": ")[-1], l)
                                                              or l in v for v in visibles)]
    # Boutons du guide affichés seulement à certains moments (vérifiés dans les parcours ci-dessous),
    # « Filtres globaux », visible seulement quand le dashboard contient des éléments (vérifié dans le parcours),
    # et « Force du lien avec la cible », visible seulement une fois une cible choisie (vérifié par verifier_correlations)
    guide_seulement = {"Remontre-moi cette étape", "Passer cette indication", "C'est vu, suivant",
                       "Arrêter le guidage", "Revenir à l'étape en cours", "Filtres globaux", "Fais-le pour moi",
                       "Étape suivante", "Montre-moi", "Force du lien avec la cible"}
    assert set(absents) <= guide_seulement, absents
    print(f"   ✔ les {len(guidage.ELEMENTS_INTERFACE) - len(absents)} libellés de pages cités par les flèches "
          "existent dans l'application")


# ---------------------------------------------------------------------------
# 2) Parcours complet avec « Montre-moi » sur chaque étape (sans IA)
# ---------------------------------------------------------------------------

def parcours_montre_moi(fichier: str, numero: int):
    app = lancer(brut(fichier), fichier)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    objectif = guide(app)["propositions"][numero]
    cliquer(app, f"Objectif {numero + 1}")
    micro_faites, guidages, tours = 0, 0, 0
    while guide(app)["phase"] != "termine":
        tours += 1
        assert tours < 60, textes(app)[-1500:]
        g = guide(app)
        if g["question"]:
            repondre_question(app)
            continue
        courante = next(e for e in g["plan"] if e["statut"] == "a_faire")
        cliquer(app, "Montre-moi")
        g = guide(app)
        assert g["guidage"] and g["guidage"]["etape"] == courante["cle"], textes(app)[-800:]
        premiere = g["guidage"]["micro"][0]
        if premiere["page"]:
            assert app.session_state["page_ouverte"] == premiere["page"]  # la bonne page est ouverte
        assert any("Guidage" in m.value and " sur " in m.value for m in app.markdown)  # carte du guidage affichée
        guidages += 1
        micro_faites += suivre_les_fleches(app)
        assert "**Étape terminée** : tu as fait l'action toi-même" in textes(app)

    g = guide(app)
    assert not any("Je m'en occupe" in m["texte"] for m in g["messages"])  # jamais « Fais-le pour moi »
    # Couleurs : chaque genre de message est présent
    genres = {m["genre"] for m in g["messages"]}
    assert {"guide", "utilisateur", "explication", "recap"} <= genres, genres
    # Un récapitulatif rouge par étape faite, rangé dans la partie de cette étape
    faites = [e for e in g["plan"] if e["statut"] == "fait"]
    for etape in faites:
        recaps = [m for m in g["messages"] if m["genre"] == "recap" and m["etape"] == etape["cle"]]
        if etape["cle"] != "chargement":  # déjà fait avant le plan
            assert recaps and "Récapitulatif" in recaps[-1]["texte"], etape
    # Découpage : une partie par étape, dans l'ordre du plan
    parties = conversation.decouper_par_etapes(g["messages"], g["plan"])
    ordre = [p["etape"] for p in parties]
    attendu = ["debut"] + [e["cle"] for e in g["plan"] if e["cle"] in ordre] + ["fin"]
    assert ordre == attendu, (ordre, attendu)
    assert sum(p["passee"] for p in parties) == len([e for e in faites if e["cle"] in ordre])
    print(f"   ✔ {fichier} — « {objectif['texte'][:60]} » : {guidages} « Montre-moi », {micro_faites} flèches suivies, "
          f"{len(parties)} parties ({' | '.join(ordre)})")
    return app


def verifier_parcours():
    print("2) Parcours complet avec « Montre-moi » sur chaque étape, sans IA (aucun « Fais-le pour moi »)")
    applications = {}
    for fichier, numero in [("ventes.csv", 0), ("ventes.csv", 1), ("etudiants.csv", 0), ("etudiants.csv", 2),
                            ("ingenierie.xlsx", 0), ("ingenierie.xlsx", 1)]:
        applications[(fichier, numero)] = parcours_montre_moi(fichier, numero)
    return applications


# ---------------------------------------------------------------------------
# 3) Plan B, rechargement, retour sur une étape passée
# ---------------------------------------------------------------------------

def demarrer(fichier="ventes.csv", numero=1):
    app = lancer(brut(fichier), fichier)
    cliquer(app, "Démarrer une analyse")
    cliquer(app, "Non, aide-moi")
    cliquer(app, f"Objectif {numero + 1}")
    return app


def verifier_plan_b():
    print("3) Plan B : élément introuvable ou action impossible à montrer")
    # a) Une flèche vers un élément qui n'existe pas : la carte affiche l'instruction écrite, rien ne plante
    app = demarrer()
    cliquer(app, "Montre-moi")
    g = guide(app)
    g["guidage"]["micro"].insert(g["guidage"]["position"], guidage.micro(
        app.session_state["page_ouverte"], "bouton", "Bouton inexistant", "…",
        "Descends jusqu'à **Bouton inexistant** et clique dessus.", guidage.evenement("evenement_inconnu")))
    app.run()
    assert not app.exception
    carte = " ".join(m.value for m in app.markdown)
    assert "Descends jusqu'à" in carte and "Bouton inexistant" in carte
    assert "Bouton inexistant" in script_fleche(app)   # envoyé au script de la flèche
    cliquer(app, "Passer cette indication")                               # on n'est jamais bloqué
    assert guide(app)["guidage"]["position"] >= 1 or guide(app)["guidage"] is None
    print("   ✔ élément inexistant : instruction écrite affichée dans le guide, « Passer cette indication » débloque")

    # b) Action impossible à découper : repère de la page (ou texte seul), sans erreur
    assert guidage.micro_etapes({"nom": "definir_filtre", "parametres": {}}) == []
    suivi = guidage.nouveau_guidage("visualisation", {"nom": "appliquer_etape_preparation", "parametres": {}}, 0, 1)
    assert suivi["micro"][0]["reussite"]["genre"] == "lu" and suivi["micro"][0]["cible"]["libelle"] == "Axe X"
    assert guidage.nouveau_guidage("etape_inconnue", None, 0, 1) is None
    print("   ✔ action incomplète → flèche sur le repère de la page ; étape inconnue → instructions écrites seules")

    # c) Le script ne reçoit jamais de quoi fermer sa balise <script> (nom de colonne piégé)
    piege = guidage.nouveau_guidage("preparation", {"nom": "appliquer_etape_preparation", "parametres": {
        "etape": {"action": "supprimer_colonne", "colonne": "</script><b>x"}}}, 0, 1)
    piege["position"] = 1  # la flèche est sur la liste « Colonne », dont l'option est le nom piégé
    app.session_state["guide"]["guidage"] = piege
    app.switch_page("vues/preparation.py").run()
    assert not app.exception
    html = script_fleche(app)
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert "\\u003c/script>\\u003cb>x" in script
    # Aucun « < » suivi d'une lettre ou de « / » dans le script : sinon DOMPurify (Streamlit) le supprimerait
    assert not re.search(r"<[/\w]", script), re.search(r".{30}<[/\w].{30}", script)
    print("   ✔ nom de colonne contenant « </script><b> » : échappé ; le script ne contient aucune balise écrite en texte")


def verifier_rechargement():
    print("4) Rechargement pendant un guidage : il reprend où il en était")
    app = demarrer("etudiants.csv", 0)
    while guide(app)["question"] or next(e for e in guide(app)["plan"] if e["statut"] == "a_faire")["cle"] != "preparation":
        repondre_question(app) if guide(app)["question"] else (cliquer(app, "Montre-moi"), suivre_les_fleches(app))
    cliquer(app, "Montre-moi")
    avant = dict(guide(app)["guidage"])
    config_avant = guidage.pour_le_navigateur(guide(app)["guidage"], "preparation")
    for _ in range(3):
        app.run()                                          # relances de Streamlit
        assert not app.exception
    app.switch_page("vues/qualite.py").run()               # l'utilisateur s'égare sur une autre page...
    indication = guidage.indications(guide(app)["guidage"], "qualite")
    assert indication[0]["cible"] == {"genre": "page", "libelle": "Préparation"}   # ...la flèche montre le menu
    faire(app, indication[0])                              # retour à Préparation par le menu
    apres = guide(app)["guidage"]
    assert apres["position"] == avant["position"] and apres["numero"] == avant["numero"]
    assert guidage.pour_le_navigateur(apres, "preparation") == config_avant
    suivre_les_fleches(app)
    print(f"   ✔ 3 relances + détour par la page Qualité : même position ({avant['position']}), même flèche ; "
          "le guidage se termine ensuite normalement")


def verifier_retour():
    print("5) Retour sur une étape passée, puis retour à l'étape en cours")
    app = demarrer("ventes.csv", 1)
    while next(e for e in guide(app)["plan"] if e["statut"] == "a_faire")["cle"] in ("qualite", "preparation") \
            or guide(app)["question"]:
        repondre_question(app) if guide(app)["question"] else (cliquer(app, "Montre-moi"), suivre_les_fleches(app))
    g = guide(app)
    courante = next(e for e in g["plan"] if e["statut"] == "a_faire")
    traits = [b for b in app.button if b.key and b.key.startswith("guide_trait_")]
    trait = next(b for b in traits if "Préparer les données" in b.label)
    trait.click().run()
    assert not app.exception
    g = guide(app)
    assert g["retour"] == "preparation" and g["etape_conversation"] == "preparation"
    assert g["messages"][-2]["genre"] == "recap"   # le récapitulatif de l'étape est rappelé
    assert any(b.label == "Remontre-moi cette étape" for b in app.button)

    # Question sur cette étape, sans IA : le guide répond avec le contexte de l'étape
    app.chat_input[0].set_value("Pourquoi cette étape était utile ?").run()
    reponse = [m for m in guide(app)["messages"] if m["genre"] == "explication"][-2]
    assert "Préparer les données" in reponse["texte"] and reponse["etape"] == "preparation"

    # Remontre-moi : la page Préparation se rouvre et le guidage de cette étape démarre
    cliquer(app, "Remontre-moi cette étape")
    g = guide(app)
    assert app.session_state["page_ouverte"] == "preparation" and g["guidage"]["etape"] == "preparation"
    assert g["retour"] == "preparation"
    # la dernière correction de l'étape est remontrée (même si elle ne changerait plus rien aux données)
    derniere = [e for e in app.session_state["journal"] if e["type"] == "etape_preparation"][-1]["details"]["etape"]
    attendues = [m["reussite"]["valeur"] for m in g["guidage"]["micro"] if m["reussite"]["genre"] == "widget"]
    assert attendues[0] == plan.OPERATIONS_PREPARATION[derniere["action"]], (attendues, derniere)
    assert "Appliquer** sera sans doute grisé" in g["messages"][-1]["texte"]
    cliquer(app, "Arrêter le guidage")

    # Retour à l'étape en cours
    cliquer(app, "Revenir à l'étape en cours")
    g = guide(app)
    assert g["retour"] is None and g["etape_conversation"] == courante["cle"]
    assert any(b.label == "Montre-moi" for b in app.button)
    parties = conversation.decouper_par_etapes(g["messages"], g["plan"])
    print(f"   ✔ clic sur « {trait.label} » → récap rappelé, question traitée dans le contexte, "
          f"« Remontre-moi » rouvre Préparation ; retour à « {courante['titre']} » ({len(parties)} parties)")


# ---------------------------------------------------------------------------
# 6) Couleurs
# ---------------------------------------------------------------------------

def verifier_couleurs():
    print("6) Conversation colorée")
    noms = {"Opération", "Appliquer", "Valeurs manquantes", "Région"}
    texte = conversation.mettre_en_forme("Dans **Opération**, choisis « Valeurs manquantes » pour « <b>x</b> », "
                                         "puis **Appliquer**. **But** : « Région » & co.", noms)
    assert '<strong class="pybi-element">Opération</strong>' in texte
    assert '« <span class="pybi-element">Valeurs manquantes</span> »' in texte
    assert "**But**" in texte and "&lt;b&gt;x&lt;/b&gt;" in texte and "&amp; co" in texte
    print("   ✔ noms d'éléments en bleu (gras ou guillemets), autres textes inchangés, HTML neutralisé")

    app = demarrer("etudiants.csv", 0)
    cliquer(app, "Montre-moi")
    styles = " ".join(str(h.proto.body) for h in app.get("html"))
    for genre, couleur in conversation.PALETTE_GUIDE.items():
        assert couleur in styles, genre
    print(f"   ✔ palette définie une fois et appliquée par le CSS : {conversation.PALETTE_GUIDE}")


if __name__ == "__main__":
    verifier_micro_etapes()
    verifier_couleurs()
    verifier_plan_b()
    verifier_rechargement()
    verifier_retour()
    verifier_parcours()
    print("\nToutes les vérifications du guidage sont passées ✅")
