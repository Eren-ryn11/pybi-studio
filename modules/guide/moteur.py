"""
Moteur du guide : il décide quoi dire et quelle action proposer.

Ce module ne dépend PAS de Streamlit.

L'état du guide est un simple dictionnaire (gardé par l'interface dans st.session_state) :
    phase : inactif -> question_but -> (saisie_but | choix_objectif | attente_donnees) -> en_cours -> termine
    messages, objectif, plan, question en attente, action proposée...

« app » est un dictionnaire qui décrit l'application à cet instant :
    {"df": DataFrame ou None, "journal": [...], "exemples": [...], "historique": [...],
     "dashboard": {...}, "resultats_ml": {...} ou None}

Chaque fonction met à jour le guide et renvoie éventuellement une action VALIDÉE à exécuter
(l'interface l'exécute avec les mêmes fonctions que les boutons des pages).

L'IA (llm) est facultative : llm(messages) -> dict, ou None. Si elle échoue,
le guide continue avec le mode scripté : l'application ne dépend jamais de l'IA.

Conversation découpée par étapes : chaque message est rattaché à guide["etape_conversation"],
l'étape dont on parle (l'étape en cours, ou une étape passée sur laquelle l'utilisateur est revenu).
"""

from modules.guide import evenements, guidage, mode_scripte
from modules.guide.actions import ACTIONS_AUTORISEES, ErreurAction, decrire_action, valider_action
from modules.guide.conversation import FIN
from modules.guide.llm_groq import ErreurLLM, construire_messages
from modules.guide.plan import (
    ETAPES, PAGES, action_suggeree, avancer_plan, colonnes_categories, colonnes_quantites, construire_plan, etape_courante,
    instructions_action, proposer_objectifs, resumer_dataset, suggestion_preparation, valider_objectif,
)
from modules.preparation import decrire_etape_sure


def nouveau_guide() -> dict:
    return {
        "phase": "inactif",
        "messages": [],          # {"role": "guide" | "utilisateur", "texte": "..."}
        "objectif": None,
        "propositions": [],      # 3 objectifs proposés quand l'utilisateur ne connaît pas son but
        "plan": [],
        "debut": 0,              # numéro du journal au démarrage de l'analyse
        "vu_jusqua": 0,          # dernier événement déjà commenté
        "question": None,        # question de compréhension en attente
        "annonce_en_attente": [],  # étapes terminées, annoncées après la réponse à la question
        "action_proposee": None, # action proposée par l'IA, en attente de confirmation
        "but_en_attente": None,  # but écrit avant d'avoir chargé des données
        "ia_active": True,
        "erreur_ia": None,
        "guidage": None,         # « Montre-moi » en cours : micro-étapes et position (voir guidage.py)
        "nb_guidages": 0,        # numéro du dernier guidage (chaque guidage a sa flèche)
        "etape_conversation": None,  # étape à laquelle appartiennent les nouveaux messages (None = début)
        "retour": None,          # étape passée sur laquelle l'utilisateur est revenu (None = étape en cours)
        "faits": {},             # étape -> actions faites pendant cette étape (pour le récapitulatif)
        "recaps": {},            # étape -> texte de son récapitulatif
        "dernier_envoi": None,   # copie du dernier message envoyé à l'IA (affichée par transparence)
    }


def dire(guide: dict, texte: str, role: str = "guide", genre: str | None = None):
    """
    Ajoute un message. genre (sa couleur) : guide, utilisateur, explication (réponses, cours) ou recap.
    Le message appartient à l'étape dont on parle en ce moment.
    """
    guide["messages"].append({"role": role, "texte": texte, "genre": genre or role,
                              "etape": guide.get("etape_conversation")})


# ---------------------------------------------------------------------------
# L'IA (facultative)
# ---------------------------------------------------------------------------

def contexte_ia(guide: dict, app: dict) -> dict:
    """Tout ce que l'IA reçoit. Des statistiques et des descriptions, jamais les lignes du fichier."""
    df = app["df"]
    resultats = app.get("resultats_ml")
    return {
        "donnees": resumer_dataset(df) if df is not None else None,
        "objectif": guide["objectif"],
        "plan": [{"etape": e["titre"], "statut": e["statut"]} for e in guide["plan"]],
        "etape_en_discussion": titre_etape(guide, guide.get("etape_conversation")),
        "etapes_preparation": [decrire_etape_sure(e) for e in app.get("historique", [])],
        "dashboard": [e["titre"] for e in app.get("dashboard", {}).get("elements", [])],
        "modele": evenements.details_modele(resultats) if resultats else None,
        "evenements_recents": [evenements.decrire(e) for e in app["journal"][-8:]],
        "fichiers_exemples": app.get("exemples", []),
    }


def demander_ia(guide: dict, llm, tache: str, app: dict, **infos) -> dict | None:
    """Pose une question à l'IA. Renvoie sa réponse JSON, ou None (pas d'IA, ou erreur)."""
    if llm is None or not guide["ia_active"]:
        return None
    contexte = contexte_ia(guide, app) | infos
    messages = construire_messages(tache, contexte, guide["messages"])
    guide["dernier_envoi"] = messages[1:]  # sans la consigne système (longue et toujours identique)
    try:
        reponse = llm(messages)
        guide["erreur_ia"] = None
        return reponse
    except ErreurLLM as erreur:
        if guide["erreur_ia"] != str(erreur):  # on ne répète pas le même avertissement
            dire(guide, f":material/cloud_off: {erreur} Je continue **sans IA**.")
        guide["erreur_ia"] = str(erreur)
        if erreur.code in ("cle_absente", "cle_refusee"):
            guide["ia_active"] = False  # inutile de réessayer sans clé valide
        return None


def ia_disponible(guide: dict, llm) -> bool:
    return llm is not None and guide["ia_active"]


def valider(action: dict, app: dict) -> dict:
    return valider_action(action, app["df"], app.get("exemples", []), mode_scripte.TERMES)


# ---------------------------------------------------------------------------
# 1) Le but
# ---------------------------------------------------------------------------

def demarrer(guide: dict, app: dict):
    """Bouton « Démarrer une analyse »."""
    ia_active = guide["ia_active"]
    guide.clear()
    guide.update(nouveau_guide(), ia_active=ia_active)
    guide["debut"] = guide["vu_jusqua"] = evenements.dernier_numero(app["journal"])
    guide["phase"] = "question_but"
    dire(guide, "Bonjour ! Je vais t'accompagner pas à pas. **Quel est le but de cette étude ? Le connais-tu ?**")


def exemple_de_but(df) -> str:
    """Un exemple de but construit avec les colonnes du fichier (aucun nom codé en dur)."""
    if df is None:
        return "« Comparer les ventes entre les régions »"
    categories, quantites = colonnes_categories(df), colonnes_quantites(df)
    if categories and quantites:
        return f"« Comparer {quantites[0]} selon {categories[0]} »"
    return f"« Comprendre la colonne {df.columns[0]} »"


def repondre_connait_but(guide: dict, connait: bool, app: dict):
    dire(guide, "Oui, je le connais." if connait else "Non, aide-moi à le trouver.", "utilisateur")
    if connait:
        guide["phase"] = "saisie_but"
        dire(guide, f"Super ! Écris ton but en une phrase dans le champ en bas, par exemple {exemple_de_but(app['df'])}.")
    elif app["df"] is None:
        guide["phase"] = "attente_donnees"
        dire(guide, "Pour te proposer des objectifs, j'ai besoin de données. Choisis un exemple ci-dessous, "
                    "ou importe ton fichier dans la page **Données**.")
    else:
        proposer(guide, app)


def proposer(guide: dict, app: dict):
    """3 objectifs concrets, calculés à partir du dataset (types, colonnes, statistiques pandas)."""
    guide["propositions"] = proposer_objectifs(app["df"])
    guide["phase"] = "choix_objectif"
    lignes = [f"**{i}.** {o['texte']}  \n_{o['pourquoi']}_" for i, o in enumerate(guide["propositions"], start=1)]
    dire(guide, "J'ai analysé ton fichier. Voici trois questions auxquelles il permet de répondre :\n\n"
                + "\n\n".join(lignes) + "\n\nLaquelle t'intéresse ?")


def fixer_but(guide: dict, texte: str, app: dict, llm, deja_ecrit: bool = False):
    """L'utilisateur a écrit son but : l'IA le traduit en objectif (sinon : mots-clés)."""
    if not deja_ecrit:
        dire(guide, texte, "utilisateur")
    if app["df"] is None:
        guide["but_en_attente"] = texte
        guide["phase"] = "attente_donnees"
        dire(guide, "Bien noté ! Charge maintenant des données (un exemple ci-dessous ou ton fichier dans la page "
                    "**Données**), et je construirai le plan.")
        return
    reponse = demander_ia(
        guide, llm, "interpreter_but : transforme le but de l'utilisateur en objectif. Réponds "
                    '{"message": "...", "objectif": {"type": "prediction|comparaison|evolution|relation|exploration", '
                    '"texte": "le but reformulé en question", "colonnes": ["colonnes concernées"], '
                    '"cible": "colonne à prédire ou null"}}', app, but=texte)
    objectif = valider_objectif(reponse.get("objectif"), app["df"]) if reponse else None
    intro = reponse["message"] if objectif else None
    if objectif is None:
        objectif = mode_scripte.interpreter_but(texte, app["df"])
    lancer_plan(guide, objectif, app, intro)


def choisir_objectif(guide: dict, index: int, app: dict):
    objectif = guide["propositions"][index]
    dire(guide, objectif["texte"], "utilisateur")
    lancer_plan(guide, objectif, app)


# ---------------------------------------------------------------------------
# 2) Le plan
# ---------------------------------------------------------------------------

def contexte_avancement(guide: dict, app: dict) -> dict:
    df = app["df"]
    courante = etape_courante(guide["plan"])
    preparation_terminee = False
    if df is not None and courante and courante["cle"] == "preparation":
        preparation_terminee = suggestion_preparation(df, guide["objectif"]) is None
    return {"donnees_chargees": df is not None, "preparation_terminee": preparation_terminee,
            "nb_elements_dashboard": len(app.get("dashboard", {}).get("elements", []))}


def texte_plan(plan: list[dict]) -> str:
    symboles = {"fait": ":material/check_circle:", "a_faire": ":material/radio_button_unchecked:",
                "sautee": ":material/skip_next:"}
    lignes = []
    for numero, etape in enumerate(plan, start=1):
        ligne = f"{symboles[etape['statut']]} {numero}. **{etape['titre']}**"
        if etape["statut"] == "sautee":
            ligne += f" — _sautée : {etape['raison']}_"
        lignes.append(ligne)
    return "  \n".join(lignes)


def lancer_plan(guide: dict, objectif: dict, app: dict, intro: str | None = None):
    guide["objectif"] = objectif
    guide["plan"] = construire_plan(objectif, app["df"])
    guide["phase"] = "en_cours"
    avancer_plan(guide["plan"], evenements.depuis(app["journal"], guide["debut"]), contexte_avancement(guide, app))
    dire(guide, (intro + "\n\n" if intro else "") + f"**Objectif :** {objectif['texte']}\n\n"
                f"**Mon plan :**  \n{texte_plan(guide['plan'])}")
    annoncer_etape(guide, app)


def action_etape(guide: dict, app: dict) -> dict | None:
    """L'action conseillée pour l'étape en cours, déjà validée (ou None)."""
    etape = etape_courante(guide["plan"])
    if etape is None:
        return None
    brute = action_suggeree(etape["cle"], app["df"], guide["objectif"], app.get("exemples", []),
                            app.get("dashboard", {}).get("elements", []))
    if brute is None:
        return None
    try:
        return valider(brute, app)
    except ErreurAction:
        return None


def annoncer_etape(guide: dict, app: dict):
    """Présente l'étape en cours avec des instructions concrètes (ou conclut l'analyse)."""
    etape = etape_courante(guide["plan"])
    guide["retour"] = None
    guide["etape_conversation"] = etape["cle"] if etape else FIN
    if etape is None:
        guide["phase"] = "termine"
        dire(guide, ":material/celebration: **Analyse terminée !** Tu as suivi toutes les étapes utiles pour "
                    f"répondre à : _{guide['objectif']['texte']}_. Tu peux exporter ton dashboard (page "
                    "**Dashboard**) ou me poser des questions.")
        return
    action = action_etape(guide, app)
    texte = f"**Étape : {etape['titre']}** — {etape['raison']}"
    if action:
        texte += f"\n\nJe te conseille : _{decrire_action(action)}_.\n\n{instructions_action(action)[1]}"
    texte += ("\n\nUtilise **Montre-moi** : j'ouvre la bonne page et des flèches te montrent où cliquer. "
              "Ou bien **Fais-le pour moi**.")
    dire(guide, texte)


def montre_moi(guide: dict, app: dict) -> dict | None:
    """
    Ouvre la bonne page et lance le guidage par flèches de l'étape en cours
    (ou de l'étape passée sur laquelle l'utilisateur est revenu). Renvoie l'action aller_a_la_page.
    Le texte complet est toujours écrit dans la conversation : c'est le plan B si une flèche ne s'affiche pas.
    """
    cle = guide["retour"] or (etape_courante(guide["plan"]) or {}).get("cle")
    if cle is None:
        return None
    action = action_pour_etape(guide, cle, app)
    if action:
        page, texte, _ = instructions_action(action)
    else:
        page = ETAPES[cle]["page"]
        texte = f"Va dans la page **{PAGES[page]['titre']}**."
    guide["nb_guidages"] += 1
    guide["guidage"] = guidage.nouveau_guidage(cle, action, evenements.dernier_numero(app["journal"]),
                                               guide["nb_guidages"])
    if guide["guidage"]:
        texte += ("\n\n:material/near_me: Suis les **flèches bleues** : survole une flèche pour savoir à quoi sert "
                  "l'élément. Si une flèche n'apparaît pas, l'instruction ci-dessus suffit.")
    if action and action.get("rejouee"):
        texte += ("\n\nC'est la dernière correction faite pendant cette étape. Les données sont déjà corrigées : "
                  "le bouton **Appliquer** sera sans doute grisé, mais tu vois le chemin.")
    dire(guide, f":material/pan_tool_alt: {texte}")
    return {"nom": "aller_a_la_page", "parametres": {"page": page}}


def action_pour_etape(guide: dict, cle: str, app: dict) -> dict | None:
    """
    L'action à montrer pour une étape. Étape en cours : l'action conseillée.
    Étape passée : l'action conseillée si elle existe encore, sinon la dernière action faite pendant l'étape
    (ex. la dernière correction de la préparation, pour la refaire).
    """
    courante = etape_courante(guide["plan"])
    if courante and courante["cle"] == cle:
        return action_etape(guide, app)
    brute = action_suggeree(cle, app["df"], guide["objectif"], app.get("exemples", []),
                            app.get("dashboard", {}).get("elements", [])) if app["df"] is not None or cle == "chargement" else None
    if brute is None and cle == "preparation":
        faites = [e for e in evenements.depuis(app["journal"], guide["debut"]) if e["type"] == "etape_preparation"]
        if faites:
            # Déjà validée quand elle a été appliquée. Elle sert seulement à MONTRER le chemin (« Montre-moi »
            # n'exécute rien) : on ne la revalide pas, car sur les données corrigées elle ne changerait plus rien.
            return {"nom": "appliquer_etape_preparation", "parametres": {"etape": faites[-1]["details"]["etape"]},
                    "rejouee": True}
    if brute is None:
        return None
    try:
        return valider(brute, app)
    except ErreurAction:
        return None


def suivre_guidage(guide: dict, etat: dict) -> bool:
    """
    Fait avancer les flèches d'après l'état de l'application (widgets déclarés par la page,
    page ouverte, journal). Renvoie True si quelque chose a changé (l'interface relance alors l'affichage).
    """
    if not guide.get("guidage"):
        return False
    if not guidage.avancer(guide["guidage"], etat):
        return False
    if guidage.termine(guide["guidage"]):
        finir_guidage(guide)
    return True


def finir_guidage(guide: dict):
    guide["guidage"] = None
    dire(guide, ":material/flag: **Étape terminée** : tu as fait l'action toi-même en suivant les flèches. Bravo !")


def passer_indication(guide: dict):
    """Bouton « Passer cette indication » (ou « C'est vu, suivant ») : on ne reste jamais bloqué."""
    guidage.passer(guide["guidage"])
    if guidage.termine(guide["guidage"]):
        finir_guidage(guide)


def arreter_guidage(guide: dict):
    guide["guidage"] = None
    dire(guide, "Guidage arrêté. Tu peux le relancer avec **Montre-moi**.")


def fais_le(guide: dict, app: dict) -> dict | None:
    """Exécute l'action conseillée pour l'étape en cours."""
    action = action_etape(guide, app)
    if action is None:
        dire(guide, "Il n'y a rien à faire automatiquement pour cette étape. Tu peux passer à la suivante.")
        return None
    dire(guide, f":material/bolt: Je m'en occupe : _{decrire_action(action)}_.")
    return action


def etape_suivante(guide: dict, app: dict):
    """L'utilisateur choisit de passer l'étape en cours."""
    etape = etape_courante(guide["plan"])
    if etape:
        etape["statut"] = "sautee"
        etape["raison"] = "passée à ta demande"
    guide["guidage"] = None
    guide["question"] = None
    guide["annonce_en_attente"] = []
    annoncer_etape(guide, app)


# ---------------------------------------------------------------------------
# 3) Réagir aux actions de l'utilisateur (journal d'événements)
# ---------------------------------------------------------------------------

def traiter_evenements(guide: dict, app: dict, llm) -> bool:
    """
    Commente les nouveaux événements du journal, pose la question de compréhension,
    et fait avancer le plan. Renvoie True si quelque chose a changé.
    """
    nouveaux = evenements.depuis(app["journal"], guide["vu_jusqua"])
    if not nouveaux or guide["phase"] == "inactif":
        return False
    guide["vu_jusqua"] = evenements.dernier_numero(app["journal"])

    # Données chargées pendant qu'on les attendait : on reprend la conversation
    if guide["phase"] == "attente_donnees" and app["df"] is not None:
        if guide["but_en_attente"]:
            but, guide["but_en_attente"] = guide["but_en_attente"], None
            fixer_but(guide, but, app, llm, deja_ecrit=True)
        else:
            proposer(guide, app)
        return True
    if guide["phase"] not in ("en_cours", "termine"):
        return False

    a_commenter = [e for e in nouveaux if e["type"] in evenements.EVENEMENTS_A_COMMENTER][-5:]
    if a_commenter:
        commenter(guide, a_commenter, app, llm)

    terminees = avancer_plan(guide["plan"], evenements.depuis(app["journal"], guide["debut"]),
                             contexte_avancement(guide, app))
    if terminees:
        guide["annonce_en_attente"] = [etape["titre"] for etape in terminees]
        if not guide["question"]:  # s'il y a une question, on annoncera la suite après la réponse
            annoncer_suite(guide, app)
    return True


def annoncer_suite(guide: dict, app: dict):
    """Récapitulatif de chaque étape terminée (dans sa partie de la conversation), puis l'étape suivante."""
    for titre in guide["annonce_en_attente"]:
        etape = next((e for e in guide["plan"] if e["titre"] == titre), None)
        if etape:
            guide["etape_conversation"] = etape["cle"]
            guide["recaps"][etape["cle"]] = recapitulatif(guide, etape)
            dire(guide, guide["recaps"][etape["cle"]], genre="recap")
        else:
            dire(guide, f":material/check_circle: Étape terminée : **{titre}**.", genre="recap")
    guide["annonce_en_attente"] = []
    annoncer_etape(guide, app)


def recapitulatif(guide: dict, etape: dict) -> str:
    """Ce qui a été fait pendant l'étape et pourquoi (les chiffres viennent du journal, donc de pandas)."""
    faits = guide["faits"].get(etape["cle"], [])
    lignes = [f":material/check_circle: Étape terminée : **{etape['titre']}**.",
              f"**Récapitulatif** — but : {etape['raison']}"]
    lignes += [f"- {fait}" for fait in faits[-5:]] or ["- Étape faite en consultant la page."]
    return "  \n".join(lignes[:2]) + "\n\n" + "\n".join(lignes[2:])


def titre_etape(guide: dict, cle: str | None) -> str | None:
    return next((e["titre"] for e in guide["plan"] if e["cle"] == cle), None)


# ---------------------------------------------------------------------------
# Revenir sur une étape passée (clic sur son trait de fin dans la conversation)
# ---------------------------------------------------------------------------

def revenir_a_etape(guide: dict, cle: str):
    """La conversation repart dans le contexte de cette étape ; l'étape en cours n'est pas oubliée."""
    titre = titre_etape(guide, cle)
    if titre is None:
        return
    guide["retour"] = cle
    guide["guidage"] = None
    guide["etape_conversation"] = cle
    dire(guide, f":material/history: On revient sur l'étape **{titre}**.")
    if cle in guide["recaps"]:
        dire(guide, guide["recaps"][cle], genre="recap")
    dire(guide, "Pose-moi une question sur cette étape, ou clique sur **Remontre-moi cette étape** pour refaire "
                "l'action avec les flèches. **Revenir à l'étape en cours** te ramène où tu en étais.")


def revenir_au_present(guide: dict, app: dict):
    guide["guidage"] = None
    annoncer_etape(guide, app)  # remet la conversation sur l'étape en cours et la présente à nouveau


def repondre_sur_etape(guide: dict, cle: str) -> str:
    """Sans IA, une question pendant un retour : on rappelle le but et ce qui a été fait (déjà calculé)."""
    etape = next(e for e in guide["plan"] if e["cle"] == cle)
    faits = guide["faits"].get(cle, [])
    texte = f":material/info: Sur l'étape **{etape['titre']}** : {etape['raison']}"
    if faits:
        texte += "\n\nCe qui a été fait :\n" + "\n".join(f"- {fait}" for fait in faits[-5:])
    return texte


def commenter(guide: dict, a_commenter: list[dict], app: dict, llm):
    """Les faits (chiffres pandas), puis l'avis du guide, puis la question de compréhension."""
    descriptions = [evenements.decrire(e) for e in a_commenter]
    guide["faits"].setdefault(guide["etape_conversation"] or "debut", []).extend(descriptions)
    faits = "  \n".join(f":material/push_pin: {d}" for d in descriptions)
    reponse = demander_ia(
        guide, llm, "commenter : en 2 phrases, dis si ces actions sont un bon choix ou un choix discutable pour "
                    "l'objectif, et pourquoi. Ne cite pas de chiffres. Réponds {\"message\": \"...\", \"action\": null}",
        app, actions=[{"description": evenements.decrire(e), "details": e["details"]} for e in a_commenter])
    if reponse:
        avis = reponse["message"]
    else:
        avis = " ".join(mode_scripte.commenter(e, guide["objectif"], app["df"]) for e in a_commenter)
    dire(guide, f"{faits}\n\n{avis}")

    dernier = a_commenter[-1]
    question = mode_scripte.question_comprehension(dernier)
    if question:
        # Avec l'IA (et si elle vient de répondre) : réponse libre ; sinon : choix multiples
        question["libre"] = ia_disponible(guide, llm) and guide["erreur_ia"] is None
        guide["question"] = question
        dire(guide, f"**{question['question']}**")


def repondre_question(guide: dict, app: dict, llm, texte: str | None = None, index: int | None = None):
    """Évalue la réponse (choix multiple, ou texte libre évalué par l'IA ou par mots-clés)."""
    question = guide["question"]
    if index is not None:
        dire(guide, question["choix"][index], "utilisateur")
        _, avis = mode_scripte.evaluer_choix(question, index)
    else:
        dire(guide, texte, "utilisateur")
        reponse = demander_ia(
            guide, llm, "evaluer : l'utilisateur explique le but de l'action. Félicite-le si c'est juste, corrige "
                        "simplement sinon. Réponds {\"message\": \"...\", \"evaluation\": \"juste|partiel|faux\"}",
            app, action=evenements.decrire(question["evenement"]), bonne_reponse=question["choix"][question["bonne"]],
            reponse_utilisateur=texte)
        if reponse and reponse.get("evaluation") in ("juste", "partiel", "faux"):
            avis = reponse["message"]
        else:
            _, avis = mode_scripte.evaluer_libre(question, texte)
    dire(guide, avis, genre="explication")
    guide["question"] = None
    if guide["annonce_en_attente"]:
        annoncer_suite(guide, app)


def passer_question(guide: dict, app: dict):
    guide["question"] = None
    dire(guide, "D'accord, on continue.")
    if guide["annonce_en_attente"]:
        annoncer_suite(guide, app)


# ---------------------------------------------------------------------------
# 4) Le chat libre : professeur, dashboard en une phrase, questions
# ---------------------------------------------------------------------------

def expliquer(guide: dict, terme: str, texte: str, app: dict):
    """Mode professeur : le mini-cours est TOUJOURS rédigé par Python (chiffres exacts)."""
    dire(guide, ":material/school: " + mode_scripte.cours(terme, texte, app["df"], guide["objectif"],
                                                         app.get("resultats_ml")), genre="explication")


def message_utilisateur(guide: dict, texte: str, app: dict, llm) -> dict | None:
    """Un message écrit dans le chat. Renvoie l'action à exécuter tout de suite (ou None)."""
    texte = texte.strip()[:1000]
    if not texte:
        return None
    if guide["phase"] == "saisie_but" or (guide["phase"] == "question_but" and len(texte) > 15):
        fixer_but(guide, texte, app, llm)
        return None
    if guide["question"] and guide["question"].get("libre"):
        repondre_question(guide, app, llm, texte=texte)
        return None

    intention = mode_scripte.detecter_intention(texte)
    if intention == "explication":
        dire(guide, texte, "utilisateur")
        expliquer(guide, mode_scripte.trouver_terme(texte), texte, app)
        return None
    if intention == "dashboard":
        dire(guide, texte, "utilisateur")
        return dashboard_en_une_phrase(guide, texte, app, llm)
    if guide["phase"] in ("en_cours", "termine") and intention in ("faire", "montrer", "suivant"):
        dire(guide, texte, "utilisateur")
        if intention == "faire":
            return fais_le(guide, app)
        if intention == "montrer":
            return montre_moi(guide, app)
        etape_suivante(guide, app)
        return None

    dire(guide, texte, "utilisateur")
    reponse = demander_ia(guide, llm, "discuter : réponds à la question de l'utilisateur. Propose une action de la "
                                      "liste si elle l'aide.", app, question=texte)
    if reponse is None:
        if guide["retour"]:
            dire(guide, repondre_sur_etape(guide, guide["retour"]), genre="explication")
        dire(guide, mode_scripte.AIDE_SANS_IA, genre="explication")
        return None
    return traiter_action_ia(guide, reponse, app, texte)


def traiter_action_ia(guide: dict, reponse: dict, app: dict, texte: str = "") -> dict | None:
    """
    Le message de l'IA est affiché ; son action est VALIDÉE par Python.
    Navigation et explication : exécutées tout de suite. Le reste : proposé, avec confirmation.
    """
    dire(guide, reponse["message"], genre="explication")
    action = reponse.get("action")
    if not action:
        return None
    try:
        action = valider(action, app)
    except ErreurAction as erreur:
        dire(guide, f":material/block: Action refusée : {erreur}")
        return None
    if action["nom"] == "expliquer_terme":
        expliquer(guide, action["parametres"]["terme"], texte, app)
        return None
    if not ACTIONS_AUTORISEES[action["nom"]]["modifie"]:
        return action
    guide["action_proposee"] = action
    return None


def confirmer_action(guide: dict, accepte: bool) -> dict | None:
    action, guide["action_proposee"] = guide["action_proposee"], None
    if action is None:
        return None
    if not accepte:
        dire(guide, "D'accord, je ne fais rien.")
        return None
    dire(guide, f":material/bolt: C'est parti : _{decrire_action(action)}_.")
    return action


def dashboard_en_une_phrase(guide: dict, phrase: str, app: dict, llm) -> dict | None:
    """L'utilisateur décrit le dashboard voulu : l'IA (sinon les règles) choisit graphiques et KPI."""
    if app["df"] is None:
        dire(guide, "Charge d'abord des données pour que je puisse construire un dashboard.")
        return None
    reponse = demander_ia(guide, llm, "dashboard : construis le dashboard demandé avec l'action construire_dashboard.",
                          app, demande=phrase)
    action = reponse.get("action") if reponse else None
    if not (isinstance(action, dict) and action.get("nom") == "construire_dashboard"):
        action = {"nom": "construire_dashboard",
                  "parametres": mode_scripte.dashboard_depuis_phrase(phrase, app["df"], guide["objectif"])}
    try:
        action = valider(action, app)
    except ErreurAction as erreur:
        dire(guide, f":material/block: Je n'ai pas pu construire ce dashboard : {erreur}")
        return None
    refus = action["parametres"]["refus"]
    dire(guide, f":material/dashboard: Je construis : _{decrire_action(action)}_."
                + ("  \n" + "  \n".join(refus) if refus else ""))
    return action
