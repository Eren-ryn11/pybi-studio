"""
Appel à l'IA Groq (API gratuite, compatible OpenAI).

Ce module ne dépend PAS de Streamlit.

Règles de sécurité :
- la clé API est cherchée dans cet ordre (choisir_cle) : 1) clé collée dans l'application (mémoire de la
  session seulement, jamais écrite sur disque), 2) .streamlit/secrets.toml, 3) variable d'environnement
  GROQ_API_KEY ; sinon : mode sans IA. Elle n'est jamais écrite dans le code ni dans un message d'erreur ;
- on n'envoie que des noms de colonnes, des types et des statistiques, jamais les lignes du fichier ;
- l'IA doit répondre UNIQUEMENT en JSON : {"message": "...", "action": {...} ou null} ;
- sa réponse n'est jamais exécutée telle quelle : l'action passe par actions.valider_action.

Toutes les erreurs deviennent une ErreurLLM avec un message clair et un code
("cle_absente", "reseau", "limite", "cle_refusee", "json", "service") :
le guide passe alors en mode sans IA pour ce message.
"""

import json

import requests

from modules.guide.actions import ACTIONS_AUTORISEES


URL_GROQ = "https://api.groq.com/openai/v1/chat/completions"
URL_MODELES = "https://api.groq.com/openai/v1/models"   # appel minimal pour tester une clé (ne consomme rien)
DELAI_TEST = 10         # secondes pour le test de la clé
MODELE_PAR_DEFAUT = "llama-3.3-70b-versatile"   # modèle gratuit ; modifiable dans secrets.toml (GROQ_MODELE)
DELAI_MAX = 20          # secondes : au-delà, on abandonne et on passe en mode sans IA
MAX_MESSAGES_HISTORIQUE = 8
MAX_CARACTERES_MESSAGE = 500


class ErreurLLM(Exception):
    """Erreur de l'IA. code : cle_absente, reseau, limite, cle_refusee, json, service."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


# D'où vient la clé active (affiché dans le volet « Assistant IA »)
SOURCES = {"session": "clé collée dans l'application", "secrets": "fichier .streamlit/secrets.toml",
           "environnement": "variable d'environnement GROQ_API_KEY"}


def choisir_cle(cle_session: str | None, secrets, environnement) -> tuple[str | None, str, str | None]:
    """
    La clé à utiliser, dans l'ordre : 1) collée dans l'app, 2) secrets.toml, 3) variable d'environnement.
    secrets : st.secrets (ou un dictionnaire) ; environnement : os.environ (ou un dictionnaire).
    Renvoie (clé ou None, modèle, source ou None).
    """
    cle_secrets, modele = lire_configuration(secrets)
    for cle, source in [(cle_session, "session"), (cle_secrets, "secrets"),
                        (environnement.get("GROQ_API_KEY"), "environnement")]:
        if cle and cle.strip():
            return cle.strip(), modele, source
    return None, modele, None


def tester_cle(cle: str, envoyer=None) -> None:
    """
    UN appel minimal à Groq (la liste des modèles : ne consomme aucun quota de texte) pour vérifier la clé.
    Ne renvoie rien si la clé marche ; sinon lève ErreurLLM avec un message clair (sans jamais la clé).
    envoyer : la fonction d'envoi HTTP (remplacée par une fausse fonction dans les tests).
    """
    if not cle or not cle.strip():
        raise ErreurLLM("Collez d'abord une clé Groq dans le champ.", "cle_absente")
    envoyer = envoyer or requests.get
    try:
        reponse = envoyer(URL_MODELES, headers={"Authorization": f"Bearer {cle.strip()}"}, timeout=DELAI_TEST)
    except requests.Timeout:
        raise ErreurLLM(f"Groq n'a pas répondu en {DELAI_TEST} secondes : réessayez.", "reseau")
    except requests.RequestException:
        raise ErreurLLM("Impossible de joindre Groq : vérifiez votre connexion internet.", "reseau")
    if reponse.status_code in (401, 403):
        raise ErreurLLM("Clé invalide : Groq l'a refusée. Vérifiez que vous l'avez copiée en entier.", "cle_refusee")
    if reponse.status_code == 429:
        raise ErreurLLM("Limite d'utilisation gratuite de Groq atteinte : réessayez dans une minute.", "limite")
    if reponse.status_code >= 400:
        raise ErreurLLM(f"Le service Groq a renvoyé une erreur ({reponse.status_code}) : réessayez plus tard.",
                        "service")


def lire_configuration(secrets) -> tuple[str | None, str]:
    """Lit la clé et le modèle dans les secrets (un dictionnaire, ou st.secrets). Renvoie (clé ou None, modèle)."""
    try:
        cle = secrets.get("GROQ_API_KEY")
        modele = secrets.get("GROQ_MODELE") or MODELE_PAR_DEFAUT
    except Exception:  # pas de fichier secrets.toml du tout
        return None, MODELE_PAR_DEFAUT
    return (cle or None), modele


def consigne_systeme() -> str:
    """Les règles données à l'IA, avec la liste blanche des actions."""
    actions = "\n".join(f"- {nom} : {infos['description']} Paramètres : {infos['parametres']}"
                        for nom, infos in ACTIONS_AUTORISEES.items())
    return f"""Tu es le guide de PyBI Studio, une application d'analyse de données pour des personnes qui ne savent
pas programmer. Tu tutoies l'utilisateur, en français simple, en 80 mots maximum.

Tu réponds UNIQUEMENT avec un objet JSON valide, sans texte autour :
{{"message": "ton texte", "action": null}}
ou {{"message": "ton texte", "action": {{"nom": "...", "parametres": {{...}}}}}}
Selon la tâche, tu ajoutes aussi "objectif" ou "evaluation" (la tâche te le dira).

Actions autorisées (AUCUNE autre, jamais de code) :
{actions}

Règles :
- N'utilise que les colonnes du contexte, avec leur nom exact.
- N'invente JAMAIS de chiffre : cite seulement les chiffres présents dans le contexte. Pour une explication
  chiffrée, utilise l'action expliquer_terme (l'application calcule la vraie valeur).
- Une seule action à la fois, seulement si elle aide vraiment l'utilisateur.
- Tu ne vois jamais les lignes du fichier, seulement des statistiques."""


def tronquer_historique(messages: list[dict]) -> list[dict]:
    """Les derniers échanges seulement, chacun raccourci (moins de données envoyées, moins de coût)."""
    recents = messages[-MAX_MESSAGES_HISTORIQUE:]
    return [{"role": "assistant" if m["role"] == "guide" else "user", "content": m["texte"][:MAX_CARACTERES_MESSAGE]}
            for m in recents]


def construire_messages(tache: str, contexte: dict, historique: list[dict]) -> list[dict]:
    """Ce qui est réellement envoyé : consigne + historique tronqué + tâche et contexte (statistiques)."""
    demande = json.dumps({"tache": tache, "contexte": contexte}, ensure_ascii=False, default=str)
    return [{"role": "system", "content": consigne_systeme()}, *tronquer_historique(historique),
            {"role": "user", "content": demande}]


def lire_json(texte: str) -> dict:
    """Transforme le texte de l'IA en dictionnaire ; il doit contenir au moins "message"."""
    texte = texte.strip()
    if texte.startswith("```"):  # certains modèles entourent le JSON de ```json ... ```
        texte = texte.strip("`").removeprefix("json").strip()
    try:
        reponse = json.loads(texte)
    except json.JSONDecodeError:
        debut, fin = texte.find("{"), texte.rfind("}")
        try:
            reponse = json.loads(texte[debut:fin + 1]) if 0 <= debut < fin else None
        except json.JSONDecodeError:
            reponse = None
    if not isinstance(reponse, dict) or not isinstance(reponse.get("message"), str):
        raise ErreurLLM("L'IA a répondu dans un format inattendu (JSON invalide).", "json")
    return reponse


def appeler_groq(messages: list[dict], cle: str | None, modele: str = MODELE_PAR_DEFAUT, envoyer=requests.post) -> dict:
    """
    Envoie la conversation à Groq et renvoie la réponse JSON (dictionnaire).
    envoyer : la fonction d'envoi HTTP (remplacée par une fausse fonction dans les tests).
    """
    if not cle:
        raise ErreurLLM("Aucune clé API Groq : collez-en une dans le volet « Assistant IA » de la barre latérale.",
                        "cle_absente")
    try:
        reponse = envoyer(
            URL_GROQ,
            headers={"Authorization": f"Bearer {cle}", "Content-Type": "application/json"},
            json={"model": modele, "messages": messages, "temperature": 0.3, "max_tokens": 700,
                  "response_format": {"type": "json_object"}},
            timeout=DELAI_MAX,
        )
    except requests.Timeout:
        raise ErreurLLM(f"L'IA n'a pas répondu en {DELAI_MAX} secondes.", "reseau")
    except requests.RequestException:
        raise ErreurLLM("Impossible de joindre l'IA Groq : vérifie ta connexion internet.", "reseau")

    if reponse.status_code == 429:
        raise ErreurLLM("Limite d'utilisation gratuite de Groq atteinte : réessaie dans une minute.", "limite")
    if reponse.status_code in (401, 403):
        raise ErreurLLM("La clé API Groq est refusée : vérifie-la dans le volet « Assistant IA » (ou secrets.toml).",
                        "cle_refusee")
    if reponse.status_code >= 400:
        raise ErreurLLM(f"Le service Groq a renvoyé une erreur ({reponse.status_code}).", "service")
    try:
        texte = reponse.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ErreurLLM("Réponse de Groq illisible.", "json")
    return lire_json(texte)


def client_groq(cle: str | None, modele: str = MODELE_PAR_DEFAUT):
    """Renvoie une fonction llm(messages) -> dict, utilisée par le moteur du guide."""
    return lambda messages: appeler_groq(messages, cle, modele)
