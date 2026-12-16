"""
Reformulation FACULTATIVE des phrases du rapport par l'IA Groq.

Règle : l'IA peut changer la tournure, jamais les chiffres.
- On ne lui envoie que les titres et les phrases déjà écrites (avec leurs chiffres), pas les données.
- Chaque phrase reformulée est contrôlée par Python : si elle contient un nombre absent de la
  phrase d'origine (ou un mot de calcul comme « double », « trois fois »), elle est refusée et la
  phrase d'origine est gardée.
- Si l'IA est absente ou en panne, le rapport reste celui des règles : rien ne dépend d'elle.
"""

import json
import re

from modules.guide.llm_groq import ErreurLLM
from modules.guide.plan import normaliser

# Nombres écrits en chiffres : 12 · 12,5 · 1 234,5 · 0.78 · -3 (les espaces séparent les milliers)
MOTIF_NOMBRE = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")
# Nombres écrits en lettres ou calculs déguisés : interdits s'ils ne sont pas dans la phrase d'origine
MOTS_DE_CALCUL = ["deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "cent", "mille",
                  "million", "milliard", "double", "triple", "moitie", "quart", "tiers", "dizaine", "centaine",
                  "fois plus", "fois moins"]

CONSIGNE = """Tu reformules les phrases d'un rapport de données pour qu'elles soient agréables à lire,
en français simple, pour des personnes qui ne sont pas statisticiennes.

Règles absolues :
- Garde EXACTEMENT les mêmes chiffres, écrits de la même façon. N'en ajoute aucun, n'en calcule aucun.
- N'écris aucun nombre en lettres et aucune comparaison chiffrée nouvelle (« double », « deux fois plus »...).
- Garde les noms de colonnes et de valeurs entre « ».
- Une phrase reformulée par phrase reçue, pas plus longue que l'originale + 30 mots.

Réponds UNIQUEMENT en JSON : {"message": "ok", "phrases": {"<cle>": "<phrase reformulée>", ...}}"""


def nombres(texte: str) -> set[float]:
    """Les nombres d'un texte, normalisés (« 1 234,5 » et « 1234.5 » donnent la même valeur)."""
    trouves = set()
    for brut in MOTIF_NOMBRE.findall(texte):
        propre = re.sub(r"[   ]", "", brut).replace(",", ".")
        trouves.add(round(float(propre), 6))
    return trouves


def mots_de_calcul(texte: str) -> set[str]:
    texte = normaliser(texte)
    # Mot entier (avec ou sans « s ») : « cent » est interdit, « centre » non
    return {mot for mot in MOTS_DE_CALCUL if re.search(rf"(?<!\w){mot}s?(?!\w)", texte)}


def verifier_phrase(originale: str, nouvelle) -> str | None:
    """Renvoie la raison du refus, ou None si la phrase reformulée est acceptable."""
    if not isinstance(nouvelle, str) or not nouvelle.strip():
        return "phrase vide"
    if len(nouvelle) > 2 * len(originale) + 200:
        return "phrase beaucoup trop longue"
    inventes = nombres(nouvelle) - nombres(originale)
    if inventes:
        return "chiffre(s) absent(s) de l'original : " + ", ".join(f"{v:g}" for v in sorted(inventes))
    calculs = mots_de_calcul(nouvelle) - mots_de_calcul(originale)
    if calculs:
        return "calcul ou nombre en lettres ajouté : " + ", ".join(sorted(calculs))
    return None


def reformuler(rapport: dict, llm) -> dict:
    """
    Demande à l'IA de reformuler l'aperçu et chaque point.
    Renvoie {"phrases": {cle: phrase acceptée}, "refus": [texte], "erreur": message ou None}.
    """
    blocs = [rapport["apercu"]] + rapport["points"]
    demande = [{"cle": b["cle"], "titre": b["titre"], "phrase": b["phrase"]} for b in blocs]
    messages = [{"role": "system", "content": CONSIGNE},
                {"role": "user", "content": json.dumps({"phrases": demande}, ensure_ascii=False)}]
    try:
        reponse = llm(messages)
    except ErreurLLM as erreur:
        return {"phrases": {}, "refus": [], "erreur": str(erreur)}

    proposees = reponse.get("phrases") if isinstance(reponse.get("phrases"), dict) else {}
    acceptees, refus = {}, []
    for bloc in blocs:
        if bloc["cle"] not in proposees:
            continue
        raison = verifier_phrase(bloc["phrase"], proposees[bloc["cle"]])
        if raison:
            refus.append(f"« {bloc['titre']} » : {raison} — phrase d'origine conservée.")
        else:
            acceptees[bloc["cle"]] = proposees[bloc["cle"]].strip()
    erreur = None if proposees else "L'IA n'a renvoyé aucune phrase : le texte d'origine est conservé."
    return {"phrases": acceptees, "refus": refus, "erreur": erreur}


def appliquer(rapport: dict, phrases: dict) -> dict:
    """Copie du rapport où les phrases acceptées remplacent celles des règles (marquées « reformule »)."""
    nouveau = {**rapport, "apercu": dict(rapport["apercu"]), "points": [dict(p) for p in rapport["points"]]}
    for bloc in [nouveau["apercu"]] + nouveau["points"]:
        if bloc["cle"] in phrases:
            bloc["phrase"], bloc["reformule"] = phrases[bloc["cle"]], True
    return nouveau
