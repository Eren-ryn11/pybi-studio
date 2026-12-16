"""
Le guide : un assistant qui accompagne l'utilisateur pendant toute l'analyse.

Ces modules ne dépendent PAS de Streamlit :
- evenements.py  : le journal de ce que fait l'utilisateur (étape appliquée, graphique ajouté...)
- plan.py        : résumé du dataset, objectifs proposés, plan d'étapes, actions conseillées
- actions.py     : la LISTE BLANCHE des actions que le guide peut demander, et leur validation
- mode_scripte.py: tout ce qui marche SANS IA (commentaires, questions, mini-cours, dashboard)
- llm_groq.py    : l'appel à l'IA Groq (réponse en JSON uniquement)
- moteur.py      : le chef d'orchestre de la conversation (IA si possible, sinon mode scripté)

L'interface (le panneau) est dans vues/guide.py.
"""
