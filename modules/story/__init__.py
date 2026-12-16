"""
Data Story : rapport automatique à partir des données préparées.

- points.py         : les points clés, calculés par pandas, avec une phrase écrite par des règles
- figures.py        : dessin des graphiques (Plotly pour l'écran et le HTML, Matplotlib pour PDF et PowerPoint)
- reformulation.py  : reformulation facultative par l'IA Groq, chiffres vérifiés
- exports.py        : exports HTML autonome, PDF (fpdf2) et PowerPoint (python-pptx)

Aucun de ces fichiers ne dépend de Streamlit.
"""
