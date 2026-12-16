# 📊 PyBI Studio

Application d'analyse de données inspirée de Power BI, pensée pour un
utilisateur qui ne sait pas programmer. Projet universitaire de Data Visualization.

**Stack :** Streamlit · pandas · Plotly · scikit-learn

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.

## Structure du projet

```
pybi-studio/
├── app.py                  # point d'entrée : configuration + menu (st.navigation)
├── assets/                 # logo, icône ; fleches.js (outils communs), guidage.js (« Montre-moi »), autopilote.js (chorégraphie)
├── vues/                   # une page = un script exécuté par st.navigation
│   ├── commun.py           # style néon (sans néon en thème clair), mémoire partagée, carte du dataset (pas une page)
│   ├── donnees.py          # import et aperçu des données (CSV, Excel, JSON avec aperçu de la structure)
│   ├── qualite.py          # diagnostic : score, problèmes, graphique des manquants
│   ├── preparation.py      # nettoyage étape par étape, historique, téléchargement
│   ├── visualisation.py    # graphiques (classiques ou 3D / multi-variables), filtres, KPI, corrélations, ajout au dashboard
│   ├── correlations.py     # onglet « Corrélations » : matrice, lien avec une cible, fuites, lien vers le ML (pas une page)
│   ├── graphiques_avances.py # réglages et aperçu des 10 graphiques 3D / multi-variables (pas une page)
│   ├── dashboard.py        # grille, édition, filtres globaux, sauvegarde, exports
│   ├── comparateur.py      # comparaison de deux datasets (colonnes, lignes, valeurs manquantes)
│   ├── data_story.py       # rapport automatique : points clés, reformulation IA, exports
│   ├── machine_learning.py # parcours guidé : cible (type de problème détecté, modifiable), colonnes, entraînement, équations w1, w2… et schémas, prédiction
│   ├── quiz.py             # quiz sur ses propres données : 3 niveaux, correction immédiate, score, « Montre-moi »
│   ├── autopilote.py       # Mode Autopilote : panneau, lecteur bleu fixé en bas, gestes rejoués, questions, avance automatique
│   ├── assistant_ia.py     # volet « Assistant IA » : clé Groq collée, testée, gardée en mémoire de session (pas une page)
│   └── guide.py            # panneau du guide (colonne de droite fixe) + exécution des actions
├── modules/                # logique pure, indépendante de l'interface
│   ├── chargement.py       # lecture CSV / Excel / JSON, détection séparateur et encodage
│   ├── json_import.py      # JSON et JSON Lines : chemins des enregistrements, aplatissement, listes, limites
│   ├── types_colonnes.py   # détection du type de chaque colonne
│   ├── qualite.py          # problèmes, score de qualité, méthode IQR
│   ├── preparation.py      # actions de nettoyage (étapes = dictionnaires), rejeu
│   ├── comparaison.py      # comparateur : calculs et phrases (sans Streamlit)
│   ├── recettes.py         # recettes : étapes sauvegardées en JSON, rejouées sur un autre fichier
│   ├── export.py           # export CSV / Excel
│   ├── graphiques.py       # 7 types de graphiques Plotly (définitions = dictionnaires)
│   ├── graphiques_avances.py # 10 graphiques 3D / multi-variables, grille de surface, surface de prédiction
│   ├── quiz.py             # questions générées depuis les données, réponses calculées par pandas / scikit-learn
│   ├── correlations.py     # force du lien 0-1 : Pearson / Spearman, η (êta), V de Cramér ; redondances, fuites
│   ├── filtres.py          # filtres catégories / plage / période
│   ├── kpi.py              # indicateurs (somme, moyenne...)
│   ├── dashboard.py        # disposition, sauvegarde JSON, export HTML autonome
│   ├── ml.py               # Machine Learning : type de problème, pipeline scikit-learn, 11 modèles (dont la régression polynomiale), verdict, prédiction
│   ├── lineaires.py        # équation de chaque modèle (b + w1 × x1 + …), régression simple / polynomiale ; alpha, chemin, descente de gradient
│   ├── simulation.py       # simulation « Et si ? » : cas de départ, écarts, effet d'une variable
│   ├── theme.py            # couleurs partagées + correspondances du thème clair
│   ├── story/              # Data Story (sans Streamlit)
│   │   ├── points.py       # points clés calculés par pandas + phrases écrites par des règles
│   │   ├── figures.py      # graphiques : Plotly (écran, HTML) et Matplotlib (PDF, PowerPoint)
│   │   ├── reformulation.py# reformulation IA facultative, chiffres vérifiés
│   │   └── exports.py      # HTML autonome, PDF (fpdf2), PowerPoint (python-pptx)
│   └── guide/              # mode guide (sans Streamlit)
│       ├── evenements.py   # journal des actions de l'utilisateur (chiffres calculés par pandas)
│       ├── autopilote.py   # but → scénario (IA validée ou règles), micro-étapes (gestes), lecteur (position, pause, vitesse)
│       ├── plan.py         # résumé du dataset, objectifs proposés, plan d'étapes, suggestions
│       ├── actions.py      # LISTE BLANCHE des actions + validation de chaque paramètre
│       ├── guidage.py      # « Montre-moi » : micro-étapes (cible, bulle, consigne, réussite)
│       ├── conversation.py # palette, couleurs des messages, découpage par étapes
│       ├── llm_groq.py     # appel à l'API Groq (JSON uniquement), gestion des erreurs
│       ├── mode_scripte.py # mode sans IA : commentaires, QCM, mini-cours (lexique)
│       └── moteur.py       # déroulement : but → plan → étapes → commentaires → questions
├── data/                   # datasets d'exemple
├── scripts/generer_exemples.py   # recrée les datasets d'exemple CSV / Excel
├── scripts/generer_exemples_json.py # recrée les 3 datasets d'exemple JSON
├── tests/                  # vérifications automatiques (une par étape)
└── .streamlit/config.toml  # thème sombre (rose néon) et thème clair (rose normal) : menu ⋮ → Settings
```

## Datasets d'exemple

| Fichier | Format | Contenu |
|---|---|---|
| `ventes.csv` | `;`, virgule décimale, encodage Windows | ventes de produits high-tech |
| `etudiants.csv` | `,`, UTF-8 | notes, présence, admission |
| `ingenierie.xlsx` | Excel | mesures de capteurs sur machines, pannes |
| `clients.json` | JSON, enveloppe `data.clients`, objets imbriqués | clients, adresses, achats (listes) |
| `capteurs.jsonl` | JSON Lines, types mélangés | mesures de capteurs, une ligne = un objet |
| `produits.json` | JSON « colonnes » (dictionnaire de listes), encodage Windows | catalogue de produits |

Chacun contient volontairement des défauts : valeurs manquantes, doublons, et selon le fichier
textes incohérents (« Bretagne » / « bretagne »), colonne constante, nombres écrits en texte,
valeurs aberrantes (âge de 120 ans, température de 250 °C).
Pour les recréer : `python scripts/generer_exemples.py` et `python scripts/generer_exemples_json.py`

## Vérifications

```bash
python tests/verifier_etape1.py
python tests/verifier_etape2.py
python tests/verifier_etape3_4.py
python tests/verifier_etape5.py
python tests/verifier_modeles.py    # KNN, Gradient Boosting, SVM : tous les modèles, réglages, cas limites
python tests/verifier_lineaires.py  # régularisation, équations w1, w2… recalculées, schémas simple / polynomial, descente de gradient
python tests/verifier_comparateur.py # comparateur : plusieurs paires, chiffres recalculés
python tests/verifier_recettes.py   # recettes de préparation (JSON, autre fichier, colonnes absentes)
python tests/verifier_story.py      # Data Story : chiffres recalculés indépendamment
python tests/verifier_simulation.py # onglet « Et si ? » (Admis, Panne)
python tests/verifier_guide.py      # avec une fausse IA : aucune clé ni internet nécessaire
python tests/verifier_guidage.py    # « Montre-moi » suivi flèche par flèche, plan B, retour sur une étape
python tests/verifier_autopilote.py # autopilote : 3 fichiers, IA simulée / sans IA, gestes, questions, Adopter / Annuler
python tests/verifier_json.py       # import JSON : formats, aplatissement recalculé, encodages, erreurs, toute l'appli
python tests/verifier_graphiques.py # graphiques 3D / multi-variables : grille recalculée, surface de prédiction, dashboard
python tests/verifier_quiz.py       # quiz : chaque bonne réponse recalculée à la main, règles des QCM, IA, page
python tests/verifier_correlations.py # type de problème, modèles pénalisés, corrélations recalculées à la main, guide, pages
python tests/verifier_assistant_ia.py # clé Groq : ordre de recherche, 401 / 429 / hors ligne simulés, effacement, aucune fuite
# Dans Chrome (nécessite playwright), application lancée sur le port 8599 :
python tests/verifier_autopilote_navigateur.py http://localhost:8599 captures/
```

## Assistant IA

L'application fonctionne **entièrement sans clé** (guide scripté, questions à choix multiples, textes écrits
par des règles). Pour activer l'assistant IA :

1. créer une clé gratuite sur [console.groq.com/keys](https://console.groq.com/keys) ;
2. la coller dans le volet **« Assistant IA (optionnel) »** de la barre latérale, puis cliquer sur
   **Tester et activer** (un seul petit appel à Groq vérifie la clé).

La clé n'est **pas enregistrée** : elle reste en mémoire pendant la session et disparaît quand on ferme ou
recharge la page (jamais écrite sur disque, ni dans le journal, ni dans une sauvegarde ou un export).
Le bouton **Effacer la clé** revient au mode sans IA.

Ordre de recherche de la clé : 1) clé collée dans l'application, 2) `.streamlit/secrets.toml`,
3) variable d'environnement `GROQ_API_KEY`, sinon mode sans IA.

## Mode guide et IA (facultative)

Le guide fonctionne **sans IA** (parcours scripté, questions à choix multiples).
Autre méthode pour activer l'IA Groq : copier `.streamlit/secrets.toml.example` en `.streamlit/secrets.toml`
(ce fichier est exclu de git) et y mettre sa clé :

```toml
GROQ_API_KEY = "votre_cle_ici"
# GROQ_MODELE = "llama-3.3-70b-versatile"   # facultatif
```

Seuls les noms de colonnes, leurs types, des statistiques, les étapes faites et les derniers
messages sont envoyés, jamais les lignes du fichier. L'IA répond en JSON ; toute action proposée
est validée par Python (liste blanche) avant d'être exécutée.

**Montre-moi** ouvre la bonne page et place une flèche bleu néon sur chaque élément à utiliser
(survol = explication). La réussite de chaque micro-étape est constatée par Python (valeur du widget
déclarée par la page, journal d'événements). Si un élément est introuvable, l'instruction écrite
s'affiche à la place (plan B). La conversation est découpée par étapes : cliquer sur le trait de fin
d'une étape passée permet d'y revenir.

## Avancement

- [x] Étape 1 — structure, thème, navigation, page Données
- [x] Étape 2 — qualité des données et préparation
- [x] Étapes 3 et 4 — visualisation, filtres, KPI, dashboard (sauvegarde JSON, export HTML)
- [x] Machine Learning (`python tests/verifier_etape5.py`)
- [x] Phase 3, nouveaux modèles — KNN, Gradient Boosting, SVM (`python tests/verifier_modeles.py`)
- [x] Phase 3, régularisation et coefficients — Ridge, Lasso, ElasticNet, descente de gradient (`python tests/verifier_lineaires.py`)
- [x] Phase 3, bloc A — mode guide (`python tests/verifier_guide.py`)
- [x] Phase 3, ajustements du guide — flèches, couleurs, étapes (`python tests/verifier_guidage.py`)
- [x] Phase 3, bloc B — Data Story et exports (`python tests/verifier_story.py`)
- [ ] Phase 3, bloc D — recettes faites (`python tests/verifier_recettes.py`), journal de bord à définir
- [x] Phase 3, mode Autopilote + autopilote visuel : flèche, bulle, clic, questions (`python tests/verifier_autopilote.py`)
- [x] Phase 3, bloc E — comparateur de datasets (`python tests/verifier_comparateur.py`)
- [x] Phase 3, bloc C — simulation « Et si ? » (`python tests/verifier_simulation.py`)
- [x] Phase 3, import JSON (`python tests/verifier_json.py`)
- [x] Phase 3, graphiques 3D et multi-variables (`python tests/verifier_graphiques.py`)
- [x] Phase 3, mode Quiz (`python tests/verifier_quiz.py`)
- [x] Type de problème détecté (classification / régression, modifiable), Ridge / Lasso / ElasticNet en logistique pénalisée, comparateur allégé, onglet Corrélations (`python tests/verifier_correlations.py`)
- [x] Clé Groq saisie dans l'application, en mémoire de session seulement (`python tests/verifier_assistant_ia.py`)
- [x] Thème clair / sombre (menu ⋮ → Settings)
