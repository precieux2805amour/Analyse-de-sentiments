# CLAUDE.md — Projet d'application en Data Mining : Analyse de sentiments en français

## Contexte académique

- EC : Projet d'application en Data Mining — Master IG/ID, ENEAM/UAC, année 2025-2026
- Sujet choisi : **Système d'analyse de sentiments et d'opinions** (option 1 du cahier des charges)
- Exigences du sujet :
  - Application **graphique** (vraie interface, pas de script console)
  - Langage : **Python** (choix arrêté, écosystème NLP français supérieur à Java)
  - Doit analyser : phrases isolées, textes longs, et données issues de réseaux sociaux, **en français**
  - Doit illustrer les **deux approches** du cours : approche lexique ET approche Machine Learning
- Livrables : application fonctionnelle + rapport + soutenance. Le rapport doit justifier chaque choix méthodologique.

## Décisions techniques arrêtées (ne pas remettre en cause sans demander)

| Composant | Choix | Justification |
|---|---|---|
| Langage | Python 3.11+ | Écosystème NLP français |
| Interface graphique | **Flet** (basé Flutter) | UI moderne, l'utilisateur est web designer (VueJS/NuxtJS) fan d'animations et d'UI soignées — soigner le design |
| Prétraitement | spaCy `fr_core_news_sm` (lemmatisation, tokens) + regex (URLs, mentions, émojis) | Standard pour le français |
| Moteur lexique | Lexique FEEL + textblob-fr | Transparent, explicable |
| Moteur ML principal | **TF-IDF + LogisticRegression (scikit-learn) entraîné sur Allociné** | Cœur Data Mining du projet, voie prioritaire |
| Moteur ML avancé (comparaison) | DistilCamemBERT `cmarkea/distilcamembert-base-sentiment` (transformers, 5 classes étoiles) | Référence état de l'art, gère négations/contexte |
| Persistance modèle | joblib (`modele_tfidf_allocine.joblib`, compress=3) | Recommandation scikit-learn, chargement ~1 s |
| Dataset | Allociné via Hugging Face `datasets` (160k train / 20k val / 20k test, binaire, équilibré) | Standard académique français |
| Réseaux sociaux | Import CSV/JSON (datasets Kaggle/HF, API Reddit possible) — PAS d'API X/Twitter (payante) | Présenté comme "module d'ingestion de données sociales" |

## Architecture en couches (mnémonique I-P-A-R)

1. **Ingestion** — 3 sources : phrase isolée (saisie), fichier texte, CSV/JSON réseaux sociaux (choix de colonne via pandas)
2. **Prétraitement** — pipeline spaCy fr commun à toutes les sources
3. **Analyse** — pattern **Strategy** : interface abstraite `MoteurSentiment` avec 3 implémentations (MoteurLexique, MoteurTfidf, MoteurCamembert), sélectionnables via menu déroulant dans l'UI
4. **Restitution** — distribution positif/neutre/négatif (camembert), nuage de mots, tableau détaillé par texte, export, mots influents (explicabilité via coefficients LogReg)

## Code déjà conçu (à implémenter fidèlement)

### Contrats de données

```python
@dataclass
class ResultatAnalyse:
    texte: str
    polarite: str          # "positif" / "neutre" / "négatif"
    confiance: float       # max(p, 1-p), dans [0.5, 1.0]
    score_positif: float   # P(positif) brut [0, 1] pour les graphiques

@dataclass
class ResultatCorpus:
    resultats: list            # un ResultatAnalyse par texte
    distribution: dict         # {"positif": 0.62, "neutre": 0.10, "négatif": 0.28}
    polarite_globale: str      # classe majoritaire
    score_moyen: float         # moyenne des P(positif)
```

### Comportement du MoteurTfidf (déjà spécifié en détail)

- `analyser(entree)` accepte **str OU liste de str** ; retourne `ResultatAnalyse` si str, `ResultatCorpus` si liste
- Normalisation obligatoire : une str seule est enveloppée en liste avant `predict_proba` (scikit-learn attend toujours une liste — ne JAMAIS passer une chaîne nue)
- Filtrer les entrées vides/blanches ; lever `ValueError` si rien d'exploitable
- **Un seul appel vectorisé** `predict_proba` pour tout le tableau — jamais de boucle texte par texte
- **Zone neutre par seuillage** : `zone_neutre=(0.40, 0.60)` paramétrable — P(positif) dans la bande → "neutre". Compense le fait qu'Allociné est binaire. Exposer ce seuil comme curseur dans l'UI.
- Chargement DistilCamemBERT **en thread d'arrière-plan au démarrage** de l'app (éviter 10-15 s de latence au premier clic) ; textes > 512 tokens → découpage en segments + moyenne pondérée par longueur

### Hyperparamètres d'entraînement validés

```python
TfidfVectorizer(
    lowercase=True, max_features=50_000, ngram_range=(1, 2),
    min_df=5, max_df=0.9, sublinear_tf=True,
    strip_accents=None,   # CRUCIAL en français : "côté" ≠ "cote"
)
LogisticRegression(max_iter=1000, C=1.0, solver="liblinear")
```

- `ngram_range=(1,2)` : capte partiellement les négations ("pas mal", "très bon")
- Régler C ∈ {0.1, 1.0, 10.0} sur la **validation uniquement** ; le test n'est évalué qu'une seule fois, à la fin (discipline train/val/test stricte)
- Performance attendue : ~93-95 % accuracy (TF-IDF) vs ~96-97 % (DistilCamemBERT)
- `entrainement.py` est un script séparé exécuté une seule fois ; l'application ne fait que `joblib.load`

## Structure de projet cible

```
projet-sentiments/
├── CLAUDE.md
├── requirements.txt          # versions FIGÉES (compatibilité joblib/sklearn)
├── entrainement.py           # one-shot : produit modele_tfidf_allocine.joblib
├── modele_tfidf_allocine.joblib
├── moteurs/
│   ├── __init__.py
│   ├── base.py               # MoteurSentiment (ABC) + dataclasses
│   ├── lexique.py            # MoteurLexique (FEEL / textblob-fr)
│   ├── tfidf.py              # MoteurTfidf
│   └── camembert.py          # MoteurCamembert
├── ingestion/
│   ├── __init__.py
│   └── lecteurs.py           # phrase, fichier TXT, CSV/JSON (pandas, choix colonne)
├── pretraitement/
│   ├── __init__.py
│   └── pipeline.py           # spaCy fr + nettoyage regex
├── ui/
│   ├── __init__.py
│   └── app.py                # application Flet
└── tests/
```

## Points pour le rapport / la soutenance (à matérialiser dans le code)

- Explicabilité : top mots positifs/négatifs via `clf.coef_` + surlignage des mots influents d'une phrase analysée dans l'UI
- Analyse d'erreurs qualitative : afficher ~20 critiques mal classées du test (ironie, négations, avis mitigés)
- Termes à illustrer : distant supervision (étiquetage Allociné par étoiles), domain shift (modèle films → tweets), compromis performance vs explicabilité vs coût
- Comparatif final TF-IDF vs DistilCamemBERT vs lexique (accuracy, latence, explicabilité)

## Conventions

- Code et commentaires en **français** (rapport académique francophone)
- Noms de classes/fonctions en français (MoteurTfidf, ResultatAnalyse, analyser, normaliser_entree)
- pip : environnement virtuel + requirements.txt figé
- L'utilisateur est à l'aise avec le web (VueJS) mais moins avec les GUI Python : expliquer les patterns Flet au passage
- Pas de GPU disponible : tout doit tourner sur CPU
