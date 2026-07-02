# Analyse de sentiments en français

Application graphique (Flet) illustrant les **deux approches du cours** —
approche lexique et approche Machine Learning — sur des textes français :
phrases isolées, textes longs et données issues de réseaux sociaux (CSV/JSON).

Projet d'application en Data Mining — Master IG/ID, ENEAM/UAC, 2025-2026.

## Architecture (I-P-A-R)

| Couche | Module | Rôle |
|---|---|---|
| **Ingestion** | `ingestion/lecteurs.py` | phrase saisie, fichier `.txt`, CSV/JSON (choix de colonne) |
| **Prétraitement** | `pretraitement/pipeline.py` | nettoyage regex (URLs, mentions, émojis) + lemmatisation spaCy |
| **Analyse** | `moteurs/` | pattern *Strategy* : 3 moteurs interchangeables |
| **Restitution** | `ui/app.py`, `ui/visualisations.py` | camembert, nuage de mots, tableau, explicabilité, export |

### Les trois moteurs (`moteurs/`)

- `lexique.py` — **MoteurLexique** (textblob-fr) : transparent, sans apprentissage.
- `tfidf.py` — **MoteurTfidf** : TF-IDF + régression logistique entraîné sur
  Allociné. Cœur Data Mining, explicable via les coefficients.
- `camembert.py` — **MoteurCamembert** : DistilCamemBERT 5 étoiles (référence
  état de l'art). Optionnel (dépendances lourdes).

Tous respectent l'interface `MoteurSentiment.analyser(entree)` (`moteurs/base.py`)
qui accepte une `str` (→ `ResultatAnalyse`) ou une liste (→ `ResultatCorpus`).

## Installation (uv)

```bash
# Dépendances de base (lexique + TF-IDF + UI)
uv sync

# Modèle spaCy français (non géré par pip)
uv run python -m spacy download fr_core_news_sm

# Optionnel : moteur DistilCamemBERT (~1 Go : transformers + torch)
uv sync --extra camembert
```

## Entraîner le modèle TF-IDF (une seule fois)

```bash
uv run entrainement.py        # télécharge Allociné, produit modele_tfidf_allocine.joblib
```

Discipline train/val/test stricte : C réglé sur la validation, test évalué une
seule fois. Performance attendue ~93-95 % d'accuracy. Tant que le `.joblib`
n'existe pas, le moteur TF-IDF n'apparaît pas dans l'application.

## Lancer l'application

```bash
uv run main.py
```

## Tests

```bash
uv run pytest        # tests de la logique de base (sans deps lourdes ni modèle)
```
