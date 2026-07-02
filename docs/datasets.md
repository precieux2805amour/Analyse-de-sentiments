# Schéma de dataset & changement de jeu d'entraînement

Pour faire **évoluer le modèle TF-IDF**, il suffit de lui fournir un autre jeu de
données respectant le contrat ci-dessous. Le moteur Lexique et CamemBERT ne sont
pas concernés (ils n'apprennent pas sur tes données).

## 1. Le « type » de dataset attendu

Après chargement, un dataset compatible doit exposer, pour chaque exemple :

| Champ | Type | Rôle | Défaut attendu |
|---|---|---|---|
| **texte** | `string` | l'avis / commentaire à classer | colonne `review` |
| **label** | `int` | sentiment **binaire** : `1` = positif, `0` = négatif | colonne `label` |

Découpages (`splits`) :

| Split | Rôle | Obligatoire ? |
|---|---|---|
| `train` | apprentissage | oui (ou au moins un split) |
| `validation` | réglage de l'hyperparamètre `C` | non — créé automatiquement |
| `test` | évaluation finale (une seule fois) | non — créé automatiquement |

Si `validation`/`test` manquent, le script découpe automatiquement le `train` en
**80 % / 10 % / 10 %** (de façon stratifiée pour garder l'équilibre des classes).

### Schéma type (exemple Allociné)

```python
DatasetDict({
    train:      Dataset({ features: ['review', 'label'], num_rows: 160000 }),
    validation: Dataset({ features: ['review', 'label'], num_rows: 20000 }),
    test:       Dataset({ features: ['review', 'label'], num_rows: 20000 }),
})
# review : Value('string')
# label  : ClassLabel(names=['neg', 'pos'])   ->  0 = neg, 1 = pos
```

## 2. Cas des notes en étoiles (1 à 5)

Beaucoup de datasets notent de 1 à 5 (Amazon, Trustpilot…). Le script binarise
automatiquement : **≥ 4 → positif (1)**, **≤ 2 → négatif (0)**, **3 → écarté**
(considéré neutre, retiré de l'entraînement binaire).

## 3. Comment lancer l'entraînement sur un autre dataset

```bash
# Dataset par défaut (Allociné)
uv run entrainement.py

# Autre dataset Hugging Face avec colonnes différentes
uv run entrainement.py \
    --dataset NOM/DU_DATASET \
    --texte   nom_colonne_texte \
    --label   nom_colonne_label \
    --label-positif 1 \
    --sortie  modele_autre.joblib
```

Paramètres :

| Option | Rôle | Défaut |
|---|---|---|
| `--dataset` | identifiant Hugging Face | `tblard/allocine` |
| `--texte` | colonne du texte | `review` |
| `--label` | colonne du sentiment | `label` |
| `--label-positif` | valeur comptée comme positive (cas binaire) | `1` |
| `--sortie` | fichier `.joblib` produit | `modele_tfidf_allocine.joblib` |

> Pour que l'**application** charge un autre modèle que celui par défaut,
> passez son chemin à `MoteurTfidf(chemin_modele=...)` (voir `moteurs/tfidf.py`)
> ou renommez votre fichier en `modele_tfidf_allocine.joblib`.

## 4. Quelques jeux de données français utiles

| Dataset (Hugging Face) | Domaine | Colonnes / labels | Remarque |
|---|---|---|---|
| `tblard/allocine` | critiques de films | `review` / `label` (0/1) | défaut, 200k, équilibré |
| `mteb/amazon_reviews_multi` (config `fr`) | avis produits | `text` / `label` (1..5) | binarisation auto |
| Datasets Kaggle de tweets FR (CSV) | réseaux sociaux | colonnes variables | importer en CSV, voir ci-dessous |

### Dataset local (CSV / JSON)

`load_dataset` accepte aussi des fichiers locaux — pratique pour un export de
tweets ou un corpus maison :

```bash
uv run entrainement.py --dataset csv --texte tweet --label sentiment
# (adapter le chargement : load_dataset("csv", data_files="mes_tweets.csv"))
```

> Pour un fichier local, remplacez l'appel `load_dataset(args.dataset)` par
> `load_dataset("csv", data_files="chemin.csv")` dans `entrainement.py`.

## 5. Domain shift (à mentionner dans le rapport)

Un modèle entraîné sur des **critiques de films** (Allociné) appliqué à des
**tweets** verra ses performances baisser : vocabulaire, longueur et style
diffèrent. C'est le *domain shift*. Réentraîner sur un dataset proche du domaine
cible (tweets) corrige en grande partie ce problème — d'où l'intérêt de pouvoir
changer de dataset facilement.
```
