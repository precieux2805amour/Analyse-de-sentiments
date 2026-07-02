"""
entrainement.py — Entraîne le moteur TF-IDF. À lancer une fois par dataset.

Produit `modele_tfidf_allocine.joblib` (ou le chemin choisi), chargé ensuite
par l'application (MoteurTfidf). Discipline train/val/test stricte :
  - C réglé sur la VALIDATION uniquement ;
  - ré-entraînement avec le meilleur C ;
  - TEST évalué une seule fois, à la fin.

Le script est PARAMÉTRABLE pour faire évoluer le modèle sur d'autres jeux de
données français (voir docs/datasets.md pour le schéma attendu).

Exemples :
  uv run entrainement.py                                  # Allociné (défaut)
  uv run entrainement.py --dataset tblard/allocine
  uv run entrainement.py --dataset mon_dataset --texte commentaire --label note \
                         --label-positif 1 --sortie modele_tweets.joblib

Schéma minimal d'un dataset compatible (cf. --aide-schema) :
  - une colonne TEXTE  (chaîne) : l'avis / le commentaire ;
  - une colonne LABEL  (entier) : sentiment binaire, 1 = positif, 0 = négatif.
  Les découpages train/validation/test sont créés automatiquement s'ils
  manquent.
"""

from __future__ import annotations

import argparse
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

GRILLE_C = [0.1, 1.0, 10.0]


def construire_pipeline(C: float) -> Pipeline:
    """Pipeline TF-IDF + régression logistique avec les hyperparamètres validés."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,  # "Magnifique" et "magnifique" = même mot
                    max_features=50_000,  # garde les 50k termes les plus fréquents
                    ngram_range=(1, 2),  # mots seuls + paires ("pas mal", "très bon")
                    min_df=5,  # ignore les termes vus < 5 fois (bruit, typos)
                    max_df=0.9,  # ignore les termes présents dans > 90% des docs
                    sublinear_tf=True,  # tf -> 1 + log(tf)
                    strip_accents=None,  # CRUCIAL en français : "côté" ≠ "cote"
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=C,
                    solver="liblinear",  # efficace sur données creuses
                ),
            ),
        ]
    )


def _binariser(labels, label_positif):
    """Ramène une colonne de labels à du binaire 0/1 (1 = positif).

    Gère deux cas fréquents :
      - déjà binaire (0/1) : on garde tel quel ;
      - notes 1..5 étoiles : >= 4 -> positif, <= 2 -> négatif, 3 -> écarté.
    Le paramètre `label_positif` force la valeur considérée comme « positive ».
    """
    valeurs = sorted(set(labels))
    # Cas multi-classes type étoiles (ex. 1..5) : on binarise par seuil.
    if len(valeurs) > 2:
        nouveaux = []
        for v in labels:
            if v >= 4:
                nouveaux.append(1)
            elif v <= 2:
                nouveaux.append(0)
            else:
                nouveaux.append(None)  # neutre -> écarté
        return nouveaux
    # Cas binaire : 1 = positif si == label_positif.
    return [1 if v == label_positif else 0 for v in labels]


def _decouper_si_besoin(dataset, col_texte, col_label):
    """Garantit trois sous-ensembles (train/val/test) à partir de ce qui existe."""
    splits = set(dataset.keys())

    def xy(split):
        return list(dataset[split][col_texte]), list(dataset[split][col_label])

    if {"train", "validation", "test"} <= splits:
        return xy("train"), xy("validation"), xy("test")

    # Sinon : on part du train (ou du premier split) et on découpe 80/10/10.
    base = "train" if "train" in splits else next(iter(splits))
    X, y = xy(base)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.111, random_state=42, stratify=y_tmp
    )
    print("(splits val/test créés automatiquement par découpage 80/10/10)")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def _nettoyer_paire(X, y):
    """Retire les exemples dont le label est None (neutres écartés) ou vide."""
    paires = [
        (t, l)
        for t, l in zip(X, y)
        if l is not None and isinstance(t, str) and t.strip()
    ]
    X2, y2 = zip(*paires) if paires else ([], [])
    return list(X2), list(y2)


def main():
    parser = argparse.ArgumentParser(description="Entraînement du moteur TF-IDF.")
    parser.add_argument(
        "--dataset",
        default="tblard/allocine",
        help="Identifiant Hugging Face du dataset.",
    )
    parser.add_argument(
        "--texte", default="review", help="Nom de la colonne contenant le texte."
    )
    parser.add_argument(
        "--label", default="label", help="Nom de la colonne contenant le sentiment."
    )
    parser.add_argument(
        "--label-positif",
        default=1,
        type=str,
        help="Valeur de la colonne label considérée comme positive.",
    )
    parser.add_argument(
        "--sortie",
        default="modele_tfidf_allocine.joblib",
        help="Chemin du fichier .joblib produit.",
    )
    args = parser.parse_args()

    from datasets import load_dataset

    print(f"Chargement du dataset « {args.dataset} »…")
    dataset = load_dataset(args.dataset)
    if args.texte not in dataset[next(iter(dataset))].column_names:
        raise SystemExit(
            f"Colonne texte '{args.texte}' absente. "
            f"Colonnes : {dataset[next(iter(dataset))].column_names}"
        )

    (Xtr, ytr), (Xva, yva), (Xte, yte) = _decouper_si_besoin(
        dataset, args.texte, args.label
    )

    # Conversion du label en binaire 0/1 (gère 0/1 ou notes 1..5).
    label_pos = args.label_positif
    if str(label_pos).isdigit():
        label_pos = int(label_pos)
    Xtr, ytr = _nettoyer_paire(Xtr, _binariser(ytr, label_pos))
    Xva, yva = _nettoyer_paire(Xva, _binariser(yva, label_pos))
    Xte, yte = _nettoyer_paire(Xte, _binariser(yte, label_pos))
    print(f"Tailles  train={len(Xtr)}  val={len(Xva)}  test={len(Xte)}")

    # --- Réglage de C sur la VALIDATION ---
    meilleur_C, meilleure_acc = None, -1.0
    for C in GRILLE_C:
        debut = time.time()
        pipe = construire_pipeline(C)
        pipe.fit(Xtr, ytr)
        acc = accuracy_score(yva, pipe.predict(Xva))
        print(f"C={C:<5} -> val accuracy = {acc:.4f}  ({time.time() - debut:.0f} s)")
        if acc > meilleure_acc:
            meilleur_C, meilleure_acc = C, acc
    print(f"\nMeilleur C = {meilleur_C} (val accuracy = {meilleure_acc:.4f})")

    # --- Ré-entraînement final ---
    print("Ré-entraînement final…")
    pipeline = construire_pipeline(meilleur_C)
    pipeline.fit(Xtr, ytr)

    # --- Évaluation TEST (une seule fois) ---
    y_pred = pipeline.predict(Xte)
    print("\n=== Évaluation TEST ===")
    print(classification_report(yte, y_pred, target_names=["négatif", "positif"]))
    print(confusion_matrix(yte, y_pred))

    # --- Persistance ---
    joblib.dump(pipeline, args.sortie, compress=3)
    print(f"\nModèle sauvegardé dans {args.sortie}.")


if __name__ == "__main__":
    main()
