"""
lecteurs.py — Couche Ingestion (le "I" de I-P-A-R).

Trois sources d'entrée, ramenées au même format : une `list[str]`.
  1. phrase isolée / texte saisi  -> `lire_saisie`
  2. fichier texte (.txt)         -> `lire_fichier_texte`  (une ligne = un texte)
  3. données réseaux sociaux      -> `lire_tabulaire` (CSV/JSON via pandas,
     l'utilisateur choisit la colonne à analyser)

`colonnes_disponibles` sert à peupler le menu déroulant de l'UI avant lecture.
"""

from __future__ import annotations

import os


def lire_saisie(texte: str, par_ligne: bool = False) -> list[str]:
    """Saisie directe. Si `par_ligne`, chaque ligne non vide devient un texte
    (utile pour un texte long que l'on veut analyser phrase par phrase)."""
    if par_ligne:
        return [ligne.strip() for ligne in texte.splitlines() if ligne.strip()]
    texte = texte.strip()
    return [texte] if texte else []


def lire_fichier_texte(chemin: str) -> list[str]:
    """Lit un .txt : une ligne non vide = un texte."""
    with open(chemin, "r", encoding="utf-8") as f:
        return [ligne.strip() for ligne in f if ligne.strip()]


def colonnes_disponibles(chemin: str) -> list[str]:
    """Liste les colonnes textuelles d'un CSV/JSON pour le menu déroulant."""
    df = _charger_dataframe(chemin, nrows=200)
    # On privilégie les colonnes de type texte ; à défaut, toutes les colonnes.
    colonnes_texte = [c for c in df.columns if df[c].dtype == "object"]
    return colonnes_texte or list(df.columns)


def lire_tabulaire(chemin: str, colonne: str) -> list[str]:
    """Lit la colonne `colonne` d'un CSV/JSON et renvoie les textes non vides."""
    df = _charger_dataframe(chemin)
    if colonne not in df.columns:
        raise ValueError(
            f"Colonne '{colonne}' absente. Colonnes disponibles : {list(df.columns)}"
        )
    serie = df[colonne].dropna().astype(str)
    return [t.strip() for t in serie if t.strip()]


# --------------------------------------------------------------------- #
# Helpers internes                                                      #
# --------------------------------------------------------------------- #
def _charger_dataframe(chemin: str, nrows: int | None = None):
    import pandas as pd

    ext = os.path.splitext(chemin)[1].lower()
    if ext == ".csv":
        return pd.read_csv(chemin, nrows=nrows)
    if ext in (".json", ".jsonl"):
        lignes = ext == ".jsonl"
        df = pd.read_json(chemin, lines=lignes)
        return df.head(nrows) if nrows else df
    raise ValueError(f"Format non pris en charge : '{ext}' (attendu .csv/.json/.jsonl)")
