"""Couche Ingestion : lecture des trois sources d'entrée."""

from .lecteurs import (
    colonnes_disponibles,
    lire_fichier_texte,
    lire_saisie,
    lire_tabulaire,
)

__all__ = [
    "lire_saisie",
    "lire_fichier_texte",
    "colonnes_disponibles",
    "lire_tabulaire",
]
