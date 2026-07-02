"""Couche Prétraitement : nettoyage regex + lemmatisation spaCy française."""

from .pipeline import lemmatiser, nettoyer

__all__ = ["nettoyer", "lemmatiser"]
