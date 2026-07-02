"""Package des moteurs de sentiment (pattern Strategy).

Expose l'interface commune, les contrats de données et les trois moteurs.
Les imports concrets restent légers : les dépendances lourdes (transformers,
textblob) ne sont chargées qu'à l'instanciation/usage de chaque moteur.
"""

from .base import (
    NEGATIF,
    NEUTRE,
    POSITIF,
    MoteurSentiment,
    ResultatAnalyse,
    ResultatCorpus,
)
from .camembert import MoteurCamembert
from .lexique import MoteurLexique
from .tfidf import MoteurTfidf

__all__ = [
    "MoteurSentiment",
    "ResultatAnalyse",
    "ResultatCorpus",
    "MoteurLexique",
    "MoteurTfidf",
    "MoteurCamembert",
    "POSITIF",
    "NEUTRE",
    "NEGATIF",
]
