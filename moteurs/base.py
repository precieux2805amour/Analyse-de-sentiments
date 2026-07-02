"""
base.py — Contrats partagés par tous les moteurs de sentiment.

Cœur du pattern *Strategy* : `MoteurSentiment` est l'interface abstraite que
les trois implémentations (lexique, TF-IDF, DistilCamemBERT) respectent. L'UI
ne connaît que cette interface et peut donc interchanger les moteurs librement.

On y centralise aussi :
  - les dataclasses de résultat (ResultatAnalyse / ResultatCorpus) ;
  - les fonctions utilitaires communes (normalisation de l'entrée, classement
    par seuillage, agrégation d'un corpus) — pour ne JAMAIS dupliquer ces
    règles dans chaque moteur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Union

# Type de ce qu'on peut analyser : une phrase OU un ensemble de phrases.
Entree = Union[str, Iterable[str]]

# Les trois étiquettes de polarité utilisées partout dans l'application.
POSITIF = "positif"
NEUTRE = "neutre"
NEGATIF = "négatif"


@dataclass
class ResultatAnalyse:
    """Résultat pour UN texte."""

    texte: str
    polarite: str  # POSITIF / NEUTRE / NEGATIF
    confiance: float  # max(p, 1-p), borné dans [0.5, 1.0]
    score_positif: float  # P(positif) brut dans [0, 1] — sert aux graphiques
    # Explicabilité : [(mot, contribution_signée), ...] trié par importance.
    # Vide pour les moteurs qui ne savent pas l'expliquer (ex. lexique simple).
    mots_influents: list = field(default_factory=list)


@dataclass
class ResultatCorpus:
    """Résultat agrégé pour PLUSIEURS textes."""

    resultats: list  # un ResultatAnalyse par texte
    distribution: dict  # {POSITIF: 0.62, NEUTRE: 0.10, NEGATIF: 0.28}
    polarite_globale: str  # classe majoritaire
    score_moyen: float  # moyenne des P(positif)


def normaliser_entree(entree: Entree) -> tuple[list[str], bool]:
    """Transforme l'entrée en liste de textes propre.

    Règles imposées par le cahier des charges :
      - une `str` seule est enveloppée dans une liste (scikit-learn attend
        TOUJOURS un itérable — ne jamais passer une chaîne nue à predict) ;
      - on filtre les entrées vides ou uniquement blanches ;
      - on lève `ValueError` s'il ne reste rien d'exploitable.

    Retourne `(textes, etait_str)` où `etait_str` permet au moteur de savoir
    s'il doit renvoyer un ResultatAnalyse (entrée simple) ou un ResultatCorpus.
    """
    if isinstance(entree, str):
        textes_bruts = [entree]
        etait_str = True
    else:
        textes_bruts = list(entree)
        etait_str = False

    textes = [t for t in textes_bruts if isinstance(t, str) and t.strip()]
    if not textes:
        raise ValueError("Aucun texte exploitable à analyser (entrée vide ou blanche).")
    return textes, etait_str


def classer(score_positif: float, zone_neutre: tuple[float, float]) -> tuple[str, float]:
    """Convertit une probabilité P(positif) en (polarité, confiance).

    `zone_neutre = (bas, haut)` : si le score tombe dans la bande, on classe
    "neutre". C'est ce seuillage qui compense le fait qu'Allociné soit binaire
    (pas de classe neutre native). La bande est exposée comme curseur dans l'UI.
    """
    bas, haut = zone_neutre
    if score_positif <= bas:
        polarite = NEGATIF
    elif score_positif >= haut:
        polarite = POSITIF
    else:
        polarite = NEUTRE
    confiance = max(score_positif, 1.0 - score_positif)
    return polarite, confiance


def agreger(resultats: list[ResultatAnalyse]) -> ResultatCorpus:
    """Construit un ResultatCorpus à partir d'une liste de ResultatAnalyse."""
    n = len(resultats)
    comptes = {POSITIF: 0, NEUTRE: 0, NEGATIF: 0}
    for r in resultats:
        comptes[r.polarite] += 1

    distribution = {k: v / n for k, v in comptes.items()}
    score_moyen = sum(r.score_positif for r in resultats) / n
    polarite_globale = max(comptes, key=comptes.get)
    return ResultatCorpus(resultats, distribution, polarite_globale, score_moyen)


class MoteurSentiment(ABC):
    """Interface abstraite (Strategy) commune aux trois moteurs.

    Chaque moteur expose un attribut de classe `nom` (affiché dans le menu
    déroulant de l'UI) et implémente `analyser`.
    """

    nom: str = "Moteur abstrait"

    @abstractmethod
    def analyser(self, entree: Entree) -> Union[ResultatAnalyse, ResultatCorpus]:
        """Analyse une phrase (str) ou un corpus (liste de str).

        Contrat : retourne un `ResultatAnalyse` si l'entrée est une `str`,
        un `ResultatCorpus` si l'entrée est une liste.
        """
        raise NotImplementedError
