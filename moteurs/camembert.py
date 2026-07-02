"""
camembert.py — MoteurCamembert : référence "état de l'art" pour la comparaison.

S'appuie sur `cmarkea/distilcamembert-base-sentiment` (transformers), un modèle
français qui prédit une note de 1 à 5 étoiles. On convertit l'espérance du
nombre d'étoiles en P(positif) pour rester homogène avec les autres moteurs.

Deux contraintes du cahier des charges traitées ici :
  - **Chargement en arrière-plan** : le modèle (~250 Mo) met 10-15 s à se
    charger ; on expose `precharger()` à lancer dans un thread au démarrage de
    l'app pour éviter une latence au premier clic.
  - **Textes > 512 tokens** : on découpe en segments et on fait une moyenne
    pondérée par la longueur de chaque segment.

Imports de transformers/torch paresseux (dans les méthodes) : importer ce
module reste gratuit tant qu'on n'instancie/charge pas le moteur.
"""

from __future__ import annotations

import threading

from .base import (
    Entree,
    MoteurSentiment,
    ResultatAnalyse,
    agreger,
    classer,
    normaliser_entree,
)

MODELE = "cmarkea/distilcamembert-base-sentiment"
# Seuil (en mots, approximation simple de tokens) au-delà duquel on découpe.
MAX_MOTS_SEGMENT = 350


class MoteurCamembert(MoteurSentiment):
    nom = "DistilCamemBERT (5 étoiles)"

    def __init__(
        self,
        zone_neutre: tuple[float, float] = (0.40, 0.60),
        charger: bool = False,
    ):
        self.zone_neutre = zone_neutre
        self._pipe = None
        self._lock = threading.Lock()
        self.pret = threading.Event()  # passe à True une fois le modèle chargé
        if charger:
            self.precharger()

    # ------------------------------------------------------------------ #
    # Chargement (idempotent et thread-safe)                             #
    # ------------------------------------------------------------------ #
    def precharger(self):
        """Charge le modèle. À appeler dans un thread au démarrage de l'app."""
        with self._lock:
            if self._pipe is None:
                import transformers

                self._pipe = transformers.pipeline(
                    "text-classification",
                    model=MODELE,
                    top_k=None,  # renvoie le score des 5 classes
                    truncation=True,
                    max_length=512,
                )
                self.pret.set()

    # ------------------------------------------------------------------ #
    # Analyse                                                            #
    # ------------------------------------------------------------------ #
    def analyser(self, entree: Entree):
        if self._pipe is None:
            self.precharger()  # chargement synchrone si pas encore prêt

        textes, etait_str = normaliser_entree(entree)
        resultats = [self._analyser_un(t) for t in textes]

        if etait_str:
            return resultats[0]
        return agreger(resultats)

    def _analyser_un(self, texte: str) -> ResultatAnalyse:
        segments = self._decouper(texte)
        # Moyenne du score pondérée par la longueur (en mots) de chaque segment.
        scores, poids = [], []
        for seg in segments:
            scores.append(self._score_positif_segment(seg))
            poids.append(max(1, len(seg.split())))
        score_positif = sum(s * p for s, p in zip(scores, poids)) / sum(poids)

        polarite, confiance = classer(score_positif, self.zone_neutre)
        return ResultatAnalyse(texte, polarite, confiance, score_positif)

    def _score_positif_segment(self, segment: str) -> float:
        """Espérance des étoiles ramenée dans [0, 1].

        Le pipeline renvoie [{'label': '1 star', 'score': ...}, ...]. On calcule
        E[étoiles] = Σ p_i × i, puis (E - 1) / 4 pour obtenir P(positif).
        """
        scores = self._pipe(segment)[0]  # liste de {label, score}
        esperance = 0.0
        for d in scores:
            etoiles = int(str(d["label"]).split()[0])  # "4 stars" -> 4
            esperance += d["score"] * etoiles
        return (esperance - 1.0) / 4.0

    @staticmethod
    def _decouper(texte: str) -> list[str]:
        """Découpe un texte long en segments d'au plus MAX_MOTS_SEGMENT mots."""
        mots = texte.split()
        if len(mots) <= MAX_MOTS_SEGMENT:
            return [texte]
        return [
            " ".join(mots[i : i + MAX_MOTS_SEGMENT])
            for i in range(0, len(mots), MAX_MOTS_SEGMENT)
        ]
