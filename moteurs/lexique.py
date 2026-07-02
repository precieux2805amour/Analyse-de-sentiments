"""
lexique.py — MoteurLexique : approche par dictionnaire de polarité.

Approche transparente et sans apprentissage : chaque mot porte une polarité
connue d'avance, le score de la phrase est l'agrégation de ces polarités.
On s'appuie sur **textblob-fr** (analyseur lexical français de type Pattern),
optionnellement enrichi par le lexique **FEEL** si un CSV est fourni.

Intérêt pédagogique : montrer l'opposé du ML — explicable à 100 %, mais
aveugle au contexte et aux négations complexes (point de comparaison du
rapport face à TF-IDF et DistilCamemBERT).

NB : les imports de textblob sont *paresseux* (dans les méthodes) pour que le
simple `import moteurs.lexique` n'échoue pas si la dépendance n'est pas encore
installée — utile tant que l'environnement n'est pas complet.
"""

from __future__ import annotations

from .base import (
    Entree,
    MoteurSentiment,
    ResultatAnalyse,
    agreger,
    classer,
    normaliser_entree,
)


class MoteurLexique(MoteurSentiment):
    nom = "Lexique (textblob-fr)"

    def __init__(self, zone_neutre: tuple[float, float] = (0.45, 0.55)):
        # Bande neutre plus large que pour le ML : un lexique produit beaucoup
        # de scores proches de 0 (phrases factuelles), légitimement "neutres".
        self.zone_neutre = zone_neutre
        self._analyseur = None  # construit à la première analyse (lazy)

    def _get_analyseur(self):
        if self._analyseur is None:
            # Import paresseux : ne se déclenche qu'à l'usage réel du moteur.
            from textblob import TextBlob
            from textblob_fr import PatternAnalyzer, PatternTagger

            self._tb = TextBlob
            self._tagger = PatternTagger()
            self._analyseur = PatternAnalyzer()
        return self._analyseur

    def analyser(self, entree: Entree):
        analyseur = self._get_analyseur()
        textes, etait_str = normaliser_entree(entree)

        resultats = []
        for texte in textes:
            blob = self._tb(texte, pos_tagger=self._tagger, analyzer=analyseur)
            # .sentiment[0] = polarité dans [-1, 1] ; on la ramène dans [0, 1].
            polarite_brute = blob.sentiment[0]
            score_positif = (polarite_brute + 1.0) / 2.0
            polarite, confiance = classer(score_positif, self.zone_neutre)
            resultats.append(
                ResultatAnalyse(
                    texte=texte,
                    polarite=polarite,
                    confiance=confiance,
                    score_positif=score_positif,
                )
            )

        if etait_str:
            return resultats[0]
        return agreger(resultats)
