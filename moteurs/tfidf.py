"""
tfidf.py — MoteurTfidf : cœur Data Mining du projet.

Charge le pipeline scikit-learn (TF-IDF + LogisticRegression) entraîné sur
Allociné par `entrainement.py`, puis classe les textes. Atouts pédagogiques :
  - rapide et 100 % CPU ;
  - **explicable** : les coefficients de la régression logistique donnent
    directement les mots les plus "positifs" / "négatifs" du modèle, et la
    contribution de chaque mot d'une phrase donnée (tfidf × coefficient).
"""

from __future__ import annotations

import os

import joblib

from .base import (
    Entree,
    MoteurSentiment,
    ResultatAnalyse,
    agreger,
    classer,
    normaliser_entree,
)

CHEMIN_MODELE_DEFAUT = "modele_tfidf_allocine.joblib"


class MoteurTfidf(MoteurSentiment):
    nom = "TF-IDF + Régression logistique (Allociné)"

    def __init__(
        self,
        chemin_modele: str = CHEMIN_MODELE_DEFAUT,
        zone_neutre: tuple[float, float] = (0.40, 0.60),
    ):
        if not os.path.exists(chemin_modele):
            raise FileNotFoundError(
                f"Modèle introuvable : '{chemin_modele}'. "
                "Lancez d'abord l'entraînement :  uv run entrainement.py"
            )
        # joblib.load reconstruit le Pipeline complet (vectoriseur + classifieur).
        self.pipeline = joblib.load(chemin_modele)
        self.zone_neutre = zone_neutre

        # Pré-calculs pour l'explicabilité (faits une seule fois).
        self._vect = self.pipeline.named_steps["tfidf"]
        self._clf = self.pipeline.named_steps["clf"]
        self._features = self._vect.get_feature_names_out()
        self._coefs = self._clf.coef_[0]  # un poids par terme du vocabulaire
        # Indice de la colonne "positif" dans predict_proba (classes triées).
        self._idx_pos = list(self._clf.classes_).index(1)

    # ------------------------------------------------------------------ #
    # Analyse                                                            #
    # ------------------------------------------------------------------ #
    def analyser(self, entree: Entree):
        textes, etait_str = normaliser_entree(entree)

        # UN SEUL appel vectorisé pour tout le corpus — jamais de boucle
        # texte par texte sur predict_proba.
        proba_positif = self.pipeline.predict_proba(textes)[:, self._idx_pos]

        resultats = []
        for texte, p in zip(textes, proba_positif):
            polarite, confiance = classer(float(p), self.zone_neutre)
            resultats.append(
                ResultatAnalyse(
                    texte=texte,
                    polarite=polarite,
                    confiance=confiance,
                    score_positif=float(p),
                    mots_influents=self._mots_influents_texte(texte),
                )
            )

        if etait_str:
            return resultats[0]
        return agreger(resultats)

    # ------------------------------------------------------------------ #
    # Explicabilité                                                      #
    # ------------------------------------------------------------------ #
    def _mots_influents_texte(self, texte: str, n: int = 8) -> list[tuple[str, float]]:
        """Mots de CETTE phrase qui ont le plus pesé dans la décision.

        Contribution d'un terme = sa valeur TF-IDF dans la phrase × son
        coefficient global. Positive → pousse vers "positif", négative → vers
        "négatif". Permet le surlignage dans l'UI.
        """
        x = self._vect.transform([texte]).tocoo()
        contributions = [
            (self._features[j], float(v) * float(self._coefs[j]))
            for j, v in zip(x.col, x.data)
        ]
        contributions.sort(key=lambda couple: abs(couple[1]), reverse=True)
        return contributions[:n]

    def mots_influents_globaux(self, n: int = 20):
        """Top `n` mots les plus positifs et les plus négatifs DU MODÈLE.

        Utilisé pour l'onglet "explicabilité" du rapport / de la soutenance.
        Retourne `(positifs, negatifs)`, chaque élément étant (mot, coefficient).
        """
        import numpy as np

        ordre = np.argsort(self._coefs)
        negatifs = [(self._features[i], float(self._coefs[i])) for i in ordre[:n]]
        positifs = [
            (self._features[i], float(self._coefs[i])) for i in ordre[-n:][::-1]
        ]
        return positifs, negatifs
