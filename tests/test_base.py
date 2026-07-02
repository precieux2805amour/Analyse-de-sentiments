"""Tests unitaires des règles partagées (couche base).

N'exigent AUCUNE dépendance lourde ni le modèle entraîné : on vérifie la
logique de normalisation, de seuillage et d'agrégation.

Lancer :  uv run pytest
"""

import pytest

from moteurs.base import (
    NEGATIF,
    NEUTRE,
    POSITIF,
    ResultatAnalyse,
    agreger,
    classer,
    normaliser_entree,
)


def test_normaliser_str_devient_liste():
    textes, etait_str = normaliser_entree("bonjour")
    assert textes == ["bonjour"]
    assert etait_str is True


def test_normaliser_filtre_les_vides():
    textes, etait_str = normaliser_entree(["a", "  ", "", "b"])
    assert textes == ["a", "b"]
    assert etait_str is False


def test_normaliser_leve_si_rien():
    with pytest.raises(ValueError):
        normaliser_entree(["   ", ""])


@pytest.mark.parametrize(
    "score,attendu",
    [(0.05, NEGATIF), (0.50, NEUTRE), (0.95, POSITIF), (0.40, NEGATIF), (0.60, POSITIF)],
)
def test_classer_zone_neutre(score, attendu):
    polarite, confiance = classer(score, (0.40, 0.60))
    assert polarite == attendu
    assert 0.5 <= confiance <= 1.0


def test_agreger_distribution_et_majorite():
    resultats = [
        ResultatAnalyse("a", POSITIF, 0.9, 0.9),
        ResultatAnalyse("b", POSITIF, 0.8, 0.8),
        ResultatAnalyse("c", NEGATIF, 0.7, 0.3),
    ]
    corpus = agreger(resultats)
    assert corpus.polarite_globale == POSITIF
    assert corpus.distribution[POSITIF] == pytest.approx(2 / 3)
    assert corpus.score_moyen == pytest.approx((0.9 + 0.8 + 0.3) / 3)
