"""
visualisations.py — Helpers de la couche Restitution (le "R" de I-P-A-R).

Génère les artefacts visuels affichés dans l'UI :
  - `nuage_mots_base64` : nuage de mots (wordcloud + matplotlib) encodé en
    base64, prêt pour `ft.Image(src_base64=...)` ;
  - `segments_surlignes` : découpe une phrase en (mot, couleur) selon la
    contribution de chaque mot, pour le surlignage d'explicabilité.

Imports lourds (wordcloud/matplotlib) paresseux.
"""

from __future__ import annotations

import base64
import io

from moteurs.base import NEGATIF, NEUTRE, POSITIF

# Palette commune à toute l'application (réutilisée pour le camembert et les puces).
COULEURS = {
    POSITIF: "#22c55e",  # vert
    NEUTRE: "#94a3b8",  # gris
    NEGATIF: "#ef4444",  # rouge
}


def nuage_mots_base64(
    textes: list[str], largeur: int = 720, hauteur: int = 360
) -> str | None:
    """Construit un nuage de mots à partir des lemmes des textes.

    Retourne une image PNG encodée en base64, ou None si aucun mot exploitable.
    """
    from pretraitement.pipeline import lemmatiser

    lemmes = []
    for t in textes:
        lemmes.extend(lemmatiser(t))
    if not lemmes:
        return None

    from wordcloud import WordCloud

    wc = WordCloud(
        width=largeur,
        height=hauteur,
        background_color="white",
        collocations=False,
        max_words=120,
    ).generate(" ".join(lemmes))

    tampon = io.BytesIO()
    wc.to_image().save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


def segments_surlignes(
    mots_influents: list[tuple[str, float]],
) -> list[tuple[str, str]]:
    """Transforme [(mot, contribution)] en [(mot, couleur)] pour le surlignage.

    Contribution > 0 -> vert (pousse vers positif), < 0 -> rouge.
    """
    segments = []
    for mot, contribution in mots_influents:
        couleur = COULEURS[POSITIF] if contribution >= 0 else COULEURS[NEGATIF]
        segments.append((mot, couleur))
    return segments
