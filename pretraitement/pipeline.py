"""
pipeline.py — Couche Prétraitement (le "P" de I-P-A-R).

Deux niveaux, volontairement séparés car ils n'ont pas le même usage :

1. `nettoyer(texte)` — nettoyage léger par regex (URLs, mentions @, hashtags,
   émojis, espaces). SÛR à appliquer avant TOUS les moteurs : il retire le
   bruit propre aux réseaux sociaux sans altérer le vocabulaire appris par le
   TF-IDF (qui a été entraîné sur des avis Allociné en texte quasi brut).

2. `lemmatiser(texte)` — tokenisation + lemmatisation spaCy française, sans
   mots-vides ni ponctuation. À NE PAS injecter avant le TF-IDF (le vectoriseur
   a été ajusté sur les formes fléchies, pas sur les lemmes) : on la réserve à
   l'affichage et au nuage de mots de la couche Restitution.

Le modèle spaCy est chargé paresseusement et mis en cache (coûteux à charger).
"""

from __future__ import annotations

import re

# --- Expressions régulières de nettoyage ---------------------------------- #
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_MENTION = re.compile(r"@\w+")
_RE_HASHTAG = re.compile(r"#(\w+)")  # on garde le mot, on retire le '#'
_RE_ESPACES = re.compile(r"\s+")
# Plage Unicode couvrant l'essentiel des émojis / symboles.
_RE_EMOJI = re.compile(
    "[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff]+",
    flags=re.UNICODE,
)

_NLP = None  # modèle spaCy mis en cache


def nettoyer(texte: str) -> str:
    """Nettoyage léger par regex, sûr pour tous les moteurs."""
    texte = _RE_URL.sub(" ", texte)
    texte = _RE_MENTION.sub(" ", texte)
    texte = _RE_HASHTAG.sub(r"\1", texte)  # #cinema -> cinema
    texte = _RE_EMOJI.sub(" ", texte)
    return _RE_ESPACES.sub(" ", texte).strip()


def _get_nlp():
    global _NLP
    if _NLP is None:
        import spacy

        # On désactive le parseur et le NER : seules tokenisation + lemmatisation
        # nous intéressent, donc on évite leur coût.
        _NLP = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    return _NLP


def lemmatiser(texte: str, garder_stopwords: bool = False) -> list[str]:
    """Renvoie les lemmes (minuscules) d'un texte, ponctuation exclue.

    Utilisé pour le nuage de mots et l'analyse lexicale d'affichage, pas pour
    nourrir le TF-IDF.
    """
    doc = _get_nlp()(texte)
    lemmes = []
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        if not garder_stopwords and token.is_stop:
            continue
        lemme = token.lemma_.lower().strip()
        if lemme:
            lemmes.append(lemme)
    return lemmes
