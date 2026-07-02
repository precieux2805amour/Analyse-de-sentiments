"""
serveur.py — API HTTP (FastAPI) exposant les moteurs de sentiment.

Rôle : faire le pont entre le cœur Python (moteurs/, ingestion/, pretraitement/)
et le frontend web (Vue + Tauri). Le frontend n'appelle que cette API en JSON ;
il ne connaît rien de scikit-learn ni de transformers.

Lancer en développement :
    uv run uvicorn api.serveur:app --reload --port 8000

Endpoints :
    GET  /api/sante                 -> état + moteurs disponibles
    GET  /api/moteurs               -> liste des moteurs sélectionnables
    POST /api/analyser              -> analyse un texte ou une liste de textes
    POST /api/analyser-fichier      -> analyse un .txt / .csv / .json téléversé
    GET  /api/explication?moteur=   -> top mots positifs/négatifs (TF-IDF)
"""

from __future__ import annotations

import os
import tempfile
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingestion import colonnes_disponibles, lire_fichier_texte, lire_tabulaire
from moteurs import MoteurCamembert, MoteurLexique, MoteurTfidf
from moteurs.base import NEGATIF, NEUTRE, POSITIF, ResultatAnalyse, ResultatCorpus
from moteurs.base import agreger
from moteurs.tfidf import CHEMIN_MODELE_DEFAUT
from pretraitement import nettoyer

# Émoticône suggérée par polarité (le frontend peut la surcharger).
EMOJI = {POSITIF: "😊", NEUTRE: "😐", NEGATIF: "😞"}

app = FastAPI(title="API Analyse de sentiments FR", version="1.0")

# CORS large : en dev le frontend tourne sur un autre port ; Tauri sur tauri://.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------- #
# Registre des moteurs (instanciés une seule fois)                     #
# --------------------------------------------------------------------- #
class Registre:
    def __init__(self):
        self.moteurs: dict[str, object] = {}
        lex = MoteurLexique()
        self.moteurs[lex.nom] = lex

        self.tfidf = None
        if os.path.exists(CHEMIN_MODELE_DEFAUT):
            self.tfidf = MoteurTfidf()
            self.moteurs[self.tfidf.nom] = self.tfidf

        self.camembert = MoteurCamembert()
        self.moteurs[self.camembert.nom] = self.camembert

    def get(self, nom: str):
        if nom not in self.moteurs:
            raise HTTPException(404, f"Moteur inconnu : {nom}")
        return self.moteurs[nom]


registre = Registre()


@app.on_event("startup")
def _precharger():
    # Préchargement de DistilCamemBERT en arrière-plan (évite la latence au 1er appel).
    threading.Thread(target=registre.camembert.precharger, daemon=True).start()


# --------------------------------------------------------------------- #
# Sérialisation des résultats                                           #
# --------------------------------------------------------------------- #
def _resultat_dict(r: ResultatAnalyse) -> dict:
    return {
        "texte": r.texte,
        "polarite": r.polarite,
        "emoji": EMOJI.get(r.polarite, ""),
        "confiance": round(r.confiance, 4),
        "score_positif": round(r.score_positif, 4),
        "mots_influents": [[m, round(c, 4)] for m, c in r.mots_influents],
    }


def _corpus_dict(corpus: ResultatCorpus) -> dict:
    return {
        "polarite_globale": corpus.polarite_globale,
        "emoji_global": EMOJI.get(corpus.polarite_globale, ""),
        "score_moyen": round(corpus.score_moyen, 4),
        "distribution": {k: round(v, 4) for k, v in corpus.distribution.items()},
        "resultats": [_resultat_dict(r) for r in corpus.resultats],
    }


def _analyser(moteur, textes: list[str], zone_neutre) -> dict:
    if zone_neutre and hasattr(moteur, "zone_neutre"):
        moteur.zone_neutre = (float(zone_neutre[0]), float(zone_neutre[1]))
    textes = [nettoyer(t) for t in textes]
    resultat = moteur.analyser(textes)
    corpus = resultat if isinstance(resultat, ResultatCorpus) else agreger([resultat])
    return _corpus_dict(corpus)


# --------------------------------------------------------------------- #
# Schémas de requête                                                    #
# --------------------------------------------------------------------- #
class RequeteAnalyse(BaseModel):
    textes: list[str] | str
    moteur: str
    zone_neutre: tuple[float, float] | None = None


# --------------------------------------------------------------------- #
# Endpoints                                                             #
# --------------------------------------------------------------------- #
@app.get("/api/sante")
def sante():
    return {
        "statut": "ok",
        "moteurs": list(registre.moteurs.keys()),
        "camembert_pret": registre.camembert.pret.is_set(),
        "tfidf_disponible": registre.tfidf is not None,
    }


@app.get("/api/moteurs")
def liste_moteurs():
    return [{"id": nom, "nom": nom} for nom in registre.moteurs]


@app.post("/api/analyser")
def analyser(req: RequeteAnalyse):
    textes = [req.textes] if isinstance(req.textes, str) else list(req.textes)
    if not any(t.strip() for t in textes):
        raise HTTPException(400, "Aucun texte exploitable.")
    moteur = registre.get(req.moteur)
    try:
        return _analyser(moteur, textes, req.zone_neutre)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/analyser-fichier")
async def analyser_fichier(
    fichier: UploadFile = File(...),
    moteur: str = Form(...),
    colonne: str | None = Form(None),
    zone_bas: float | None = Form(None),
    zone_haut: float | None = Form(None),
):
    # On écrit le téléversement dans un fichier temporaire pour réutiliser
    # exactement les lecteurs de la couche Ingestion.
    suffixe = os.path.splitext(fichier.filename or "")[1] or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffixe) as tmp:
        tmp.write(await fichier.read())
        chemin = tmp.name

    try:
        if suffixe.lower() == ".txt":
            textes = lire_fichier_texte(chemin)
        else:  # .csv / .json / .jsonl
            if not colonne:
                # On renvoie les colonnes disponibles pour que le frontend
                # demande à l'utilisateur laquelle analyser.
                return {"besoin_colonne": True, "colonnes": colonnes_disponibles(chemin)}
            textes = lire_tabulaire(chemin, colonne)

        if not textes:
            raise HTTPException(400, "Fichier vide ou sans texte exploitable.")
        zone = (zone_bas, zone_haut) if zone_bas is not None and zone_haut is not None else None
        return _analyser(registre.get(moteur), textes, zone)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        os.unlink(chemin)


@app.get("/api/explication")
def explication(moteur: str, n: int = 15):
    m = registre.get(moteur)
    if not isinstance(m, MoteurTfidf):
        raise HTTPException(400, "Explication globale disponible seulement pour TF-IDF.")
    positifs, negatifs = m.mots_influents_globaux(n=n)
    return {
        "positifs": [[mot, round(c, 4)] for mot, c in positifs],
        "negatifs": [[mot, round(c, 4)] for mot, c in negatifs],
    }
