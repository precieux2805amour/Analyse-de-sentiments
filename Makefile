# Makefile — pilote toute la stack d'analyse de sentiments.
# Utilise bash pour les recettes (et non sh) afin que dev.sh tourne correctement.
SHELL := /usr/bin/env bash

.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Aide
# ---------------------------------------------------------------------------
.PHONY: help
help: ## Affiche cette aide
	@echo "Stack analyse de sentiments — cibles disponibles :"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------
.PHONY: install
install: ## Installe toutes les dépendances (Python via uv + frontend via npm)
	uv sync
	cd frontend && npm install

.PHONY: spacy
spacy: ## Télécharge le modèle spaCy français (pour le nuage de mots)
	uv run python -m spacy download fr_core_news_sm

# ---------------------------------------------------------------------------
# Lancement (LA commande principale)
# ---------------------------------------------------------------------------
.PHONY: dev
dev: ## Lance TOUT : backend FastAPI + frontend Vite (navigateur). Ctrl+C arrête tout
	./dev.sh

.PHONY: tauri
tauri: ## Lance backend + fenêtre native Tauri (compile Rust au 1er lancement)
	./dev.sh tauri

.PHONY: api
api: ## Lance uniquement le backend FastAPI (port 8000)
	uv run uvicorn api.serveur:app --reload --port 8000

.PHONY: web
web: ## Lance uniquement le frontend Vite (port 5173)
	cd frontend && npm run dev

# ---------------------------------------------------------------------------
# Tauri : initialisation (une seule fois)
# ---------------------------------------------------------------------------
.PHONY: tauri-init
tauri-init: ## Initialise le projet Tauri (crée frontend/src-tauri)
	cd frontend && npx tauri init --ci \
		--app-name "Sentiments FR" \
		--window-title "Analyse de sentiments" \
		--frontend-dist ../dist \
		--dev-url http://localhost:5173 \
		--before-dev-command "npm run dev" \
		--before-build-command "npm run build"

# ---------------------------------------------------------------------------
# Modèle & documents
# ---------------------------------------------------------------------------
.PHONY: train
train: ## Entraîne le modèle TF-IDF sur Allociné (plusieurs minutes)
	uv run entrainement.py

.PHONY: pdf
pdf: ## Compile la description LaTeX en PDF (tectonic)
	cd docs && tectonic description.tex

# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------
.PHONY: stop
stop: ## Tue les processus restants (uvicorn / vite) sur les ports 8000 et 5173
	-pkill -f "uvicorn api.serveur" 2>/dev/null || true
	-pkill -f "vite" 2>/dev/null || true
	@echo "Processus arrêtés."

.PHONY: clean
clean: ## Supprime les artefacts de build (dist, __pycache__)
	rm -rf frontend/dist
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
	@echo "Nettoyé."
