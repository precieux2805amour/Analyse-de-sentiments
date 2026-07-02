#!/usr/bin/env bash
#
# dev.sh — Lance toute la stack en une commande.
#
#   ./dev.sh           backend (FastAPI) + frontend web (Vite)   -> navigateur
#   ./dev.sh tauri     backend (FastAPI) + fenêtre native Tauri  -> desktop
#
# Ctrl+C arrête proprement les deux processus.

set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-web}"
PORT_API=8000
PORT_WEB=5173

# --- Arrêt propre de tout le groupe de processus au Ctrl+C / sortie ---------
trap 'echo; echo "Arrêt de la stack…"; trap - INT TERM EXIT; kill 0' INT TERM EXIT

# --- Vérifs rapides ---------------------------------------------------------
command -v uv  >/dev/null || { echo "❌ 'uv' introuvable."; exit 1; }
command -v npm >/dev/null || { echo "❌ 'npm' introuvable."; exit 1; }

# Dépendances frontend (installées au premier lancement seulement)
if [ ! -d frontend/node_modules ]; then
  echo "📦 Installation des dépendances frontend (premier lancement)…"
  (cd frontend && npm install)
fi

# --- 1. Backend Python (FastAPI) -------------------------------------------
echo "🐍 Backend FastAPI       → http://localhost:${PORT_API}/api/sante"
uv run uvicorn api.serveur:app --port "${PORT_API}" --reload &

# --- 2. Frontend ------------------------------------------------------------
if [ "$MODE" = "tauri" ]; then
  if [ ! -d frontend/src-tauri ]; then
    echo "❌ Tauri non initialisé. Lance d'abord :"
    echo "   cd frontend && npx tauri init --ci --app-name 'Sentiments FR' \\"
    echo "     --window-title 'Analyse de sentiments' --frontend-dist ../dist \\"
    echo "     --dev-url http://localhost:${PORT_WEB} \\"
    echo "     --before-dev-command 'npm run dev' --before-build-command 'npm run build'"
    exit 1
  fi
  echo "🖥️  Fenêtre native Tauri (compilation Rust au 1er lancement, patiente…)"
  (cd frontend && npm run tauri dev) &
else
  echo "🌐 Frontend Vite         → http://localhost:${PORT_WEB}"
  (cd frontend && npm run dev) &
fi

echo "✅ Stack lancée. Ctrl+C pour tout arrêter."
wait
