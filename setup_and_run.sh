#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r backend/requirements.txt
else
  source .venv/bin/activate
fi

if [ ! -d "frontend/dist" ]; then
  (cd frontend && npm install && npm run build)
fi

python -m backend.verify_models
echo "Opening http://127.0.0.1:8000 ..."
(sleep 2 && (xdg-open http://127.0.0.1:8000 || open http://127.0.0.1:8000) >/dev/null 2>&1) &
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
