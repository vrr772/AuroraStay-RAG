#!/usr/bin/env bash
set -euo pipefail

mkdir -p .run_logs

if [[ -f .run_logs/backend.pid ]] && kill -0 "$(cat .run_logs/backend.pid)" 2>/dev/null; then
  echo "AuroraStay API is already running."
else
  nohup python -u backend/app.py > .run_logs/backend.log 2>&1 &
  echo "$!" > .run_logs/backend.pid
fi

if [[ -f .run_logs/frontend.pid ]] && kill -0 "$(cat .run_logs/frontend.pid)" 2>/dev/null; then
  echo "AuroraStay frontend is already running."
else
  nohup streamlit run frontend/app.py \
    --server.address 0.0.0.0 \
    --server.port 8501 \
    > .run_logs/frontend.log 2>&1 &
  echo "$!" > .run_logs/frontend.pid
fi
