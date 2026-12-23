#!/usr/bin/env bash
cd "$(dirname "$0")/.."; [ -f .env ] && set -a && . ./.env && set +a
echo "Open http://127.0.0.1:8000"; exec python3 -m uvicorn main:app --app-dir backend --port 8000
