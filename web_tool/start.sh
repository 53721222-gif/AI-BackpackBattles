#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${DIR}/.." && pwd)"
cd "${ROOT}"

PORT="${1:-8765}"
if [[ -x "${ROOT}/.venv-win/Scripts/python.exe" ]]; then
  PY="${ROOT}/.venv-win/Scripts/python.exe"
elif [[ -x "${ROOT}/.venv-backpack-ai/bin/python" ]]; then
  PY="${ROOT}/.venv-backpack-ai/bin/python"
else
  PY="python3"
fi
exec "${PY}" -u -m web_tool.server --host 127.0.0.1 --port "${PORT}"
