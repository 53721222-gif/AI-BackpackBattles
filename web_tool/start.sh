#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${DIR}/.." && pwd)"
cd "${ROOT}"

PORT="${1:-8765}"
exec "${ROOT}/.venv-backpack-ai/bin/python" -m web_tool.server --host 127.0.0.1 --port "${PORT}"
