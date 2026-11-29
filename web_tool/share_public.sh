#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv-backpack-ai/bin/python"
CLOUDFLARED_BIN="${ROOT_DIR}/web_tool/bin/cloudflared"

PORT="${1:-8765}"
TUNNEL_MODE="${TUNNEL_MODE:-lhr}"
MAX_BUDGET="${BPB_MAX_BUDGET:-20}"
PASSWORD="${BPB_WEB_PASSWORD:-}"
REMOTE_PORT="${REMOTE_PORT:-8765}"
REMOTE_BIND="${REMOTE_BIND:-0.0.0.0}"
SSH_TARGET="${SSH_TARGET:-}"
SSH_PORT="${SSH_PORT:-22}"
SSH_IDENTITY="${SSH_IDENTITY:-}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python not found at $PYTHON_BIN" >&2
  exit 1
fi

if [[ -z "$PASSWORD" ]]; then
  PASSWORD="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_urlsafe(8))')"
fi

SERVER_LOG="${ROOT_DIR}/web_tool/server.log"
TUNNEL_LOG="${ROOT_DIR}/web_tool/tunnel.log"
rm -f "$SERVER_LOG" "$TUNNEL_LOG"

SERVER_PID=""
TUNNEL_PID=""

cleanup() {
  local code=$?
  set +e
  if [[ -n "$TUNNEL_PID" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  exit "$code"
}
trap cleanup EXIT INT TERM

echo "Starting Backpack Battles AI web server on 127.0.0.1:${PORT} (max budget: ${MAX_BUDGET}s)..."
"$PYTHON_BIN" -m web_tool.server \
  --host 127.0.0.1 \
  --port "$PORT" \
  --password "$PASSWORD" \
  --max-budget "$MAX_BUDGET" \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Server exited unexpectedly. Log:" >&2
    cat "$SERVER_LOG" >&2
    exit 1
  fi
  if "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=1).read()" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

if ! "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=1).read()" >/dev/null 2>&1; then
  echo "Server failed to become healthy on 127.0.0.1:${PORT}. Log:" >&2
  cat "$SERVER_LOG" >&2
  exit 1
fi

PUBLIC_URL=""

case "$TUNNEL_MODE" in
  lhr)
    echo "Starting public tunnel via localhost.run (SSH port 22)..."
    ssh -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null \
        -o ServerAliveInterval=30 \
        -o ExitOnForwardFailure=yes \
        -T -R "80:127.0.0.1:${PORT}" nokey@localhost.run \
        >"$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!

    for _ in $(seq 1 60); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        echo "localhost.run tunnel exited unexpectedly. Log:" >&2
        cat "$TUNNEL_LOG" >&2
        exit 1
      fi
      PUBLIC_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.lhr\.life' "$TUNNEL_LOG" | head -n1 || true)"
      if [[ -n "$PUBLIC_URL" ]]; then
        break
      fi
      sleep 0.5
    done
    ;;

  cf)
    if [[ ! -x "$CLOUDFLARED_BIN" ]]; then
      echo "Error: cloudflared not found at $CLOUDFLARED_BIN" >&2
      exit 1
    fi
    echo "Starting public tunnel via Cloudflare Quick Tunnel (http2)..."
    "$CLOUDFLARED_BIN" tunnel --protocol http2 --url "http://127.0.0.1:${PORT}" --no-autoupdate \
      >"$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!

    for _ in $(seq 1 60); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        echo "cloudflared exited unexpectedly. Log:" >&2
        cat "$TUNNEL_LOG" >&2
        exit 1
      fi
      PUBLIC_URL="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n1 || true)"
      if [[ -n "$PUBLIC_URL" ]]; then
        break
      fi
      sleep 0.5
    done
    ;;

  ssh)
    if [[ -z "$SSH_TARGET" ]]; then
      echo "Error: TUNNEL_MODE=ssh requires SSH_TARGET (e.g., SSH_TARGET=user@your-vps-ip)" >&2
      exit 1
    fi
    PUBLIC_URL="http://${SSH_TARGET#*@}:${REMOTE_PORT}"
    ;;

  *)
    echo "Error: unknown TUNNEL_MODE='$TUNNEL_MODE' (expected lhr, cf, or ssh)" >&2
    exit 1
    ;;
esac

if [[ -z "$PUBLIC_URL" ]]; then
  echo "Timed out waiting for tunnel URL. Log:" >&2
  cat "$TUNNEL_LOG" >&2
  exit 1
fi

echo ""
echo "============================================================"
echo "Public URL : ${PUBLIC_URL}"
echo "Username   : bpb (any username works)"
echo "Password   : ${PASSWORD}"
echo "Max Budget : ${MAX_BUDGET}s per solve"
echo "Tunnel Mode: ${TUNNEL_MODE}"
echo "Local URL  : http://127.0.0.1:${PORT}"
echo "============================================================"
echo "Press Ctrl+C to stop both the tunnel and the local server."
echo ""

if [[ "$TUNNEL_MODE" == "ssh" ]]; then
  echo "Connecting reverse SSH tunnel to ${SSH_TARGET}:${SSH_PORT} (${REMOTE_BIND}:${REMOTE_PORT} -> 127.0.0.1:${PORT})..."
  echo "(If prompted for your VPS SSH password, enter it below. Also ensure VPS sshd has GatewayPorts yes and port ${REMOTE_PORT} open.)"
  SSH_ARGS=(
    -p "$SSH_PORT"
    -o StrictHostKeyChecking=accept-new
    -o ServerAliveInterval=30
    -o ExitOnForwardFailure=yes
  )
  if [[ -n "$SSH_IDENTITY" ]]; then
    SSH_IDENTITY="${SSH_IDENTITY/#\~/$HOME}"
    if [[ ! -f "$SSH_IDENTITY" ]]; then
      echo "Error: SSH_IDENTITY file not found: $SSH_IDENTITY" >&2
      exit 1
    fi
    echo "Using SSH key: ${SSH_IDENTITY}"
    SSH_ARGS+=(-i "$SSH_IDENTITY" -o IdentitiesOnly=yes)
  fi
  ssh "${SSH_ARGS[@]}" -N -R "${REMOTE_BIND}:${REMOTE_PORT}:127.0.0.1:${PORT}" "$SSH_TARGET"
elif [[ "$TUNNEL_MODE" == "lhr" ]]; then
  LAST_URL="$PUBLIC_URL"
  WARNED_THROTTLE=0
  while kill -0 "$TUNNEL_PID" 2>/dev/null; do
    NEW_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.lhr\.life' "$TUNNEL_LOG" | tail -n1 || true)"
    if [[ -n "$NEW_URL" && "$NEW_URL" != "$LAST_URL" ]]; then
      LAST_URL="$NEW_URL"
      echo ""
      echo "[Notice] localhost.run rotated the temporary URL! Use this new link:"
      echo "  Public URL : ${NEW_URL}  (Password: ${PASSWORD})"
      echo ""
    fi
    if [[ "$WARNED_THROTTLE" -eq 0 ]] && grep -q "slowed by" "$TUNNEL_LOG" 2>/dev/null; then
      WARNED_THROTTLE=1
      echo "[Notice] localhost.run free tier is rate-limiting this tunnel (may cause slow loads or HTTP 502)."
      echo "         For fast stable access, switch to TUNNEL_MODE=ssh (own VPS) or TUNNEL_MODE=cf."
    fi
    sleep 2
  done
  wait "$TUNNEL_PID" || true
else
  wait "$TUNNEL_PID"
fi
