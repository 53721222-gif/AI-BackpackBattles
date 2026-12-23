#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SSH_TARGET="${SSH_TARGET:-root@39.96.36.133}"
SSH_PORT="${SSH_PORT:-22}"
SSH_IDENTITY="${SSH_IDENTITY:-$HOME/Downloads/bpbai.pem}"
SSH_IDENTITY="${SSH_IDENTITY/#\~/$HOME}"
if [[ ! -f "$SSH_IDENTITY" && -f "${ROOT_DIR}/bpbai.pem" ]]; then
  SSH_IDENTITY="${ROOT_DIR}/bpbai.pem"
fi
REMOTE_DIR="${REMOTE_DIR:-/opt/backpack-ai}"
PORT="${PORT:-8765}"
MAX_BUDGET="${BPB_MAX_BUDGET:-20}"
MAX_QUEUE="${BPB_MAX_QUEUE:-2}"
PASSWORD="${BPB_WEB_PASSWORD:-}"
CHUNK_SIZE="${CHUNK_SIZE:-262144}" # 256 KB per resumable SSH chunk
EXISTING_TAR="${EXISTING_TAR:-}"
EXISTING_SHA="${EXISTING_SHA:-}"

if [[ ! -f "$SSH_IDENTITY" ]]; then
  echo "Error: SSH private key not found at $SSH_IDENTITY" >&2
  exit 1
fi

CTRL_SOCK="/tmp/bpb_ssh_cm_$$"
SSH_OPTS=(
  -p "$SSH_PORT"
  -i "$SSH_IDENTITY"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=15
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -o ControlMaster=auto
  -o "ControlPath=${CTRL_SOCK}"
  -o ControlPersist=60
)

TMP_TAR="$(mktemp /tmp/bpb_cloud_bundle.XXXXXX.tar.xz)"
cleanup() {
  ssh -S "$CTRL_SOCK" -O exit "$SSH_TARGET" >/dev/null 2>&1 || true
  rm -f "$TMP_TAR" "$CTRL_SOCK"
}
trap cleanup EXIT

if [[ -n "$EXISTING_TAR" && -n "$EXISTING_SHA" ]]; then
  REMOTE_TAR="$EXISTING_TAR"
  TAR_SHA="$EXISTING_SHA"
  echo "[1-2/4] Reusing already-uploaded remote bundle: ${REMOTE_TAR}"
else
  echo "[1/4] Packing minimal runtime bundle (.tar.xz: code + v5 weights + AVIF cache + JSONs)..."
  COPYFILE_DISABLE=1 tar -C "$ROOT_DIR" -cJf "$TMP_TAR" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".DS_Store" \
    --exclude="._*" \
    --exclude="backpack_ai/tests" \
    --exclude="native_sim/obj" \
    --exclude="native_sim/libgdcore.dylib" \
    --exclude="native_sim/libgdcore.so" \
    --exclude="web_tool/bin" \
    --exclude="web_tool/*.log" \
    --exclude="web_tool/user_presets.json" \
    --exclude="backpack_v3/buy/RANKED.md" \
    --exclude="backpack_v3/native_fast/*.pdb" \
    --exclude="backpack_v3/native_fast/*.lib" \
    --exclude="shards/*.bin" \
    --exclude="assets/sprites" \
    --exclude="dist/native_1_1_10/libgdcore.dll" \
    --exclude="dist/*.zip" \
    backpack_ai \
    backpack_v2 \
    backpack_v3 \
    engine \
    native_sim \
    simulator \
    shards/decode_corpus.py \
    web_tool \
    assets \
    dist/native_1_1_10/gd_core_runtime.json \
    dist/native_1_1_10/manifest.json \
    dist/native_1_1_10/sim.py \
    oracle/Items/Tiles \
    oracle/Interface/GoldStar.png \
    oracle/Interface/SilverStar.png \
    oracle/Interface/BronzeStar.png \
    oracle/Assets/Icon_Lightning.png \
    output/backpack_v2/semantic_catalog.npz \
    output/backpack_v2/corpus/train_opponents.json \
    output/backpack_v3/causal_physics_1_1_10.npz \
    output/backpack_v3/checkpoints/v5_r5_best.pt \
    output/backpack_v3/checkpoints/affinity_r5_best.pt \
    output/backpack_v3/checkpoints/spatial_policy_v5_r5.pt

  TAR_BYTES="$(wc -c < "$TMP_TAR" | tr -d ' ')"
  if command -v sha256sum >/dev/null 2>&1; then
    TAR_SHA="$(sha256sum "$TMP_TAR" | awk '{print $1}')"
  else
    TAR_SHA="$(shasum -a 256 "$TMP_TAR" | awk '{print $1}')"
  fi
  REMOTE_TAR="/tmp/bpb_cloud_${TAR_SHA:0:12}.tar.xz"
  echo "      Bundle: $((TAR_BYTES / 1024)) KB (sha256=${TAR_SHA:0:12})"

  echo "[2/4] Uploading bundle to ${SSH_TARGET} in resumable $((CHUNK_SIZE / 1024)) KB chunks..."
  REMOTE_BYTES="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "stat -c%s '$REMOTE_TAR' 2>/dev/null || echo 0" | tr -d '[:space:]')"
  if [[ "$REMOTE_BYTES" -gt "$TAR_BYTES" ]]; then
    ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "rm -f '$REMOTE_TAR'"
    REMOTE_BYTES=0
  fi

  OFFSET="$REMOTE_BYTES"
  while [[ "$OFFSET" -lt "$TAR_BYTES" ]]; do
    REM=$((TAR_BYTES - OFFSET))
    LEN="$CHUNK_SIZE"
    if [[ "$REM" -lt "$LEN" ]]; then
      LEN="$REM"
    fi
    OK=0
    for attempt in 1 2 3 4 5 6; do
      if python3 -c "import sys; f=open('$TMP_TAR','rb'); f.seek($OFFSET); sys.stdout.buffer.write(f.read($LEN))" \
        | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cat >> '$REMOTE_TAR'"; then
        OK=1
        break
      fi
      echo "      chunk at offset=${OFFSET} failed (attempt ${attempt}/6), retrying..." >&2
      REMOTE_NOW="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "stat -c%s '$REMOTE_TAR' 2>/dev/null || echo 0" | tr -d '[:space:]')"
      if [[ "$REMOTE_NOW" -gt "$TAR_BYTES" ]]; then
        echo "Error: remote file exceeded expected size; aborting." >&2
        exit 1
      fi
      OFFSET="$REMOTE_NOW"
      REM=$((TAR_BYTES - OFFSET))
      LEN="$CHUNK_SIZE"
      if [[ "$REM" -lt "$LEN" ]]; then
        LEN="$REM"
      fi
      sleep 2
    done
    if [[ "$OK" -ne 1 ]]; then
      echo "Error: upload failed after retries at offset=${OFFSET}" >&2
      exit 1
    fi
    OFFSET=$((OFFSET + LEN))
    PCT=$((OFFSET * 100 / TAR_BYTES))
    echo "      uploaded ${PCT}% ($((OFFSET / 1024)) / $((TAR_BYTES / 1024)) KB)"
  done
fi

echo "[3/4] Verifying checksum, provisioning cloud environment, compiling native_sim, and starting service..."
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" bash -s -- "$REMOTE_DIR" "$PORT" "$MAX_BUDGET" "$MAX_QUEUE" "${PASSWORD:-__AUTO__}" "$REMOTE_TAR" "$TAR_SHA" <<'REMOTE_EOF'
set -euo pipefail

REMOTE_DIR="$1"
PORT="$2"
MAX_BUDGET="$3"
MAX_QUEUE="$4"
REQ_PASSWORD="$5"
REMOTE_TAR="$6"
EXPECTED_SHA="$7"

if [[ "$REQ_PASSWORD" == "__AUTO__" ]]; then
  REQ_PASSWORD=""
fi

ACTUAL_SHA="$(sha256sum "$REMOTE_TAR" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Checksum mismatch! expected=$EXPECTED_SHA actual=$ACTUAL_SHA" >&2
  rm -f "$REMOTE_TAR"
  exit 1
fi

# 1. Ensure 2GB swap for 1.6GiB RAM safety during C++ compile and PyTorch inference
if ! swapon --show | grep -q '/swapfile'; then
  if [[ ! -f /swapfile ]]; then
    echo "Creating 2G swapfile..."
    fallocate -l 2G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
  fi
  swapon /swapfile
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi
fi
sysctl -w vm.swappiness=10 >/dev/null 2>&1 || true
echo 'vm.swappiness=10' >/etc/sysctl.d/99-bpb-swap.conf

# 2. Ensure C++ compiler (g++) is installed
if ! command -v g++ >/dev/null 2>&1; then
  echo "Installing gcc-c++..."
  dnf install -y gcc-c++
fi

# 3. Extract application files
mkdir -p "$REMOTE_DIR"
tar -xJf "$REMOTE_TAR" -C "$REMOTE_DIR"
rm -f "$REMOTE_TAR"

# 4. Setup Python venv + CPU-only PyTorch & NumPy
VENV_DIR="${REMOTE_DIR}/.venv"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  python3 -m venv "$VENV_DIR"
fi

if ! "${VENV_DIR}/bin/python" -c "import torch, numpy" >/dev/null 2>&1; then
  "${VENV_DIR}/bin/pip" install --no-cache-dir --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
  "${VENV_DIR}/bin/pip" install --no-cache-dir numpy -i https://mirrors.aliyun.com/pypi/simple/
  "${VENV_DIR}/bin/pip" install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    || "${VENV_DIR}/bin/pip" install --no-cache-dir torch -i https://mirrors.aliyun.com/pypi/simple/
fi

# 5. Build native_sim/libgdcore.so on Linux
cd "$REMOTE_DIR"
if [[ ! -f native_sim/libgdcore.so ]] || find native_sim -maxdepth 3 -name '*.cpp' -newer native_sim/libgdcore.so | grep -q .; then
  echo "Compiling native_sim/libgdcore.so..."
  "${VENV_DIR}/bin/python" -m native_sim.build
fi

# 6. Prepare .env (password disabled by default unless BPB_WEB_PASSWORD is set)
ENV_FILE="${REMOTE_DIR}/.env"
FINAL_PWD="$REQ_PASSWORD"

cat >"$ENV_FILE" <<EOF
BPB_WEB_PASSWORD=${FINAL_PWD}
BPB_MAX_BUDGET=${MAX_BUDGET}
OMP_NUM_THREADS=2
MKL_NUM_THREADS=2
OPENBLAS_NUM_THREADS=2
MALLOC_ARENA_MAX=2
MALLOC_TRIM_THRESHOLD_=65536
MALLOC_MMAP_THRESHOLD_=65536
EOF
chmod 600 "$ENV_FILE"

# Prevent 2MB THP pages from inflating small-RAM Python/PyTorch heaps (and persist across reboots)
if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  echo madvise >/sys/kernel/mm/transparent_hugepage/enabled || true
fi
echo 'w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise' >/etc/tmpfiles.d/bpb-thp.conf

# 7. Install & enable systemd service for 24x7 operation (with malloc trim + idle RSS recycle)
cat >/etc/systemd/system/backpack-ai-web.service <<EOF
[Unit]
Description=Backpack Battles AI v5 Placement Web Visualizer
After=network.target

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${VENV_DIR}/bin/python -u -m web_tool.server --host 0.0.0.0 --port ${PORT} --max-queue ${MAX_QUEUE} --threads 2 --max-opponents-per-round 60 --recycle-rss-mb 980
Restart=always
RestartSec=2
MemoryHigh=1320M
MemoryMax=1420M
MemorySwapMax=256M
OOMScoreAdjust=500

[Install]
WantedBy=multi-user.target
EOF

# 8. Install 1-minute self-healing healthcheck watchdog timer
cat >"${REMOTE_DIR}/healthcheck.sh" <<EOF
#!/usr/bin/env bash
set -u
URL="http://127.0.0.1:${PORT}/api/health"
if ! curl -fsS --max-time 8 "\$URL" >/dev/null 2>&1; then
  sleep 4
  if ! curl -fsS --max-time 8 "\$URL" >/dev/null 2>&1; then
    echo "[healthcheck] /api/health unresponsive, restarting backpack-ai-web" >&2
    systemctl restart backpack-ai-web
  fi
fi
EOF
chmod +x "${REMOTE_DIR}/healthcheck.sh"

cat >/etc/systemd/system/backpack-ai-health.service <<EOF
[Unit]
Description=Healthcheck watchdog for Backpack Battles AI web service

[Service]
Type=oneshot
ExecStart=${REMOTE_DIR}/healthcheck.sh
EOF

cat >/etc/systemd/system/backpack-ai-health.timer <<EOF
[Unit]
Description=Run Backpack Battles AI healthcheck every 60s

[Timer]
OnBootSec=60s
OnUnitActiveSec=60s
AccuracySec=10s

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable backpack-ai-web >/dev/null
systemctl restart backpack-ai-web
systemctl enable --now backpack-ai-health.timer >/dev/null

echo "Waiting for service health check..."
for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/api/health" >/tmp/bpb_health.json 2>/dev/null; then
    break
  fi
  sleep 0.5
done

cat /tmp/bpb_health.json
echo ""
rm -f /tmp/bpb_health.json
systemctl --no-pager --full status backpack-ai-web | head -n 18
echo "DEPLOYED_PASSWORD=${FINAL_PWD}"
REMOTE_EOF

echo "[4/4] Deployment completed!"
