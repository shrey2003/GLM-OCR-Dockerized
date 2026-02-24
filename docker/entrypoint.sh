#!/bin/bash
# =============================================================================
# GLM-OCR Docker Entrypoint
# =============================================================================
# Starts three processes inside the container in order:
#
#   1. vLLM           – model inference server        (port $VLLM_PORT / 8080)
#   2. glmocr SDK     – OCR/layout pipeline server    (port $GLMOCR_PORT / 5002)
#   3. FastAPI app    – task REST API (public-facing)  (port $APP_PORT / 8000)
#
# Environment variables you can set at `docker run`:
#   MODEL_ID                HuggingFace model id (default: zai-org/GLM-OCR)
#   GPU_MEMORY_UTILIZATION  vLLM fraction of GPU VRAM to use (default: 0.80)
#   MAX_CONCURRENCY         Worker count & vLLM max-batch size  (default: 8)
#   TENSOR_PARALLEL_SIZE    Number of GPUs for tensor parallelism (default: 1)
#   MAX_MODEL_LEN           Max token length for vLLM context (default: 32768)
#   HF_TOKEN                HuggingFace token for private model downloads
#   VLLM_PORT               Internal vLLM port (default: 8080)
#   GLMOCR_PORT             Internal glmocr SDK port (default: 5002)
#   APP_PORT                External FastAPI port (default: 8000)
# =============================================================================

set -euo pipefail

# ── Colours ───────────────────────────────────────────────────────────────────
RED='\033[0;31m';  GREEN='\033[0;32m'
YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'

log()  { echo -e "${GREEN}[GLM-OCR]${NC} $*"; }
warn() { echo -e "${YELLOW}[GLM-OCR]${NC} $*"; }
err()  { echo -e "${RED}[GLM-OCR]${NC} $*" >&2; }

# ── Config from environment ────────────────────────────────────────────────────
MODEL_ID="${MODEL_ID:-zai-org/GLM-OCR}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
VLLM_PORT="${VLLM_PORT:-8080}"
GLMOCR_PORT="${GLMOCR_PORT:-5002}"
APP_PORT="${APP_PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-glm-ocr}"

# Pass HuggingFace token if provided
if [[ -n "${HF_TOKEN:-}" ]]; then
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
    log "HF_TOKEN set – authenticated model downloads enabled"
fi

# ── Banner ─────────────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}╔══════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║        GLM-OCR  ·  ARM64  ·  NVIDIA DGX             ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════╝${NC}"
echo ""
log "Model ID             : $MODEL_ID"
log "GPU Memory Util      : $GPU_MEMORY_UTILIZATION"
log "Max Concurrency      : $MAX_CONCURRENCY"
log "Tensor Parallel Size : $TENSOR_PARALLEL_SIZE"
log "Max Model Length     : $MAX_MODEL_LEN"
log "Ports  vLLM=$VLLM_PORT | glmocr=$GLMOCR_PORT | api=$APP_PORT"
echo ""

# ── Cleanup on exit ────────────────────────────────────────────────────────────
VLLM_PID="" ; GLMOCR_PID="" ; APP_PID=""

cleanup() {
    log "Shutting down all services…"
    [[ -n "$APP_PID"    ]] && kill "$APP_PID"    2>/dev/null || true
    [[ -n "$GLMOCR_PID" ]] && kill "$GLMOCR_PID" 2>/dev/null || true
    [[ -n "$VLLM_PID"   ]] && kill "$VLLM_PID"   2>/dev/null || true
    wait 2>/dev/null || true
    log "All services stopped."
}
trap cleanup EXIT SIGTERM SIGINT

# =============================================================================
# STEP 1 – vLLM inference server
# =============================================================================
log "► Step 1/3 — Starting vLLM server…"

# Build speculative-decoding flag (MTP only with TP=1)
SPEC_CONFIG=""
if [[ "$TENSOR_PARALLEL_SIZE" == "1" ]]; then
    SPEC_CONFIG="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":1}'"
fi

eval vllm serve "$MODEL_ID" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --allowed-local-media-path / \
    --trust-remote-code \
    $SPEC_CONFIG \
    &
VLLM_PID=$!
log "  vLLM PID=$VLLM_PID"

# ── Wait until vLLM health endpoint responds (up to 10 min for model download)
log "  Waiting for vLLM to be ready (may take a few minutes on first run)…"
MAX_VLLM_WAIT=600
ELAPSED=0
INTERVAL=10
until curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; do
    sleep "$INTERVAL"
    ELAPSED=$(( ELAPSED + INTERVAL ))
    if (( ELAPSED >= MAX_VLLM_WAIT )); then
        err "vLLM failed to start within ${MAX_VLLM_WAIT}s — aborting."
        exit 1
    fi
    # Check vLLM hasn't crashed
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        err "vLLM process exited unexpectedly — aborting."
        exit 1
    fi
    log "  …still waiting (${ELAPSED}/${MAX_VLLM_WAIT}s)"
done
log "  ✓ vLLM is ready at http://127.0.0.1:${VLLM_PORT}"

# =============================================================================
# STEP 2 – glmocr SDK Flask server
# =============================================================================
log "► Step 2/3 — Starting glmocr SDK server…"

# Write a runtime YAML config that points glmocr at the vLLM server.
# This overrides any shipped config.yaml defaults.
GLMOCR_RUNTIME_CFG="/tmp/glmocr-runtime.yaml"
cat > "$GLMOCR_RUNTIME_CFG" <<YAML
server:
  host: "127.0.0.1"
  port: ${GLMOCR_PORT}
  debug: false

logging:
  level: INFO

pipeline:
  maas:
    enabled: false

  ocr_api:
    api_url: "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
    model: "${SERVED_MODEL_NAME}"
    connect_timeout: 300
    request_timeout: 600
    connection_pool_size: 128

  enable_layout: true
  max_workers: ${MAX_CONCURRENCY}
YAML

log "  glmocr runtime config written to $GLMOCR_RUNTIME_CFG"

python3 -m glmocr.server --config "$GLMOCR_RUNTIME_CFG" &
GLMOCR_PID=$!
log "  glmocr PID=$GLMOCR_PID"

# ── Wait for glmocr health endpoint
log "  Waiting for glmocr SDK server…"
for i in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:${GLMOCR_PORT}/health" >/dev/null 2>&1; then
        log "  ✓ glmocr SDK server is ready at http://127.0.0.1:${GLMOCR_PORT}"
        break
    fi
    sleep 2
    if (( i == 30 )); then
        warn "glmocr SDK server did not respond within 60s — proceeding anyway."
    fi
done

# =============================================================================
# STEP 3 – FastAPI backend
# =============================================================================
log "► Step 3/3 — Starting FastAPI backend…"

# Export settings consumed by the FastAPI backend (pydantic-settings reads these)
export LAYOUT_OCR_URL="http://127.0.0.1:${GLMOCR_PORT}/glmocr/parse"
export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export VLLM_MODEL_NAME="$SERVED_MODEL_NAME"
export MAX_CONCURRENT_TASKS="$MAX_CONCURRENCY"
export WORKER_COUNT="$MAX_CONCURRENCY"
export GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION"

cd /app/backend
uvicorn app.main:app \
    --host 0.0.0.0 \
    --port "$APP_PORT" \
    --workers 1 \
    --log-level info &
APP_PID=$!
log "  FastAPI PID=$APP_PID"

echo ""
log "═══════════════════════════════════════════════════════"
log "  GLM-OCR is ready!  →  http://0.0.0.0:${APP_PORT}"
log "  API docs          →  http://0.0.0.0:${APP_PORT}/docs"
log "═══════════════════════════════════════════════════════"
echo ""

# ── Wait for any child to exit; re-raise to trigger cleanup trap ───────────────
wait -n "$APP_PID" "$GLMOCR_PID" "$VLLM_PID"
EXIT_CODE=$?
err "A service exited (code $EXIT_CODE) — shutting down container."
exit "$EXIT_CODE"
