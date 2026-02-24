#!/bin/bash
# =============================================================================
# build-push.sh  –  Build the GLM-OCR ARM64 image and push to Docker Hub
# =============================================================================
# Prerequisites:
#   1. docker buildx installed and a builder with arm64 support available:
#        docker buildx create --use --name arm64-builder
#   2. Logged in to Docker Hub:
#        docker login -u shrey2003
#
# Usage:
#   # From the repo root:
#   bash docker/build-push.sh
#
#   # Override image name / tag:
#   IMAGE=myuser/glm-ocr TAG=v1.2 bash docker/build-push.sh
#
#   # Build only (no push):
#   PUSH=false bash docker/build-push.sh
#
#   # Multi-platform (arm64 + amd64):
#   PLATFORMS=linux/arm64,linux/amd64 bash docker/build-push.sh
# =============================================================================

set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-shrey2003/glm-ocr-dockerized}"
TAG="${TAG:-arm64}"
PLATFORMS="${PLATFORMS:-linux/arm64}"
PUSH="${PUSH:-true}"
BUILDER="${BUILDER:-arm64-builder}"
DOCKERFILE="docker/Dockerfile.arm64"

FULL_IMAGE="${IMAGE}:${TAG}"

# ── Colours ───────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log()  { echo -e "${GREEN}[build-push]${NC} $*"; }
warn() { echo -e "${YELLOW}[build-push]${NC} $*"; }

# ── Pre-flight checks ─────────────────────────────────────────────────────────
cd "$(dirname "$0")/.."   # always run from repo root
log "Working directory: $(pwd)"
log "Image            : ${FULL_IMAGE}"
log "Platforms        : ${PLATFORMS}"
log "Dockerfile       : ${DOCKERFILE}"

if ! docker buildx inspect "$BUILDER" &>/dev/null; then
    warn "Builder '$BUILDER' not found — creating it…"
    docker buildx create --name "$BUILDER" --driver docker-container --use
fi
docker buildx use "$BUILDER"

# ── Build ─────────────────────────────────────────────────────────────────────
log "Building image (this will take a while)…"
BUILD_ARGS=(
    buildx build
    --platform "${PLATFORMS}"
    --file     "${DOCKERFILE}"
    --tag      "${FULL_IMAGE}"
    # also tag as :latest for arm64 convenience
    --tag      "${IMAGE}:latest-arm64"
    --label    "org.opencontainers.image.title=GLM-OCR ARM64"
    --label    "org.opencontainers.image.description=GLM-OCR vLLM inference + FastAPI backend on ARM64 CUDA"
    --label    "org.opencontainers.image.created=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    --label    "org.opencontainers.image.source=https://github.com/shrey2003/GLM-OCR-Dockerized"
    .
)

if [[ "$PUSH" == "true" ]]; then
    BUILD_ARGS+=(--push)
    log "Will push to Docker Hub after build."
else
    BUILD_ARGS+=(--load)
    warn "PUSH=false — image will be loaded locally (single platform only)."
fi

docker "${BUILD_ARGS[@]}"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}══════════════════════════════════════════════════════════${NC}"
log "Done!  Image: ${FULL_IMAGE}"
if [[ "$PUSH" == "true" ]]; then
    log "Pushed to Docker Hub."
    echo ""
    log "To run on your NVIDIA DGX (arm64):"
    echo ""
    echo "  docker run --gpus all \\"
    echo "    --name glm-ocr-arm64 \\"
    echo "    -p 8000:8000 \\"
    echo "    -e MAX_CONCURRENCY=14 \\"
    echo "    -e GPU_MEMORY_UTILIZATION=0.65 \\"
    echo "    -e HF_TOKEN=<your_token> \\"
    echo "    ${FULL_IMAGE}"
    echo ""
fi
echo -e "${BLUE}══════════════════════════════════════════════════════════${NC}"
