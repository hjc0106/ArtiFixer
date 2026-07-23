#!/usr/bin/env bash
# Shared defensive GPU helpers for run_art*.sh (mirrors exp.py cleanup intent).
# Source from repo root:  source "$(dirname "$0")/run_art_common.sh"

export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-0}
export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-1}

art_log_gpu() {
  local label=${1:-gpu}
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[art-gpu] ${label}:"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null || true
  fi
}

# Host-side: ensure a named container is torn down on Ctrl-C / failure so NCCL
# workers cannot linger and pin VRAM after the launcher exits.
art_register_container_trap() {
  ART_CONTAINER_NAME=$1
  art_cleanup_container() {
    if [[ -n "${ART_CONTAINER_NAME:-}" ]] && docker inspect "$ART_CONTAINER_NAME" >/dev/null 2>&1; then
      echo "[art-gpu] stopping container ${ART_CONTAINER_NAME} (best-effort VRAM release)" >&2
      docker rm -f "$ART_CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
    art_log_gpu "after-container-stop"
  }
  trap art_cleanup_container EXIT INT TERM
}

# Inner-container snippet: wrap torchrun so EXIT always drops CUDA caches.
# Usage inside docker -lc:  eval "$(art_inner_cleanup_preamble)"; torchrun ...
art_inner_cleanup_preamble() {
  cat <<'EOF'
set -euo pipefail
_art_inner_release() {
  python - <<'PY' || true
try:
    from model_training.utils.gpu_cleanup import cleanup_distributed_cuda, release_cuda_memory
    try:
        cleanup_distributed_cuda()
    except Exception:
        release_cuda_memory()
except Exception as exc:
    print(f"[art-gpu] inner cleanup skipped: {exc}", flush=True)
PY
}
trap _art_inner_release EXIT INT TERM
EOF
}
