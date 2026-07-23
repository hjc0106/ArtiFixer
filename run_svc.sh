#!/usr/bin/env bash
# Start ArtiFixer unified service:
#   - POST /v1/inference          (flowers / prepared-split smoke)
#   - POST /v1/refinement-jobs    (WorldAct object-package refine, stub by default)
set -euo pipefail
cd "$(dirname "$0")"

# Prefer a clean remove; if a prior container is wedged (nvidia entrypoint /
# zombie deviceQuery), fall back to an alternate name/port so smoke can proceed.
SVC_NAME="${ARTIFIXER_SVC_NAME:-artifixer-svc}"
SVC_PORT="${ARTIFIXER_SVC_PORT:-8000}"
if ! docker rm -f "$SVC_NAME" >/dev/null 2>&1; then
  echo "warning: could not remove $SVC_NAME; using artifixer-svc2:8001" >&2
  SVC_NAME=artifixer-svc2
  SVC_PORT=8001
  docker rm -f "$SVC_NAME" >/dev/null 2>&1 || true
fi

# --entrypoint bash skips the NVIDIA image entrypoint deviceQuery (can hang /
# zombie and leave the container unkillable). NVIDIA_DISABLE_REQUIRE=1 avoids
# soft-fail device checks when GPUs are partially occupied.
docker run --gpus all --ipc=host --init --rm -d \
  --name "$SVC_NAME" \
  --entrypoint bash \
  -p "${SVC_PORT}:8000" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -e NCCL_P2P_DISABLE=1 \
  -e NCCL_SHM_DISABLE=0 \
  -e NCCL_CROSS_NIC=1 \
  -e ARTIFIXER_JOB_ROOT=/outputs/refinement-jobs \
  -e ARTIFIXER_PIPELINE="${ARTIFIXER_PIPELINE:-stub}" \
  -e ARTIFIXER_OFFICIAL_BACKEND="${ARTIFIXER_OFFICIAL_BACKEND:-real}" \
  -e ARTIFIXER_MAX_3D_STEPS="${ARTIFIXER_MAX_3D_STEPS:-5000}" \
  -e ARTIFIXER_NUM_INFERENCE_STEPS="${ARTIFIXER_NUM_INFERENCE_STEPS:-4}" \
  -e ARTIFIXER_INFERENCE_TIMEOUT_SECONDS="${ARTIFIXER_INFERENCE_TIMEOUT_SECONDS:-0}" \
  -e ARTIFIXER_3D_TIMEOUT_SECONDS="${ARTIFIXER_3D_TIMEOUT_SECONDS:-0}" \
  -e ARTIFIXER_PROCESS_TERM_GRACE_SECONDS="${ARTIFIXER_PROCESS_TERM_GRACE_SECONDS:-10}" \
  -e ARTIFIXER_FLYAWAY_DISP_FACTOR="${ARTIFIXER_FLYAWAY_DISP_FACTOR:-0.5}" \
  -e ARTIFIXER_SERVICE_TOKEN="${ARTIFIXER_SERVICE_TOKEN:-}" \
  -v "$PWD":/workspace/artifixer \
  -v "$PWD/checkpoints/artifixer-checkpoints":/data/artifixer-checkpoints:ro \
  -v /datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers:/models/Wan2.1-T2V-14B-Diffusers:ro \
  -v /datacc05/hongjiacheng/artifixer-scenes:/data/scenes:ro \
  -v /datacc05/hongjiacheng/artifixer-outputs:/outputs \
  -v /etc/passwd:/etc/passwd:ro \
  -v /etc/group:/etc/group:ro \
  artifixer:cuda13 \
  -lc 'cd /workspace/artifixer && python -m artifixer_service.app \
    --checkpoint /data/artifixer-checkpoints/artifixer-14b.pt \
    --model-id /models/Wan2.1-T2V-14B-Diffusers \
    --save-dir /outputs/inference-jobs \
    --nproc-per-node 4 \
    --context-parallel-size 4 \
    --inference-pipeline bidirectional \
    --max-neighbors-per-encode 1'

echo "started ${SVC_NAME}"
echo "  health:      curl --noproxy '*' -sS http://127.0.0.1:${SVC_PORT}/health"
echo "  healthz:     curl --noproxy '*' -sS http://127.0.0.1:${SVC_PORT}/healthz"
echo "  inference:   ./run_client.sh"
echo "  refinement:  see worldact/scripts/run_artifixer_refinement.py"
echo "  note:        use curl --noproxy '*' if http_proxy is set"
