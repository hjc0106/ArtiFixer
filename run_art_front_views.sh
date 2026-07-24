#!/usr/bin/env bash
# 4-GPU ArtiFixer inference on the upper-hemisphere / front_views trajectory.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=run_art_common.sh
source "${SCRIPT_DIR}/run_art_common.sh"

export ARTIFIXER_CHECKPOINT_HOST=${ARTIFIXER_CHECKPOINT_HOST:-/datacc05/hongjiacheng/artifixer-checkpoints/artifixer-14b.pt}
export WAN_MODEL_HOST=${WAN_MODEL_HOST:-/datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers}

SCENE_ID=${SCENE_ID:-white_pickup_1_front_views}
SPLIT_PATH=${SPLIT_PATH:-worldact/outputs/parking_lot_best/artifixer_prepared_stage2/${SCENE_ID}/split.json}
SAVE_DIR=${SAVE_DIR:-worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views}
CONTAINER_NAME=${CONTAINER_NAME:-artifixer-run-front-views-$$}
NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-4,5,6,7}

art_log_gpu "before-run"
art_register_container_trap "${CONTAINER_NAME}"

docker run --rm \
    --name "${CONTAINER_NAME}" \
    --runtime=nvidia \
    -e NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES}" \
    --ipc=host \
    --shm-size=64g \
    --entrypoint bash \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e USER="$(id -un)" \
    -e LOGNAME="$(id -un)" \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    -e TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    -e OMP_NUM_THREADS=8 \
    -e MKL_NUM_THREADS=8 \
    -e NCCL_P2P_DISABLE=1 \
    -e NCCL_SHM_DISABLE=0 \
    -e NCCL_CROSS_NIC=1 \
    -e TORCH_HOME=/cache/torch \
    -e HF_HOME=/cache/huggingface \
    -e XDG_CACHE_HOME=/cache/xdg \
    -v /etc/passwd:/etc/passwd:ro \
    -v /etc/group:/etc/group:ro \
    -v "$PWD":/workspace/artifixer \
    -v "$ARTIFIXER_CHECKPOINT_HOST":/data/artifixer-checkpoints/artifixer-14b.pt:ro \
    -v "$WAN_MODEL_HOST":/models/Wan2.1-T2V-14B-Diffusers:ro \
    -v /datacc05/hongjiacheng/artifixer-cache:/cache \
    -w /workspace/artifixer \
    artifixer:cuda13-gsplat \
    -lc "
      $(art_inner_cleanup_preamble)
      python -m torch.distributed.run \\
        --nproc_per_node=4 \\
        --master_port=29611 \\
        -m model_eval.run_inference \\
        --evalset reconstructed_colmap \\
        --checkpoint_pt /data/artifixer-checkpoints/artifixer-14b.pt \\
        --model_id /models/Wan2.1-T2V-14B-Diffusers \\
        --save_dir ${SAVE_DIR} \\
        --split_path ${SPLIT_PATH} \\
        --scene_id ${SCENE_ID} \\
        --render_trajectory trajectory \\
        --inference_pipeline bidirectional \\
        --context_parallel_size 4 \\
        --num_inference_steps 4 \\
        --distributed_timeout_minutes 60 \\
        --max_neighbors_per_encode 1 \\
        --save_frame_outputs_only \\
        --replace_if_exists
    "
