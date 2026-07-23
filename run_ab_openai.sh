#!/usr/bin/env bash
set -euo pipefail


export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_CROSS_NIC=1
PACKAGE_ROOT="${PACKAGE_ROOT:-/data/dining_artifixer_ab_input}"
ARTIFIXER_REPO="${ARTIFIXER_REPO:-/workspace/artifixer}"
CHECKPOINT_PT="${CHECKPOINT_PT:-/checkpoints/artifixer-14b.pt}"
MODEL_ID="${MODEL_ID:-/models/Wan2.1-T2V-14B-Diffusers}"
OPENAI_ENV="${OPENAI_ENV:-/workspace/artifixer/openai.env}"
PREP_STEPS="${PREP_STEPS:-10000}"
AF3D_STEPS="${AF3D_STEPS:-30000}"
NUM_VIEWS="${NUM_VIEWS:-6}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-${NPROC_PER_NODE}}"
INFERENCE_PIPELINE="${INFERENCE_PIPELINE:-$([[ "${NPROC_PER_NODE}" -gt 1 ]] && echo bidirectional || echo kv_cache)}"
MASTER_PORT="${MASTER_PORT:-29620}"
METRIC_SCALE="0.06314650372399983"

test -f "${CHECKPOINT_PT}"
test -d "${MODEL_ID}"
test -f "${MODEL_ID}/text_encoder/config.json"
test -f "${MODEL_ID}/tokenizer/tokenizer_config.json"
test -f "${OPENAI_ENV}"

set -a
# shellcheck disable=SC1090
source "${OPENAI_ENV}"
set +a

: "${OPENAI_API_KEY:?OPENAI_API_KEY is missing from ${OPENAI_ENV}}"
: "${OPENAI_API_BASE:?OPENAI_API_BASE is missing from ${OPENAI_ENV}}"
: "${OPENAI_MODEL:?OPENAI_MODEL is missing from ${OPENAI_ENV}}"

cd "${ARTIFIXER_REPO}"

if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
    inference_launcher=(
        python -m torch.distributed.run
        "--nproc_per_node=${NPROC_PER_NODE}"
        "--master_port=${MASTER_PORT}"
        -m model_eval.run_inference
    )
else
    inference_launcher=(python -m model_eval.run_inference)
fi

for group in A_clean6 B_shadow2; do
    scene_id="dining_${group}"
    run_root="${PACKAGE_ROOT}/runs/${group}"
    prepared="${run_root}/prepared/${scene_id}"
    direct="${run_root}/direct"
    af3d="${run_root}/artifixer3d"

    mkdir -p "${run_root}"

    python -m data_processing.prepare_colmap_artifixer_inputs \
        --colmap_dir "${PACKAGE_ROOT}/common/colmap_scene" \
        --output_root "${prepared}" \
        --selected_image_names_file "${PACKAGE_ROOT}/groups/${group}/selected_images.txt" \
        --metric_scale "${METRIC_SCALE}" \
        --reconstruction_steps "${PREP_STEPS}" \
        --caption_backend openai \
        --text_encoder_model_id "${MODEL_ID}"

    "${inference_launcher[@]}" \
        --evalset reconstructed_colmap \
        --checkpoint_pt "${CHECKPOINT_PT}" \
        --model_id "${MODEL_ID}" \
        --save_dir "${direct}" \
        --split_path "${prepared}/split.json" \
        --render_trajectory all_frames \
        --num_views "${NUM_VIEWS}" \
        --inference_pipeline "${INFERENCE_PIPELINE}" \
        --context_parallel_size "${CONTEXT_PARALLEL_SIZE}" \
        --save_frame_outputs_only \
        --replace_if_exists

    mapfile -t pred_dirs < <(find "${direct}" -type d -path "*/${scene_id}/frames/batch_0000/pred" | sort)
    if [[ "${#pred_dirs[@]}" -ne 1 ]]; then
        echo "Expected exactly one prediction directory for ${scene_id}, found ${#pred_dirs[@]}" >&2
        printf '%s\n' "${pred_dirs[@]:-}" >&2
        exit 1
    fi
    pred_dir="${pred_dirs[0]}"

    python -m data_processing.run_artifixer3d \
        --scene_root "${prepared}" \
        --artifixer_frames_dir "${pred_dir}" \
        --output_root "${af3d}" \
        --artifixer3d_steps "${AF3D_STEPS}"

    checkpoint="${af3d}/runs/${scene_id}/${scene_id}/ours_${AF3D_STEPS}/ckpt_${AF3D_STEPS}.pt"
    render_dir="${af3d}/recon_results/${scene_id}/artifixer3d/${scene_id}/ours_${AF3D_STEPS}"
    test -f "${checkpoint}"
    test -d "${render_dir}/renders"

    {
        echo "group=${group}"
        echo "scene_id=${scene_id}"
        echo "prepared=${prepared}"
        echo "predictions=${pred_dir}"
        echo "checkpoint=${checkpoint}"
        echo "render_dir=${render_dir}"
    } > "${run_root}/result.env"
done

echo "A/B OpenAI-caption inference complete. Results are under ${PACKAGE_ROOT}/runs/."
