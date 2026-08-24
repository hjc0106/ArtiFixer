#!/usr/bin/env bash
# Run the tan-tank ArtiFixer preparation, analysis, and fixed V6-A inference workflow.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

log() {
  printf '[tank-v6a] %s\n' "$*"
}

has_npy() {
  local directory=$1
  compgen -G "${directory}/*.npy" >/dev/null
}

usage() {
  cat <<'EOF'
Usage:
  ./scripts/run_tank.sh [stage]

Stages:
  infer             Run fixed V6-A inference using existing analysis (default)
  analyze           Generate full-tank ROI, direction consistency, and disorder maps
  prepare           Run prepare_package, prepare_scene, regenerate, install_caption
  prepare_package   Prepare the WorldAct object package only
  prepare_scene     Prepare the ArtiFixer reconstruction scene only
  regenerate        Regenerate the front-view camera trajectory only
  install_caption   Install the existing strict tank caption only
  all               Run prepare, analyze, then V6-A inference
  check             Validate inputs and print output locations

Useful overrides:
  INFER_GPUS=4,5,6,7 ANALYSIS_GPU=4
  FORCE_ANALYSIS=1                 Recompute existing analysis outputs
  SAVE_DIR=...                     Select a new inference output directory
  DOCKER_IMAGE=artifixer:cuda13-gsplat
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

RUN_STAGE=${1:-infer}

# Tank experiment layout. Every value remains overrideable from the shell.
export OBJECT_ID=${OBJECT_ID:-0}
export SCENE_ID=${SCENE_ID:-tan_tank_24}
export SCENE_FRONT=${SCENE_FRONT:-tan_tank_24_front_views}

export EXP_ROOT=${EXP_ROOT:-worldact_exp/tank_pipeline_plus}
export PIPELINE_ROOT=${PIPELINE_ROOT:-${EXP_ROOT}/artifixer_front_views_tank24}
export PREPARED_ROOT=${PREPARED_ROOT:-${PIPELINE_ROOT}/prepared}
export PREPARED_SCENE=${PREPARED_SCENE:-${PREPARED_ROOT}/${SCENE_FRONT}}

export STAGE_DIR=${STAGE_DIR:-${EXP_ROOT}/stage1}
export PLY=${PLY:-${EXP_ROOT}/stage2/object_0_foreground_tan_battle_tank_marked_24/object_0_foreground_tan_battle_tank_marked_24_final.ply}
export PACKAGE_OUT=${PACKAGE_OUT:-${PIPELINE_ROOT}/package}
export PACKAGE_DIR=${PACKAGE_DIR:-${PACKAGE_OUT}/object_${OBJECT_ID}/object_package}

export CAPTION_MODE=${CAPTION_MODE:-text}
export CAPTION_H5=${CAPTION_H5:-${PREPARED_ROOT}/_captions/${SCENE_ID}/caption_tank_strict.h5}
export CAPTION_NAME=${CAPTION_NAME:-caption_tank_strict.h5}
export CONFIG=${CONFIG:-worldact/configs/artifixer/car_front_views.yaml}

export DOCKER_IMAGE=${DOCKER_IMAGE:-artifixer:cuda13-gsplat}
export CAPTION_GPU=${CAPTION_GPU:-4}
export PREPARE_GPU=${PREPARE_GPU:-4}
export REGEN_GPU=${REGEN_GPU:-4}
export INFER_GPUS=${INFER_GPUS:-4,5,6,7}
export ANALYSIS_GPU=${ANALYSIS_GPU:-4}

export RECON_ROOT=${RECON_ROOT:-${PREPARED_SCENE}/recon_results/${SCENE_FRONT}/reconstruction/${SCENE_FRONT}/ours_0}
export RENDER_DIR=${RENDER_DIR:-${RECON_ROOT}/renders}
export OPACITY_DIR=${OPACITY_DIR:-${RECON_ROOT}/opacity}
export FULL_TANK_ROI=${FULL_TANK_ROI:-${PREPARED_SCENE}/full_tank_roi}
export DIRECTION_ROOT=${DIRECTION_ROOT:-${PREPARED_SCENE}/gaussian_direction_consistency_v1_full_tank}
export TEXTURE_ANALYSIS=${TEXTURE_ANALYSIS:-${PREPARED_SCENE}/texture_disorder_v6a_inputs}
export LEGACY_TEXTURE_SCORE_ROOT=${LEGACY_TEXTURE_SCORE_ROOT:-${PREPARED_SCENE}/texture_disorder_v4_scores}
export LEGACY_PRIORITY_ROOT=${LEGACY_PRIORITY_ROOT:-${PREPARED_SCENE}/texture_disorder_v1_full_tank}

WORLDACT_PYTHON=${WORLDACT_PYTHON:-/home/hongjiacheng/miniconda3/envs/worldact/bin/python}
FORCE_ANALYSIS=${FORCE_ANALYSIS:-0}
ANALYSIS_PYTHONPATH=${ANALYSIS_PYTHONPATH:-${REPO_ROOT}:${REPO_ROOT}/worldact:${REPO_ROOT}/thirdparty/3DGRUT-ArtiFixer}

run_front_stage() {
  local stage=$1
  log "front-view stage: ${stage}"
  STAGE="${stage}" ./scripts/run_artifixer_front_views_pipeline.sh
}

prepare_all() {
  [[ -f "${PLY}" ]] || { echo "Missing tank PLY: ${PLY}" >&2; exit 1; }
  [[ -f "${CAPTION_H5}" ]] || { echo "Missing strict tank caption: ${CAPTION_H5}" >&2; exit 1; }
  run_front_stage prepare_package
  run_front_stage prepare_scene
  run_front_stage regenerate
  run_front_stage install_caption
}

replace_arg=()
if [[ "${FORCE_ANALYSIS}" == "1" ]]; then
  replace_arg=(--replace)
fi

generate_roi() {
  if has_npy "${FULL_TANK_ROI}" && [[ "${FORCE_ANALYSIS}" != "1" ]]; then
    log "reuse full-tank ROI: ${FULL_TANK_ROI}"
    return
  fi
  [[ -d "${OPACITY_DIR}" ]] || { echo "Missing opacity directory: ${OPACITY_DIR}" >&2; exit 1; }
  [[ -d "${RENDER_DIR}" ]] || { echo "Missing render directory: ${RENDER_DIR}" >&2; exit 1; }
  log "generate full-tank ROI"
  "${WORLDACT_PYTHON}" scripts/generate_artifixer_full_tank_roi.py \
    --opacity-dir "${OPACITY_DIR}" \
    --render-dir "${RENDER_DIR}" \
    --output-dir "${FULL_TANK_ROI}" \
    --opacity-threshold 0.01 \
    --close-radius 8 \
    --dilate-radius 5 \
    --edge-blur-radius 2.0 \
    "${replace_arg[@]}"
}

generate_direction_metrics() {
  if [[ -f "${DIRECTION_ROOT}/gaussian_orientation_disorder.npy" && "${FORCE_ANALYSIS}" != "1" ]]; then
    log "reuse direction consistency: ${DIRECTION_ROOT}"
    return
  fi
  log "calculate Gaussian direction consistency"
  CUDA_VISIBLE_DEVICES="${ANALYSIS_GPU}" \
  PYTHONPATH="${ANALYSIS_PYTHONPATH}" \
  "${WORLDACT_PYTHON}" scripts/visualize_gaussian_direction_consistency.py \
    --prepared-dir "${PREPARED_SCENE}" \
    --roi-dir "${FULL_TANK_ROI}" \
    --output-dir "${DIRECTION_ROOT}" \
    --device cuda \
    --neighbors 16 \
    --minimum-planarity 0.15 \
    "${replace_arg[@]}"
}

generate_texture_disorder() {
  if has_npy "${TEXTURE_ANALYSIS}/region_low_precision" && \
     has_npy "${TEXTURE_ANALYSIS}/region_missing" && \
     has_npy "${TEXTURE_ANALYSIS}/diffusion_edit_priority" && \
     [[ "${FORCE_ANALYSIS}" != "1" ]]; then
    log "reuse texture-disorder analysis: ${TEXTURE_ANALYSIS}"
    return
  fi
  log "calculate texture-disorder maps"
  CUDA_VISIBLE_DEVICES="${ANALYSIS_GPU}" \
  PYTHONPATH="${ANALYSIS_PYTHONPATH}" \
  "${WORLDACT_PYTHON}" scripts/visualize_artifixer_texture_disorder.py \
    --prepared-dir "${PREPARED_SCENE}" \
    --roi-dir "${FULL_TANK_ROI}" \
    --direction-dir "${DIRECTION_ROOT}" \
    --output-dir "${TEXTURE_ANALYSIS}" \
    --device cuda \
    --missing-alpha-low 0.03 \
    --missing-alpha-high 0.35 \
    --disorder-low 0.42 \
    --disorder-high 0.68 \
    "${replace_arg[@]}"
}

analyze_all() {
  [[ -f "${PREPARED_SCENE}/split.json" ]] || { echo "Missing prepared scene: ${PREPARED_SCENE}/split.json" >&2; exit 1; }
  [[ -x "${WORLDACT_PYTHON}" ]] || { echo "Python is not executable: ${WORLDACT_PYTHON}" >&2; exit 1; }
  generate_roi
  generate_direction_metrics
  generate_texture_disorder
}

select_v6_map_dirs() {
  if [[ -z "${TEXTURE_DISORDER_DIR:-}" ]]; then
    if has_npy "${TEXTURE_ANALYSIS}/region_low_precision"; then
      TEXTURE_DISORDER_DIR=${TEXTURE_ANALYSIS}/region_low_precision
    else
      TEXTURE_DISORDER_DIR=${LEGACY_TEXTURE_SCORE_ROOT}/region_low_precision
    fi
  fi
  if [[ -z "${REGION_MISSING_DIR:-}" ]]; then
    if has_npy "${TEXTURE_ANALYSIS}/region_missing"; then
      REGION_MISSING_DIR=${TEXTURE_ANALYSIS}/region_missing
    else
      REGION_MISSING_DIR=${LEGACY_TEXTURE_SCORE_ROOT}/region_missing
    fi
  fi
  if [[ -z "${REPAIR_PRIORITY_DIR:-}" ]]; then
    if has_npy "${TEXTURE_ANALYSIS}/diffusion_edit_priority"; then
      REPAIR_PRIORITY_DIR=${TEXTURE_ANALYSIS}/diffusion_edit_priority
    else
      REPAIR_PRIORITY_DIR=${LEGACY_PRIORITY_ROOT}/diffusion_edit_priority
    fi
  fi
  export TEXTURE_DISORDER_DIR REGION_MISSING_DIR REPAIR_PRIORITY_DIR
}

validate_v6_inputs() {
  select_v6_map_dirs
  local missing=0
  local required=(
    "${PREPARED_SCENE}/split.json"
    "${CAPTION_H5}"
  )
  local path
  for path in "${required[@]}"; do
    if [[ ! -e "${path}" ]]; then
      echo "Missing required input: ${path}" >&2
      missing=1
    fi
  done
  local map_dir
  for map_dir in "${TEXTURE_DISORDER_DIR}" "${REGION_MISSING_DIR}" "${REPAIR_PRIORITY_DIR}"; do
    if ! has_npy "${map_dir}"; then
      echo "Missing NPY maps: ${map_dir}" >&2
      missing=1
    fi
  done
  [[ "${missing}" == "0" ]] || exit 1
}

run_v6a_inference() {
  validate_v6_inputs

  export LATENT_PRESERVE_MODE=texture_disorder_train_aligned
  export TEXTURE_DISORDER_DIR REGION_MISSING_DIR REPAIR_PRIORITY_DIR

  export DISORDER_EXTRA_NOISE_SCALE=${DISORDER_EXTRA_NOISE_SCALE:-0.15}
  export DISORDER_EXTRA_NOISE_CAP=${DISORDER_EXTRA_NOISE_CAP:-0.15}
  export DISORDER_SUPPORT_THRESHOLD=${DISORDER_SUPPORT_THRESHOLD:-0.10}
  export DISORDER_SUPPORT_GATE_START=${DISORDER_SUPPORT_GATE_START:-0.10}
  export DISORDER_SUPPORT_GATE_FULL=${DISORDER_SUPPORT_GATE_FULL:-0.35}
  export DISORDER_GAMMA=${DISORDER_GAMMA:-1.5}
  export DISORDER_SOLID_OPACITY=${DISORDER_SOLID_OPACITY:-0.5}
  export DISORDER_HIGH_PRECISION_OPACITY=${DISORDER_HIGH_PRECISION_OPACITY:-0.8}
  export DISORDER_PRESERVE_THRESHOLD=${DISORDER_PRESERVE_THRESHOLD:-0.02}

  # Fixed V6-A profile. V7 zoom and timestep schedules remain disabled.
  export DISORDER_SPILL_CAP=${DISORDER_SPILL_CAP:-0.03}
  export DISORDER_SOFT_PRESERVE=${DISORDER_SOFT_PRESERVE:-0}
  export DISORDER_GATE_HARD_PRESERVE=${DISORDER_GATE_HARD_PRESERVE:-0}
  export ROI_ZOOM=0
  export DISORDER_CORE_PRESERVE_SCHEDULE=
  export DISORDER_RING_PRESERVE_SCHEDULE=

  export REPAIR_PRIORITY_COMPOSITE_LOW_STRENGTH=${REPAIR_PRIORITY_COMPOSITE_LOW_STRENGTH:-0.80}
  export REPAIR_PRIORITY_COMPOSITE_MISSING_STRENGTH=${REPAIR_PRIORITY_COMPOSITE_MISSING_STRENGTH:-1.00}
  export HARD_PRESERVE_BACKGROUND=${HARD_PRESERVE_BACKGROUND:-1}
  export COMPOSITE_OUTSIDE_ROI=${COMPOSITE_OUTSIDE_ROI:-1}
  export SAVE_LATENT_MASK_DIAGNOSTICS=${SAVE_LATENT_MASK_DIAGNOSTICS:-1}
  export INFERENCE_SEED=${INFERENCE_SEED:-0}
  export SAVE_DIR=${SAVE_DIR:-${PIPELINE_ROOT}/inference_texture_disorder_v6a_fixed}

  log "run V6-A inference -> ${SAVE_DIR}"
  run_front_stage infer
}

print_status() {
  validate_v6_inputs
  local save_dir=${SAVE_DIR:-${PIPELINE_ROOT}/inference_texture_disorder_v6a_fixed}
  local result_root=${save_dir}/artifixer-14b/distilled_views_reconstructed_colmap_auto12_evenly_spaced_sink7_trajectory/${SCENE_FRONT}
  log "inputs OK"
  printf 'prepared scene:      %s\n' "${PREPARED_SCENE}"
  printf 'texture analysis:    %s\n' "${TEXTURE_ANALYSIS}"
  printf 'low-precision maps:  %s\n' "${TEXTURE_DISORDER_DIR}"
  printf 'missing maps:        %s\n' "${REGION_MISSING_DIR}"
  printf 'priority maps:       %s\n' "${REPAIR_PRIORITY_DIR}"
  printf 'pred:                %s\n' "${result_root}/frames/batch_0000/pred"
  printf 'pred_composited:     %s\n' "${result_root}/frames/batch_0000/pred_composited"
  printf 'mask diagnostics:    %s\n' "${result_root}/mask_diagnostics"
}

case "${RUN_STAGE}" in
  prepare)
    prepare_all
    ;;
  prepare_package|prepare_scene|regenerate|install_caption)
    run_front_stage "${RUN_STAGE}"
    ;;
  analyze|analysis)
    analyze_all
    ;;
  infer)
    run_v6a_inference
    ;;
  all)
    prepare_all
    analyze_all
    run_v6a_inference
    ;;
  check)
    print_status
    ;;
  *)
    echo "Unknown stage: ${RUN_STAGE}" >&2
    usage >&2
    exit 2
    ;;
esac

