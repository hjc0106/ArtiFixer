export ARTIFIXER_CHECKPOINT_HOST=/datacc05/hongjiacheng/artifixer-checkpoints/artifixer-14b.pt
export WAN_MODEL_HOST=/datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers

docker run --rm \
    --runtime=nvidia \
    -e NVIDIA_VISIBLE_DEVICES=0,1,2,3 \
    --ipc=host \
    --shm-size=64g \
    --entrypoint bash \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e USER="$(id -un)" \
    -e LOGNAME="$(id -un)" \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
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
    -lc '
      python -m torch.distributed.run \
        --nproc_per_node=4 \
        --master_port=29601 \
        -m model_eval.run_inference \
        --evalset reconstructed_colmap \
        --checkpoint_pt /data/artifixer-checkpoints/artifixer-14b.pt \
        --model_id /models/Wan2.1-T2V-14B-Diffusers \
        --save_dir worldact/outputs/parking_lot_best/artifixer_2d_stage2 \
        --split_path worldact/outputs/parking_lot_best/artifixer_prepared_stage2/white_pickup_1/split.json \
        --scene_id white_pickup_1 \
        --render_trajectory trajectory \
        --inference_pipeline bidirectional \
        --context_parallel_size 4 \
        --num_inference_steps 4 \
        --distributed_timeout_minutes 60 \
        --max_neighbors_per_encode 1 \
        --save_frame_outputs_only \
        --replace_if_exists
    '