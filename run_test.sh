docker run --rm \
    --runtime=nvidia \
    -e NVIDIA_VISIBLE_DEVICES=2,3 \
    --ipc=host \
    --entrypoint bash \
    --user "$(id -u):$(id -g)" \
    -e USER="$(id -un)" \
    -e LOGNAME="$(id -un)" \
    -e HOME=/tmp \
    -e TORCH_HOME=/cache/torch \
    -e HF_HOME=/cache/huggingface \
    -e XDG_CACHE_HOME=/cache/xdg \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e CC=/usr/bin/gcc-11 \
    -e CXX=/usr/bin/g++-11 \
    -e CUDAHOSTCXX=/usr/bin/g++-11 \
    -e TORCH_CUDA_ARCH_LIST=8.0 \
    -e TORCH_EXTENSIONS_DIR=/workspace/artifixer/.cache/torch_extensions \
    -e MAX_JOBS=8 \
    -e OMP_NUM_THREADS=8 \
    -e MKL_NUM_THREADS=8 \
    -e NCCL_P2P_DISABLE=1 \
    -e NCCL_SHM_DISABLE=0 \
    -e NCCL_CROSS_NIC=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
    -e PACKAGE_ROOT=/data/dining_artifixer_ab_input \
    -e ARTIFIXER_REPO=/workspace/artifixer \
    -e CHECKPOINT_PT=/checkpoints/artifixer-14b.pt \
    -e MODEL_ID=/models/Wan2.1-T2V-14B-Diffusers \
    -e OPENAI_ENV=/workspace/artifixer/openai.env \
    -e NPROC_PER_NODE=2 \
    -e CONTEXT_PARALLEL_SIZE=2 \
    -e INFERENCE_PIPELINE=bidirectional \
    -e MASTER_PORT=29620 \
    -v /etc/passwd:/etc/passwd:ro \
    -v /etc/group:/etc/group:ro \
    -v "$PWD":/workspace/artifixer \
    -v /datacc05/hongjiacheng/artifixer-scenes/dining_artifixer_ab_input:/data/dining_artifixer_ab_input \
    -v /datacc05/hongjiacheng/artifixer-checkpoints:/checkpoints:ro \
    -v /datacc05/hongjiacheng/artifixer-cache:/cache \
    -v /datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers:/models/Wan2.1-T2V-14B-Diffusers:ro \
    -w /workspace/artifixer \
    artifixer:cuda13-gsplat \
    -lc '
      export PYTHONPATH=/workspace/artifixer/thirdparty/3DGRUT-ArtiFixer:/workspace/artifixer
      bash /workspace/artifixer/run_ab_openai.sh
    '
