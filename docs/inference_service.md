# ArtiFixer inference service

The service executes GPU jobs serially and stores each job under a unique output root.

- **Single-GPU** (`--nproc-per-node 1`): loads the checkpoint once in-process (warm start).
- **Multi-GPU** (`--nproc-per-node N`, `N>1`): each job launches `torchrun` with context parallelism.
  Defaults to `--inference-pipeline bidirectional` and `--context-parallel-size N`.

## Start the container (4-GPU example)

```bash
docker run --gpus all --ipc=host --rm -d \
  --name artifixer \
  -p 8000:8000 \
  -e ARTIFIXER_API_KEY='replace-with-a-long-random-secret' \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$PWD":/workspace/artifixer \
  -v "$PWD/checkpoints/artifixer-checkpoints":/data/artifixer-checkpoints:ro \
  -v /datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers:/models/Wan2.1-T2V-14B-Diffusers:ro \
  -v /datacc05/hongjiacheng/artifixer-scenes:/data/scenes:ro \
  -v /datacc05/hongjiacheng/artifixer-outputs:/outputs \
  artifixer:cuda13 \
  bash -lc 'cd /workspace/artifixer && python -m artifixer_service.server \
    --checkpoint /data/artifixer-checkpoints/artifixer-14b.pt \
    --model-id /models/Wan2.1-T2V-14B-Diffusers \
    --save-dir /outputs \
    --nproc-per-node 4 \
    --context-parallel-size 4 \
    --inference-pipeline bidirectional \
    --max-neighbors-per-encode 1'
```

Pin GPUs with `CUDA_VISIBLE_DEVICES=0,1,2,3` if needed.

Only expose port 8000 to trusted networks. Keep `ARTIFIXER_API_KEY` enabled when another machine can reach the port.

`GET /health` reports `nproc_per_node`, `context_parallel_size`, and `inference_pipeline`.

## Submit and monitor a job

```bash
curl -sS -X POST http://SERVER_IP:8000/v1/inference \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: replace-with-a-long-random-secret' \
  -d '{
    "split_path": "/data/scenes/flowers_ds4_3view_prepared/split.json",
    "render_trajectory": "val_frames",
    "max_neighbors_per_encode": 1
  }'
```

Use the returned `id` to query status:

```bash
curl -sS http://SERVER_IP:8000/v1/jobs/JOB_ID \
  -H 'X-API-Key: replace-with-a-long-random-secret'
```

Cancel a queued or running job (multi-GPU kills the `torchrun` process group):

```bash
curl -sS -X POST http://SERVER_IP:8000/v1/jobs/JOB_ID/cancel \
  -H 'X-API-Key: replace-with-a-long-random-secret'
```

Download a successful job from the calling server:

```bash
curl -fL http://SERVER_IP:8000/v1/jobs/JOB_ID/download \
  -H 'X-API-Key: replace-with-a-long-random-secret' \
  -o artifixer-result.zip
```

The successful status response also contains `output_dir`, a path inside the container. It is available on the host under the directory mounted at `/outputs` (for example `/datacc05/hongjiacheng/artifixer-outputs`).

## Notes

- Jobs are still serialized (one scene at a time); multi-GPU speeds up each job via context parallelism.
- Multi-GPU jobs reload the model on each request (cold start). Prefer keeping the service dedicated while testing.
- For `kv_cache` + context parallel, `context_parallel_size` must divide `gcd(frames_per_block, sink_size, local_attn_size)` (defaults → only 1 or 7). Use `bidirectional` for 4-GPU runs.
