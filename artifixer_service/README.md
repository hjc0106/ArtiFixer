# ArtiFixer HTTP Service

Unified FastAPI entrypoint: `python -m artifixer_service.app`

## APIs

### Legacy prepared-scene inference (flowers / COLMAP split)

| Method | Path | Auth |
|--------|------|------|
| GET | `/health` | none |
| POST | `/v1/inference` | optional `X-API-Key` |
| GET | `/v1/jobs/{id}` | optional `X-API-Key` |
| POST | `/v1/jobs/{id}/cancel` | optional `X-API-Key` |
| GET | `/v1/jobs/{id}/download` | optional `X-API-Key` |

Client: repo-root `./run_client.sh`

### WorldAct object refinement

| Method | Path | Auth |
|--------|------|------|
| GET | `/healthz` | none |
| POST | `/v1/refinement-jobs` | Bearer `ARTIFIXER_SERVICE_TOKEN` (if set) |
| GET | `/v1/refinement-jobs/{id}` | Bearer |
| DELETE | `/v1/refinement-jobs/{id}` | Bearer |
| GET | `/v1/refinement-jobs/{id}/artifacts` | Bearer |
| GET | `/v1/refinement-jobs/{id}/artifacts/download` | Bearer |

Client lives in `worldact/` (this repo is the sole server implementation;
`worldact/services/artifixer_service/` is a pointer only):

- `worldact/worldact/stage2_artifixer/remote_client.py`
- `worldact/scripts/run_artifixer_refinement.py`
- `worldact/scripts/submit_artifixer_package.py` (ZIP-only smoke)

## Pipeline mode

Only `stub` and `official` are accepted (`PIPELINE_CONFIG_INVALID` otherwise).

- `ARTIFIXER_PIPELINE=stub` (default): copy `object_local.ply` → `refined_local.ply`
  (`pipeline: stub`, `refinement_applied: false`, `message: stub_ok`)
- `ARTIFIXER_PIPELINE=official`:
  - runs `data_processing.worldact_object_inputs` adapter
  - `ARTIFIXER_OFFICIAL_BACKEND=fake`: adapter + simulated distill (`refinement_applied: true`)
  - `ARTIFIXER_OFFICIAL_BACKEND=real` (default): adapter → ArtiFixer inference (`trajectory`) →
    ArtiFixer3D (`--initial_ply` / `--export_ply_path`) → `refined_local.ply`
    (`pipeline: official`, `refinement_applied: true`, `backend: real`)

Official knobs (set by `artifixer_service.app` from CLI, overridable):

- `ARTIFIXER_CHECKPOINT`, `ARTIFIXER_MODEL_ID`, `ARTIFIXER_NPROC_PER_NODE`, …
- `ARTIFIXER_3D_STEPS` (default 500), `ARTIFIXER_NUM_INFERENCE_STEPS` (default 4)

Object-package adapter CLI:

```bash
python -m data_processing.worldact_object_inputs \
  --package_dir /path/to/object_package \
  --output_root /tmp/prepared-objects
```

## Storage

- Inference jobs: `--save-dir` (default `/outputs/inference-jobs` via `run_svc.sh`)
- Refinement jobs: `ARTIFIXER_JOB_ROOT` (default `/outputs/refinement-jobs`)

## Start

```bash
./run_svc.sh
```

## Stub smoke (no GPU model load)

```bash
# build a package zip, then:
docker run --rm --entrypoint python \
  -v "$PWD":/workspace/artifixer -w /workspace/artifixer \
  -v /path/to/object_package.zip:/tmp/pkg.zip:ro \
  -v /tmp/jobs:/jobs \
  -e ARTIFIXER_PIPELINE=stub \
  artifixer:cuda13 \
  scripts/smoke_refinement_stub.py /tmp/pkg.zip /jobs
```
