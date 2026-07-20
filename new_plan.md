# ArtiFixer Target-Level Refinement Service Plan

## 1. Objective and Scope

Extend the ArtiFixer Docker service from prepared-scene image inference into the
target-level refinement backend used by WorldAct `stage2_artifixer`:

```text
WorldAct Stage 1 artifacts
  -> versioned object package
  -> ArtiFixer prepared object scene
  -> ArtiFixer corrected target views
  -> ArtiFixer3D object distillation
  -> refined_local.ply
  -> WorldAct inverse normalization
  -> refined_world.ply
```

The service refines one object per Job. It returns an object-local 3DGS PLY;
WorldAct remains responsible for converting that PLY back to the original world
coordinate system and publishing it into the Stage 2 output.

The existing `POST /v1/inference` route and prepared flowers workflow must remain
compatible. The WorldAct integration must not require callers to orchestrate
Prepare, Inference, and Distillation as separate remote Jobs.

## 2. Integration Boundary

### 2.1 Primary input: WorldAct object package

WorldAct Stage 1 may represent an object in either form:

- an exported `object_*.ply`; or
- `source_gaussian_indices` in `objects.json`, applied to the source region/chunk
  3DGS.

The WorldAct client resolves either representation locally and builds a safe,
versioned object package. The primary service API consumes that package rather
than raw Stage 1 Python artifacts.

Required package layout:

```text
object_package/
  manifest.json
  normalization.json
  object_local.ply
  anchors.json
  trajectory.json
  anchors/
    frame_000.png
    frame_000_mask.png
    ...
```

The existing `worldact.stage2_artifixer.package` implementation is the initial
producer of this contract. `manifest.json` contains the schema version, object
identity, prompt, model alias, stage settings, file checksums, and a
content-derived `input_sha256`.

`normalization.json` defines `local = (world - center) / radius`. The service
treats `object_local.ply`, anchor cameras, and target cameras as one coordinate
system unit. It must not apply an undocumented scale or frame conversion to only
part of that unit.

### 2.2 Optional future input: raw Stage 1 bundle

A future adapter may accept a raw Stage 1 bundle containing a region/chunk 3DGS,
`objects.json`, camera metadata, masks, and optional object PLY files. It must
first convert that bundle into the same object-package contract.

This is not part of the first service MVP. In particular, the public service
must not deserialize client-supplied `masks.pt` or other pickle-backed files.
Masks crossing the service boundary must use safe formats such as PNG plus JSON
metadata.

### 2.3 Generic COLMAP input

The existing COLMAP preparation workflow remains useful for generic scenes and
legacy callers, but it is not the primary WorldAct integration path. Generic
`POST /v1/preparations`, `POST /v1/inferences`, and
`POST /v1/distillations` endpoints may be retained as internal/debugging APIs
after the object refinement pipeline is proven.

## 3. External API Contract

The WorldAct-facing API follows the contract already used by
`worldact.stage2_artifixer.remote_client`:

```http
POST   /v1/refinement-jobs
GET    /v1/refinement-jobs/{job_id}
DELETE /v1/refinement-jobs/{job_id}
GET    /v1/refinement-jobs/{job_id}/artifacts
GET    /v1/refinement-jobs/{job_id}/artifacts/download
```

`POST /v1/refinement-jobs` accepts `multipart/form-data`:

- `archive`: object-package ZIP;
- `manifest`: optional duplicate of `manifest.json` for early validation; and
- `Idempotency-Key`: `<scene_id>:<object_id>:<input_sha256>`.

The server must compare the form manifest with the archive manifest when both
are provided. A mismatch is a request failure.

Creation returns:

```json
{
  "job_id": "refine_...",
  "status": "queued",
  "created_at": "2026-...Z"
}
```

Use the WorldAct status vocabulary at this API boundary:

```text
queued
validating
preparing
running_artifixer
distilling
exporting
completed
completed_with_validation_failure
failed
cancelled
```

Internally, the service may use a smaller terminal-state model plus `stage`, but
the response adapter must remain compatible with the WorldAct client contract.

`POST /v1/inference` continues to accept the current `split_path` request and
use the existing `X-API-Key` behavior. The refinement API uses the configured
Bearer token expected by WorldAct, or the authentication schemes must be unified
with an explicit migration period.

## 4. Object Refinement Pipeline

A refinement Job is the public orchestration Job. Prepare, Inference, and
Distillation are internal child executions with persisted events and lineage;
the WorldAct caller does not submit them independently.

```text
validate_package
  -> adapt_object_package
  -> prepare_object_scene
  -> validate_prepared_scene
  -> run_artifixer
  -> validate_predictions
  -> distill_object_3dgs
  -> export_ply
  -> validate_refined_geometry
  -> publish_artifacts
```

### 4.1 Package validation

Before acquiring a GPU:

- safely extract the ZIP into a service-owned temporary directory;
- reject absolute paths, `..`, symlinks, duplicate members, encrypted members,
  excessive file counts, excessive expansion ratios, and oversized content;
- require the exact supported package schema version;
- reject unknown model and pipeline aliases;
- validate every manifest checksum and recompute `input_sha256`;
- parse PLY, JSON, and PNG with bounded readers;
- validate finite PLY properties and a non-zero Gaussian count;
- require at least three anchors and one target;
- validate finite/invertible 4x4 c2w matrices, positive focal lengths, fixed
  resolution, and dimensions compatible with ArtiFixer;
- verify all anchor and target cameras use the same local coordinate frame; and
- record near-black/near-white images as quality warnings rather than automatic
  structural failures.

Do not trust the package filename, client paths, or manifest paths as server
filesystem paths.

### 4.2 Object-package adapter

Add a dedicated entry point, for example:

```bash
python -m data_processing.prepare_worldact_object_inputs \
  --package_dir <validated-package-dir> \
  --output_root <service-owned-temp-dir> \
  --initialization_mode stage1_object
```

This adapter must generate the complete `reconstructed_colmap` contract expected
by ArtiFixer without requiring WorldAct to upload an unrelated COLMAP scene:

```text
prepared_object_scene/
  split.json
  transforms.json
  selected_indices.json
  target_indices.json
  frame_manifest.json
  synthetic_colmap/images/
  synthetic_colmap/sparse/0/{cameras,images,points3D}.bin
  recon_results/.../{renders,opacity}/
  captions/<object-id>.h5
  initial_object/object_local.ply
  initial_object/checkpoint, if materialized
```

The adapter is responsible for:

1. mapping anchor PNGs and `anchors.json` into deterministic source frames;
2. mapping `trajectory.json` into deterministic target frames;
3. preserving the exact local c2w and intrinsics conventions;
4. constructing only the minimal synthetic COLMAP metadata required by the
   current dataset and 3DGRUT tools;
5. rendering the Stage 1 object 3DGS on anchor and target cameras to produce
   base RGB/opacity inputs;
6. encoding the manifest prompt with the official text encoder;
7. writing selected/target indices and a frame manifest; and
8. writing a split whose paths remain valid after atomic publication.

Synthetic `points3D.bin` may be produced when required by existing tooling, but
it is not the authoritative initialization of the refined object. The Stage 1
Gaussian representation is the authoritative initial geometry.

### 4.3 Stage 1 object initialization

The default refinement mode is:

```text
initialization_mode = stage1_object
```

The first implementation must validate 3DGRUT `import_ply.enabled=True` and
`import_ply.path=<object_local.ply>` end to end. If `import_ply` cannot preserve
the required optimizer/model state or coordinate semantics, implement an
explicit PLY-to-checkpoint conversion and test its round trip.

Supported modes should be explicit:

```python
InitializationMode = Literal[
    "stage1_object",          # production default for WorldAct
    "prepared_checkpoint",   # experimental
    "scratch",               # experimental baseline
]
```

Do not silently fall back from `stage1_object` to `scratch`. Losing the input
object's geometry while reporting a successful refinement is a hard failure.

Before implementing the full service, run a technical spike that verifies:

- the imported PLY renders consistently with WorldAct anchor images;
- center, scale, rotation, opacity, and SH conventions survive import/export;
- the prepared target renders align with `trajectory.json`;
- training updates the imported object rather than creating an unrelated scene;
  and
- exported PLY remains in the package's object-local coordinate frame.

### 4.4 ArtiFixer inference

Run ArtiFixer with the adapter-produced split and
`render_trajectory="trajectory"`. Inference must produce a deterministic
prediction manifest instead of requiring downstream directory searches:

```json
{
  "schema_version": "1.0",
  "input_sha256": "...",
  "prepared_scene_sha256": "...",
  "frames": [
    {
      "target_index": 0,
      "output_name": "00000.png",
      "width": 512,
      "height": 512,
      "sha256": "..."
    }
  ]
}
```

Structural failures include missing frames, duplicate target indices, corrupt
files, mismatched dimensions, or manifest/checksum mismatches. Image statistics
are recorded as quality metrics and warnings.

### 4.5 ArtiFixer3D distillation and PLY export

The distillation stage consumes only artifacts resolved from the same refinement
lineage: prepared object scene, target manifest, predictions, and Stage 1 object
initialization.

Extend `data_processing.run_artifixer3d` with controlled options such as:

```bash
python -m data_processing.run_artifixer3d \
  --scene_root <prepared-object-scene> \
  --split_path <prepared-object-split> \
  --scene_id <object-scene-id> \
  --artifixer_frames_dir <prediction-dir> \
  --output_root <service-owned-temp-dir>/artifixer3d \
  --artifixer3d_steps 5000 \
  --initial_ply <package-dir>/object_local.ply \
  --export_ply_path <service-owned-temp-dir>/artifacts/refined_local.ply \
  --phases distill,render
```

`--initial_ply` must map to validated 3DGRUT import semantics. The service may
instead pass a validated adapter-produced checkpoint when the PLY-to-checkpoint
path has been proven equivalent.

`--export_ply_path` must set controlled 3DGRUT overrides:

```text
export_ply.enabled=True
export_ply.path=<validated-service-owned-path>
```

The checkpoint and PLY are produced by the same training run. Do not use an
undefined external export entry point.

## 5. Data Lineage and Idempotency

Every refinement Job stores an immutable lineage snapshot:

```python
class RefinementLineage(BaseModel):
    schema_version: str
    input_sha256: str
    object_id: str
    object_name: str
    normalization_sha256: str
    initial_object_ply_sha256: str
    anchors_manifest_sha256: str
    trajectory_sha256: str
    prepared_scene_sha256: str | None = None
    split_sha256: str | None = None
    prediction_manifest_sha256: str | None = None
    distillation_config_sha256: str | None = None
    service_code_version: str
    artifixer_model_version: str
    threedgrut_code_version: str
```

Before each stage, revalidate upstream hashes. Any mismatch fails with
`INPUT_CHANGED` or `LINEAGE_MISMATCH`.

`Idempotency-Key` behavior:

- the same key plus the same `input_sha256` returns the existing non-failed Job;
- the same key plus different content returns HTTP 409;
- a previously failed/cancelled Job may be retried only through an explicit
  retry operation or a new idempotency key; and
- completed artifacts remain associated with the original immutable lineage.

## 6. Persistent Job Model

Use PostgreSQL for production. SQLite WAL is acceptable for a single-node MVP;
an in-process dictionary is not a source of truth.

Minimum logical tables:

```text
jobs
job_events
job_artifacts
job_stage_attempts
worker_leases
idempotency_keys
```

Persist at least:

```python
class RefinementJob(BaseModel):
    id: str
    type: Literal["object_refinement"] = "object_refinement"
    status: JobStatus
    stage: str
    progress: float = Field(ge=0.0, le=1.0)
    input_sha256: str
    idempotency_key: str
    lineage: RefinementLineage
    result: RefinementResult | None = None
    error: JobError | None = None
    warnings: list[JobWarning] = Field(default_factory=list)
    cancellation_requested: bool = False
    version: int = 0
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
```

Use optimistic locking so worker completion cannot overwrite a concurrent
cancellation transition.

### Restart recovery

On startup:

- requeue `queued` Jobs;
- continue monitoring a fresh, valid worker lease;
- mark expired running attempts as interrupted;
- recover a stage only when its output has a valid atomic success marker and
  matching hashes;
- otherwise rerun it in a new temporary attempt directory; and
- never publish partially written scene or PLY outputs.

## 7. Process and GPU Architecture

Use these logical roles:

```text
API server (no GPU)
  -> persistent Job store
  -> scheduler
       -> object-preparation worker
       -> ArtiFixer inference worker
       -> ArtiFixer3D distillation worker
```

The adapter's CPU validation runs before GPU acquisition. Rendering or PLY
import/materialization may require one GPU. ArtiFixer normally requests the full
configured GPU set; ArtiFixer3D normally requests one GPU.

If only four GPUs are available, serialize GPU stages:

```text
object prepare/render -> release -> ArtiFixer -> release -> ArtiFixer3D
```

Do not run preparation or distillation inside a process that keeps the 14B
ArtiFixer model resident. The scheduler owns `CUDA_VISIBLE_DEVICES`; workers
must not select unleased devices.

For the first end-to-end spike, a single persistent queue and serialized worker
are sufficient. Build multi-worker leasing only after the object-package adapter
and Stage 1 PLY initialization are proven.

## 8. Managed Subprocesses and Cancellation

Every GPU stage and every long-running external command runs in a process group:

```python
process = subprocess.Popen(
    argv,
    cwd=cwd,
    stdout=stdout_file,
    stderr=stderr_file,
    shell=False,
    start_new_session=True,
)
```

The runner must persist PID/process-group ID, refresh heartbeats, enforce
stage-specific timeouts, retain complete logs, and release leases on every
terminal path.

Cancellation:

```text
persist cancellation_requested
  -> SIGTERM process group
  -> wait at most 30 seconds
  -> SIGKILL process group
  -> remove unpublished attempt outputs
  -> mark cancelled
```

Move the current in-process single-GPU inference path behind a worker process;
otherwise it cannot guarantee timely cancellation.

## 9. Storage and Publication

Configure separate roots:

```text
ARTIFIXER_UPLOAD_ROOT=/data/uploads
ARTIFIXER_PREPARED_ROOT=/data/prepared-objects
ARTIFIXER_JOB_ROOT=/data/jobs
ARTIFIXER_TMP_ROOT=/scratch/artifixer
```

Job layout:

```text
/data/jobs/<job_id>/
  request.json
  lineage.json
  events.jsonl
  logs/
  attempts/
  artifacts/
  artifact_manifest.json
  success.json
```

Prepared object scenes are content addressed:

```text
/data/prepared-objects/<input_sha256>/<adapter_version>/
```

Workers write only to service-owned attempt directories. Publish a prepared
scene or artifact set with an atomic rename after validation. Client-supplied
names never determine filesystem destinations.

Uploads and temporary files have explicit retention limits. Completed artifact
retention, maximum package size, maximum checkpoint size, and per-client quota
must be configurable.

## 10. Result and Artifact Contract

A successful refinement result contains:

```python
class RefinementResult(BaseModel):
    type: Literal["object_refinement_result"] = "object_refinement_result"
    object_id: str
    input_sha256: str
    coordinate_frame: Literal["object_local"] = "object_local"
    normalization_sha256: str
    refined_local_ply: str
    refined_local_ply_sha256: str
    gaussian_count: int
    initial_gaussian_count: int
    artifixer3d_checkpoint: str | None = None
    validation_render_dir: str | None = None
    prediction_manifest_sha256: str
    geometry_validation: dict
```

Default downloadable artifacts:

```text
artifacts/
  refined_local.ply
  normalization.json
  artifact_manifest.json
  refinement_summary.json
  prediction_manifest.json
  geometry_validation.json
  logs/
```

Large checkpoints and full frame directories are opt-in:

```http
GET /v1/refinement-jobs/{job_id}/artifacts/download?include_checkpoint=false&include_frames=false
```

Every artifact manifest entry includes relative path, SHA-256, and byte size.
The archive must never contain absolute server paths.

## 11. Geometry and Quality Validation

Validate the exported PLY before publishing:

- required position, scale, rotation, opacity, and SH DC properties exist;
- all numeric properties are finite;
- Gaussian count is non-zero and within configured bounds;
- center drift and robust-bbox scale ratio are measured against
  `object_local.ply`;
- representative anchor and target renders are readable and dimensionally
  consistent; and
- the output coordinate frame is still object-local.

Initial guard defaults may follow the WorldAct importer:

```text
max center drift = 5% of input robust radius
allowed robust radius ratio = [0.5, 2.0]
maximum Gaussian multiplier = 10x
```

These thresholds require dataset calibration. A structurally valid PLY that
fails geometry guards finishes as `completed_with_validation_failure`: retain
it for diagnosis, but do not present it as a publishable WorldAct result.

Near-black predictions, weak opacity coverage, anchor reprojection error, and
target inconsistency are recorded as quality metrics. Only defined structural
violations automatically fail a stage.

## 12. Stable Error Codes

Use machine-readable codes:

```text
ARCHIVE_INVALID
ARCHIVE_TOO_LARGE
PACKAGE_SCHEMA_UNSUPPORTED
PACKAGE_MANIFEST_INVALID
PACKAGE_CHECKSUM_MISMATCH
OBJECT_PLY_INVALID
CAMERA_CONTRACT_INVALID
TRAJECTORY_INVALID
INPUT_CHANGED
LINEAGE_MISMATCH
OBJECT_ADAPTER_FAILED
PREPARED_SPLIT_INVALID
STAGE1_INITIALIZATION_FAILED
STAGE1_INITIALIZATION_DRIFT
ARTIFIXER_FAILED
PREDICTION_MANIFEST_INVALID
DISTILLATION_FAILED
PLY_EXPORT_FAILED
PLY_VALIDATION_FAILED
GPU_UNAVAILABLE
GPU_OOM
PROCESS_TIMEOUT
PROCESS_CANCELLED
WORKER_INTERRUPTED
IDEMPOTENCY_CONFLICT
```

`error.message` is safe for callers. Bounded diagnostic details may be returned;
complete stdout/stderr remain downloadable artifacts. Errors declare whether a
retry can be attempted without changing the input.

## 13. Compatibility APIs

Keep:

```http
POST /v1/inference
GET  /v1/jobs/{job_id}
POST /v1/jobs/{job_id}/cancel
GET  /v1/jobs/{job_id}/download
```

The flowers smoke test remains valid:

```json
{
  "split_path": "/data/scenes/flowers_ds4_3view_prepared/split.json",
  "render_trajectory": "val_frames",
  "num_views": 3,
  "num_inference_steps": 4,
  "save_frame_outputs_only": true
}
```

The generic COLMAP resource APIs may later share the same scheduler, subprocess
runner, artifact store, and typed internal Job model. They must not complicate
or block the initial WorldAct object refinement path.

## 14. Revised Implementation Order

1. Freeze object-package schema `1.0`, API responses, authentication behavior,
   status mapping, archive limits, and coordinate-frame conventions with the
   WorldAct client.
2. Run an end-to-end technical spike for one real Stage 1 object:
   `object package -> prepared split -> ArtiFixer -> import_ply ArtiFixer3D ->
   refined_local.ply -> WorldAct refined_world.ply`.
3. Implement and test `prepare_worldact_object_inputs`, including synthetic
   COLMAP metadata, Stage 1 object renders, caption encoding, and prepared-split
   validation.
4. Add controlled `--initial_ply` and `--export_ply_path` support to
   `data_processing.run_artifixer3d`; prove PLY import/export coordinate and
   property round trips.
5. Implement `POST /v1/refinement-jobs`, status, cancellation, and artifact
   routes using a serialized persistent MVP queue and idempotency keys.
6. Move all long stages behind the managed subprocess runner and implement real
   cancellation, timeouts, logs, and atomic publication.
7. Add deterministic prediction/artifact manifests, lineage checks, and geometry
   validation.
8. Add restart recovery, optimistic locking, heartbeat, and worker-attempt
   recovery.
9. Add GPU leases and multi-worker scheduling when deployment concurrency
   requires them.
10. Add retention, quotas, optional checkpoint/frame downloads, and full
    operational metrics.
11. Only then expose generic preparation/inference/distillation resource APIs or
    a raw Stage 1 bundle adapter if there is a concrete caller.

This order proves the uncertain model/data adaptation before investing in
production-scale orchestration.

## 15. Validation Strategy

### 15.1 Adapter and coordinate tests

- object PLY import/export preserves position, scale, rotation, opacity, and SH
  conventions within defined tolerances;
- normalization and inverse normalization round trip;
- anchor images re-render consistently from imported local PLY;
- synthetic COLMAP poses match `anchors.json`;
- target renders match `trajectory.json`;
- selected and target indices are deterministic and disjoint; and
- official `ReconstructedColmapEvalDataset` can load an adapter-produced split
  and read an item.

### 15.2 Contract and security tests

- package schema and checksum validation;
- ZIP traversal, symlink, duplicate-member, decompression-bomb, and size-limit
  rejection;
- idempotent resubmission and conflict behavior;
- WorldAct response schema/status compatibility;
- Bearer authentication and legacy inference authentication compatibility; and
- artifact archive path and checksum validation.

### 15.3 Pipeline smoke test

Use a real Stage 1 object with:

```text
3 anchors
4-8 target frames
4 ArtiFixer inference steps
500 ArtiFixer3D steps
initialization_mode=stage1_object
```

Verify frame correspondence, cancellation, PLY export, local-coordinate
geometry guards, and WorldAct inverse normalization. Then test:

```text
6 anchors
32 target frames
4 ArtiFixer inference steps
5000 ArtiFixer3D steps
initialization_mode=stage1_object
```

Compare `stage1_object`, `prepared_checkpoint`, and `scratch` experimentally on:

- anchor reprojection quality;
- target-view consistency;
- center and scale drift;
- Gaussian count and property distribution;
- convergence time; and
- final WorldAct scene alignment.

### 15.4 Infrastructure tests

- restart with queued and running Jobs;
- expired worker-attempt recovery;
- cancellation/completion optimistic-lock conflict;
- process-group termination within 30 seconds;
- GPU lease exclusivity when multi-worker scheduling is enabled; and
- concurrent identical package submission and atomic artifact publication.

### 15.5 Legacy compatibility test

Keep the existing flowers scene working through `POST /v1/inference` with its
current prepared `split.json`.

## 16. MVP Acceptance Criteria

The WorldAct MVP is complete only when:

- the current `stage2_artifixer` runner can submit one object package without
  client-side API changes;
- the service accepts objects derived from either Stage 1 `object_*.ply` or
  `source_gaussian_indices`, because the WorldAct client normalizes both into the
  same package contract;
- the adapter produces a valid ArtiFixer split from the object package without
  requiring a client-provided COLMAP scene;
- ArtiFixer3D initializes from the Stage 1 object representation and never
  silently falls back to scratch;
- a completed Job publishes a valid, checksummed `refined_local.ply` in the
  declared object-local frame;
- WorldAct imports that PLY and produces an aligned `refined_world.ply`;
- geometry guard failures prevent publication as a successful WorldAct result;
- duplicate submissions are idempotent;
- every long-running process can be cancelled within 30 seconds;
- restart recovery converges every non-terminal Job to a deterministic state;
- lineage, code/model/config versions, logs, and artifact checksums are
  traceable; and
- the existing flowers `/v1/inference` workflow remains compatible.

Corrected target images alone do not constitute target-level 3D refinement.
Completion requires a validated `refined_local.ply` that WorldAct can safely
transform back into the Stage 1 world coordinate frame.
