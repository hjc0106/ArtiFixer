# SPDX-License-Identifier: Apache-2.0
"""Official refinement stages: ArtiFixer inference + ArtiFixer3D PLY distill/export."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from artifixer_service.refinement.errors import PipelineError
from artifixer_service.refinement.process_runner import run_managed
from artifixer_service.refinement.result_validation import validate_prediction_layout


def _timeout_or_none(raw: float | int | None) -> float | None:
    if raw is None:
        return None
    value = float(raw)
    return value if value > 0 else None


def build_inference_cmd(
    *,
    job_id: str,
    split_path: Path,
    scene_id: str,
    job_save: Path,
    num_steps: int,
) -> list[str]:
    """Build the inference CLI. Tests may override via ARTIFIXER_TEST_INFERENCE_CMD JSON."""
    override = os.environ.get("ARTIFIXER_TEST_INFERENCE_CMD")
    if override:
        return list(json.loads(override))

    checkpoint = Path(os.environ.get("ARTIFIXER_CHECKPOINT", ""))
    model_id = os.environ.get("ARTIFIXER_MODEL_ID", "")
    if not checkpoint.is_file():
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"ARTIFIXER_CHECKPOINT missing or not a file: {checkpoint}",
            retryable=False,
        )
    if not model_id:
        raise PipelineError("ARTIFIXER_INFERENCE_FAILED", "ARTIFIXER_MODEL_ID is not set", retryable=False)

    nproc = int(os.environ.get("ARTIFIXER_NPROC_PER_NODE", "1"))
    context_parallel_size = int(os.environ.get("ARTIFIXER_CONTEXT_PARALLEL_SIZE", str(nproc)))
    inference_pipeline = os.environ.get(
        "ARTIFIXER_INFERENCE_PIPELINE",
        "bidirectional" if nproc > 1 else "kv_cache",
    )
    max_neighbors = os.environ.get("ARTIFIXER_MAX_NEIGHBORS_PER_ENCODE")
    attention_backend = os.environ.get("ARTIFIXER_ATTENTION_BACKEND")
    timeout_min = int(os.environ.get("ARTIFIXER_DISTRIBUTED_TIMEOUT_MINUTES", "60"))

    if nproc > 1:
        master_port = 29600 + (abs(hash(job_id)) % 1000)
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            f"--master_port={master_port}",
            "-m",
            "model_eval.run_inference",
            "--evalset",
            "reconstructed_colmap",
            "--checkpoint_pt",
            str(checkpoint),
            "--model_id",
            model_id,
            "--save_dir",
            str(job_save),
            "--split_path",
            str(split_path),
            "--scene_id",
            scene_id,
            "--render_trajectory",
            "trajectory",
            "--inference_pipeline",
            inference_pipeline,
            "--context_parallel_size",
            str(context_parallel_size),
            "--num_inference_steps",
            str(num_steps),
            "--distributed_timeout_minutes",
            str(timeout_min),
            "--save_frame_outputs_only",
            "--replace_if_exists",
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "model_eval.run_inference",
            "--evalset",
            "reconstructed_colmap",
            "--checkpoint_pt",
            str(checkpoint),
            "--model_id",
            model_id,
            "--save_dir",
            str(job_save),
            "--split_path",
            str(split_path),
            "--scene_id",
            scene_id,
            "--render_trajectory",
            "trajectory",
            "--inference_pipeline",
            inference_pipeline,
            "--context_parallel_size",
            "1",
            "--num_inference_steps",
            str(num_steps),
            "--save_frame_outputs_only",
            "--replace_if_exists",
        ]
    if attention_backend:
        cmd.extend(["--attention_backend", attention_backend])
    if max_neighbors:
        cmd.extend(["--max_neighbors_per_encode", str(max_neighbors)])
    return cmd


def build_artifixer3d_cmd(
    *,
    scene_root: Path,
    split_path: Path,
    scene_id: str,
    artifixer_frames_dir: Path,
    initial_ply: Path,
    export_ply_path: Path,
    output_root: Path,
    steps: int,
    config_name: str,
) -> list[str]:
    override = os.environ.get("ARTIFIXER_TEST_3D_CMD")
    if override:
        return list(json.loads(override))
    return [
        sys.executable,
        "-m",
        "data_processing.run_artifixer3d",
        "--scene_root",
        str(scene_root),
        "--split_path",
        str(split_path),
        "--scene_id",
        scene_id,
        "--artifixer_frames_dir",
        str(artifixer_frames_dir),
        "--output_root",
        str(output_root),
        "--initial_ply",
        str(initial_ply),
        "--export_ply_path",
        str(export_ply_path),
        "--artifixer3d_steps",
        str(steps),
        "--config_name",
        config_name,
        "--phases",
        "distill",
        "--replace",
    ]


def run_artifixer_inference(
    *,
    job_id: str,
    split_path: Path,
    scene_id: str,
    save_dir: Path,
    target_count: int,
    num_inference_steps: int,
    is_cancel_requested: Callable[[], bool],
    timeout_seconds: float | None = None,
    expected_wh: tuple[int, int] | None = None,
) -> Path:
    """Launch ArtiFixer inference as a managed subprocess (killable process group)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    job_save = save_dir / job_id
    if job_save.exists():
        shutil.rmtree(job_save)
    job_save.mkdir(parents=True, exist_ok=True)

    cmd = build_inference_cmd(
        job_id=job_id,
        split_path=split_path,
        scene_id=scene_id,
        job_save=job_save,
        num_steps=num_inference_steps,
    )
    timeout = _timeout_or_none(timeout_seconds)
    if timeout is None:
        timeout = _timeout_or_none(float(os.environ.get("ARTIFIXER_INFERENCE_TIMEOUT_SECONDS", "0") or 0))

    def _outputs_ready() -> bool:
        try:
            pred = _find_prediction_dir(job_save, scene_id)
            validate_prediction_layout(pred, target_count=target_count, expected_wh=expected_wh)
            return True
        except Exception:
            return False

    run_managed(
        cmd,
        job_id=job_id,
        is_cancel_requested=is_cancel_requested,
        timeout_seconds=timeout,
        fail_code="ARTIFIXER_INFERENCE_FAILED",
        timeout_code="ARTIFIXER_INFERENCE_TIMEOUT",
        success_when=_outputs_ready,
    )

    pred_dir = _find_prediction_dir(job_save, scene_id)
    validate_prediction_layout(pred_dir, target_count=target_count, expected_wh=expected_wh)
    validate_prediction_frames(pred_dir, target_count=target_count)
    return pred_dir


def _find_prediction_dir(save_dir: Path, scene_id: str) -> Path:
    candidates = [
        save_dir / scene_id / "frames" / "batch_0000" / "pred",
        *save_dir.glob("**/frames/batch_0000/pred"),
    ]
    for path in candidates:
        if path.is_dir() and any(path.glob("*.png")):
            return path
    # Test harness may write frames directly under job_save.
    if any(save_dir.glob("*.png")):
        return save_dir
    direct = save_dir / "pred"
    if direct.is_dir() and any(direct.glob("*.png")):
        return direct
    raise PipelineError(
        "ARTIFIXER_INFERENCE_FAILED",
        f"could not locate prediction frames under {save_dir}",
        retryable=False,
    )


def validate_prediction_frames(pred_dir: Path, *, target_count: int) -> None:
    """Structural + light quality checks on ArtiFixer predictions."""
    pred_dir = Path(pred_dir)
    pngs = sorted(pred_dir.glob("*.png"))
    if len(pngs) < target_count:
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"expected >= {target_count} prediction PNGs, found {len(pngs)} in {pred_dir}",
            retryable=False,
        )
    sizes = set()
    for path in pngs[:target_count]:
        if path.stat().st_size <= 0:
            raise PipelineError("ARTIFIXER_INFERENCE_FAILED", f"empty prediction: {path}", retryable=False)
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        if rgb.size == 0:
            raise PipelineError("ARTIFIXER_INFERENCE_FAILED", f"unreadable prediction: {path}", retryable=False)
        sizes.add(rgb.shape[:2])
        mean = float(rgb.mean())
        if mean < 1.0:
            raise PipelineError(
                "ARTIFIXER_INFERENCE_FAILED",
                f"near-black prediction: {path.name} mean={mean:.3f}",
                retryable=False,
            )
        if mean > 254.0:
            raise PipelineError(
                "ARTIFIXER_INFERENCE_FAILED",
                f"near-white prediction: {path.name} mean={mean:.3f}",
                retryable=False,
            )
        if float(rgb.std()) < 1e-3 and 30.0 <= mean <= 34.0:
            raise PipelineError(
                "ARTIFIXER_INFERENCE_FAILED",
                f"constant-gray placeholder-like prediction: {path.name}",
                retryable=False,
            )
    if len(sizes) != 1:
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"inconsistent prediction resolutions: {sorted(sizes)}",
            retryable=False,
        )


def run_artifixer3d_export(
    *,
    job_id: str,
    scene_root: Path,
    split_path: Path,
    scene_id: str,
    artifixer_frames_dir: Path,
    initial_ply: Path,
    export_ply_path: Path,
    output_root: Path,
    distillation_steps: int,
    config_name: str,
    is_cancel_requested: Callable[[], bool],
    timeout_seconds: float | None = None,
) -> Path:
    """Distill with Stage-1 PLY init and export refined_local.ply via managed subprocess."""
    export_ply_path = Path(export_ply_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    # Stage under output_root then atomically publish — avoids truncated NFS PLYs / SIGBUS
    # when export is interrupted mid-write on shared storage.
    staging_ply = output_root / f".{export_ply_path.name}.staging"
    export_ply_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (export_ply_path, staging_ply):
        if path.exists():
            path.unlink()

    cmd = build_artifixer3d_cmd(
        scene_root=scene_root,
        split_path=split_path,
        scene_id=scene_id,
        artifixer_frames_dir=artifixer_frames_dir,
        initial_ply=initial_ply,
        export_ply_path=staging_ply,
        output_root=output_root,
        steps=distillation_steps,
        config_name=config_name,
    )
    timeout = _timeout_or_none(timeout_seconds)
    if timeout is None:
        timeout = _timeout_or_none(float(os.environ.get("ARTIFIXER_3D_TIMEOUT_SECONDS", "0") or 0))

    try:
        run_managed(
            cmd,
            job_id=job_id,
            is_cancel_requested=is_cancel_requested,
            timeout_seconds=timeout,
            fail_code="ARTIFIXER3D_FAILED",
            timeout_code="ARTIFIXER3D_TIMEOUT",
        )
    except PipelineError:
        for path in (export_ply_path, staging_ply):
            if path.exists() and path.stat().st_size <= 0:
                path.unlink()
        raise

    if not staging_ply.is_file() or staging_ply.stat().st_size <= 0:
        raise PipelineError("PLY_EXPORT_FAILED", f"missing export PLY: {staging_ply}", retryable=False)
    header = staging_ply.read_bytes()[:4]
    if header != b"ply\n" and not header.startswith(b"ply"):
        raise PipelineError("PLY_EXPORT_FAILED", f"export is not a PLY: {staging_ply}", retryable=False)
    shutil.copy2(staging_ply, export_ply_path)
    try:
        staging_ply.unlink()
    except OSError:
        pass
    return export_ply_path


def assert_not_byte_identical(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        raise PipelineError("PLY_EXPORT_FAILED", "export path equals input PLY path", retryable=False)
    if src.is_file() and dst.is_file() and src.read_bytes() == dst.read_bytes():
        raise PipelineError(
            "PLY_EXPORT_FAILED",
            "refined_local.ply is a byte-identical copy of object_local.ply",
            retryable=False,
        )
