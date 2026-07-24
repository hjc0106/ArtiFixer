# SPDX-License-Identifier: Apache-2.0
"""Resolve per-job official pipeline configuration from package manifest + env caps."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from artifixer_service.refinement.contracts import PackageManifest
from artifixer_service.refinement.errors import PipelineError


def max_3d_steps() -> int:
    return int(os.environ.get("ARTIFIXER_MAX_3D_STEPS", "5000"))


def default_inference_steps() -> int:
    return int(os.environ.get("ARTIFIXER_NUM_INFERENCE_STEPS", "30"))


def resolve_official_config(manifest: PackageManifest) -> dict[str, Any]:
    """Build the resolved config used by inference, distill, summary, and metrics.

    ``manifest.distillation_steps`` is the per-job step count. Env provides:
    - ``ARTIFIXER_MAX_3D_STEPS`` hard upper bound (reject if exceeded)
    - ``ARTIFIXER_NUM_INFERENCE_STEPS`` default inference steps (not in manifest)
    - ``ARTIFIXER_3D_STEPS`` is NOT used to override the package value
    """
    max_steps = max_3d_steps()
    steps = int(manifest.distillation_steps)
    if steps < 1 or steps > max_steps:
        raise PipelineError(
            "PACKAGE_MANIFEST_INVALID",
            f"distillation_steps={steps} outside allowed range [1, {max_steps}] "
            f"(ARTIFIXER_MAX_3D_STEPS)",
            retryable=False,
        )

    config = {
        "model": manifest.model,
        "base_reconstruction_steps": int(manifest.base_reconstruction_steps),
        "distillation_steps": steps,
        "run_artifixer3d_plus": bool(manifest.run_artifixer3d_plus),
        "num_inference_steps": default_inference_steps(),
        "max_3d_steps": max_steps,
        "inference_timeout_seconds": float(os.environ.get("ARTIFIXER_INFERENCE_TIMEOUT_SECONDS", "0") or 0),
        "artifixer3d_timeout_seconds": float(os.environ.get("ARTIFIXER_3D_TIMEOUT_SECONDS", "0") or 0),
        "process_term_grace_seconds": float(os.environ.get("ARTIFIXER_PROCESS_TERM_GRACE_SECONDS", "10")),
        "artifixer3d_config": os.environ.get(
            "ARTIFIXER_3D_CONFIG",
            "apps/colmap_3dgut_sparse_mcmc_lpips",
        ),
        "checkpoint": os.environ.get("ARTIFIXER_CHECKPOINT"),
        "model_id": os.environ.get("ARTIFIXER_MODEL_ID"),
    }
    return config


def write_resolved_config(artifacts_dir: Path, config: dict[str, Any]) -> Path:
    path = Path(artifacts_dir) / "resolved_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path
