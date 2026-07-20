# SPDX-License-Identifier: Apache-2.0
"""In-process stub refinement Job API smoke (no GPU / inference engine)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from artifixer_service.refinement.artifacts import MANIFEST_NAME
from artifixer_service.refinement.queue import InMemoryQueue
from artifixer_service.refinement.routes import reset_runtime, router
from artifixer_service.refinement.storage import JobStorage


def _tiny_png() -> bytes:
    return bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
    )


def _make_package_zip(tmp_path: Path) -> tuple[bytes, str]:
    pkg = tmp_path / "pkg"
    anchors = pkg / "anchors"
    anchors.mkdir(parents=True)
    (pkg / "object_local.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n",
        encoding="utf-8",
    )
    eye = np.eye(4).tolist()
    (pkg / "normalization.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "center": [0, 0, 0],
                "radius": 1.0,
                "local_to_world": eye,
                "world_to_local": eye,
                "quantile": [0.02, 0.98],
                "num_gaussians": 1,
            }
        ),
        encoding="utf-8",
    )
    png = _tiny_png()
    anchor_entries = []
    for i in range(3):
        (anchors / f"frame_00{i}.png").write_bytes(png)
        (anchors / f"frame_00{i}_mask.png").write_bytes(png)
        c2w = [
            [1.0, 0.0, 0.0, float(i)],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        anchor_entries.append(
            {
                "index": i,
                "source_view_index": i,
                "rgb_path": f"anchors/frame_00{i}.png",
                "mask_path": f"anchors/frame_00{i}_mask.png",
                "transform_matrix": c2w,
                "fl_x": 500.0,
                "fl_y": 500.0,
                "cx": 256.0,
                "cy": 256.0,
                "w": 512,
                "h": 512,
                "mask_area_ratio": 0.4,
                "quality_score": 1.0,
            }
        )
    (pkg / "anchors.json").write_text(
        json.dumps({"schema_version": "1.0", "image_size": 512, "anchors": anchor_entries}),
        encoding="utf-8",
    )
    (pkg / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "camera_model": "OPENCV",
                "fl_x": 500.0,
                "fl_y": 500.0,
                "cx": 256.0,
                "cy": 256.0,
                "w": 512,
                "h": 512,
                "frames": [
                    {
                        "file_path": "targets/frame_000.png",
                        "transform_matrix": [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 2.5],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        "fl_x": 500.0,
                        "fl_y": 500.0,
                        "cx": 256.0,
                        "cy": 256.0,
                        "w": 512,
                        "h": 512,
                        "kind": "horizontal",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    files = []
    for path in sorted(pkg.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"path": path.relative_to(pkg).as_posix(), "sha256": digest})
    content = hashlib.sha256()
    for item in files:
        content.update(item["path"].encode())
        content.update(bytes.fromhex(item["sha256"]))
    manifest = {
        "schema_version": "1.0",
        "object_id": "obj_stub",
        "object_name": "stub",
        "prompt": "a complete object",
        "pipeline": "artifixer3d",
        "model": "artifixer-14b",
        "anchor_count": 3,
        "target_count": 1,
        "base_reconstruction_steps": 1000,
        "distillation_steps": 500,
        "run_artifixer3d_plus": False,
        "image_size": 512,
        "files": files,
        "input_sha256": content.hexdigest(),
        "created_at": "2026-01-01T00:00:00Z",
    }
    (pkg / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path in sorted(pkg.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(pkg).as_posix())
    return buf.getvalue(), json.dumps(manifest)


@pytest.fixture()
def refinement_client(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_JOB_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "stub")
    monkeypatch.delenv("ARTIFIXER_SERVICE_TOKEN", raising=False)
    # Ambient service env (e.g. smoke MAX_3D_STEPS=10) must not leak into tests.
    monkeypatch.delenv("ARTIFIXER_MAX_3D_STEPS", raising=False)
    monkeypatch.delenv("ARTIFIXER_NUM_INFERENCE_STEPS", raising=False)
    reset_runtime(JobStorage(tmp_path / "jobs"), InMemoryQueue(max_workers=1))
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_official_real_without_checkpoint_fails_with_inference_code(tmp_path, refinement_client, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "official")
    monkeypatch.setenv("ARTIFIXER_OFFICIAL_BACKEND", "real")
    monkeypatch.delenv("ARTIFIXER_CHECKPOINT", raising=False)
    monkeypatch.delenv("ARTIFIXER_MODEL_ID", raising=False)
    archive, manifest = _make_package_zip(tmp_path)
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:real-missing-ckpt"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    status = None
    for _ in range(200):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None
    assert status["status"] == "failed"
    assert status["error"]["code"] == "ARTIFIXER_INFERENCE_FAILED"


def test_fake_official_runs_adapter_and_marks_refinement_applied(tmp_path, refinement_client, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "official")
    monkeypatch.setenv("ARTIFIXER_OFFICIAL_BACKEND", "fake")
    archive, manifest = _make_package_zip(tmp_path)
    # Fake official needs a fuller normalization schema for adapter? Adapter only reads JSON loosely.
    # Rebuild package with trajectory/anchors that have valid look-at poses — _make_package_zip is enough.
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:fake-official"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    status = None
    for _ in range(200):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None, "no status"
    assert status["status"] == "completed", status
    assert status["message"] == "official_fake_ok"
    dl = refinement_client.get(f"/v1/refinement-jobs/{job_id}/artifacts/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        summary = json.loads(zf.read("refinement_summary.json"))
    assert summary["pipeline"] == "official"
    assert summary["refinement_applied"] is True
    assert summary.get("backend") == "fake"


def test_fake_official_rejects_distillation_steps_over_max(tmp_path, refinement_client, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "official")
    monkeypatch.setenv("ARTIFIXER_OFFICIAL_BACKEND", "fake")
    monkeypatch.setenv("ARTIFIXER_MAX_3D_STEPS", "10")
    archive, manifest = _make_package_zip(tmp_path)
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:steps-over-max"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    status = None
    for _ in range(200):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None
    assert status["status"] == "failed"
    assert status["error"]["code"] == "PACKAGE_MANIFEST_INVALID"


def test_fake_official_records_manifest_distillation_steps(tmp_path, refinement_client, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "official")
    monkeypatch.setenv("ARTIFIXER_OFFICIAL_BACKEND", "fake")
    monkeypatch.setenv("ARTIFIXER_MAX_3D_STEPS", "1000")
    archive, manifest = _make_package_zip(tmp_path)
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:steps-recorded"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    status = None
    for _ in range(200):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None
    assert status["status"] == "completed"
    root = Path(os.environ["ARTIFIXER_JOB_ROOT"]) / job_id / "artifacts"
    resolved = json.loads((root / "resolved_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    assert resolved["distillation_steps"] == 500
    assert metrics["distillation_steps"] == 500


def test_unknown_pipeline_mode_fails_without_stub_copy(tmp_path, refinement_client, monkeypatch):
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "not-a-pipeline")
    archive, manifest = _make_package_zip(tmp_path)
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:bad-mode"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]

    status = None
    for _ in range(100):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None
    assert status["status"] == "failed"
    assert status["error"] is not None
    assert status["error"]["code"] == "PIPELINE_CONFIG_INVALID"
    assert "not-a-pipeline" in status["error"]["message"]
    artifacts = Path(os.environ["ARTIFIXER_JOB_ROOT"]) / job_id / "artifacts"
    assert not (artifacts / "refined_local.ply").exists()


def test_stub_job_completes_with_explicit_stub_flags(tmp_path, refinement_client):
    archive, manifest = _make_package_zip(tmp_path)
    r = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:v1"},
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]

    status = None
    for _ in range(100):
        status = refinement_client.get(f"/v1/refinement-jobs/{job_id}").json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status is not None
    assert status["status"] == "completed"
    assert status["message"] == "stub_ok"

    arts = refinement_client.get(f"/v1/refinement-jobs/{job_id}/artifacts")
    assert arts.status_code == 200
    dl = refinement_client.get(f"/v1/refinement-jobs/{job_id}/artifacts/download")
    assert dl.status_code == 200

    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = set(zf.namelist())
        assert "refined_local.ply" in names
        assert "refinement_summary.json" in names
        assert MANIFEST_NAME in names
        summary = json.loads(zf.read("refinement_summary.json"))
        manifest_json = json.loads(zf.read(MANIFEST_NAME))
    assert summary["pipeline"] == "stub"
    assert summary["refinement_applied"] is False
    assert all(entry["path"] != MANIFEST_NAME for entry in manifest_json["files"])

    r2 = refinement_client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "test:obj_stub:v1"},
    )
    assert r2.status_code == 200
    assert r2.json()["job_id"] == job_id
