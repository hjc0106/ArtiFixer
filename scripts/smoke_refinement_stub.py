#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-process smoke for refinement stub (no GPU / no inference engine).

Usage (inside artifixer:cuda13):
  python scripts/smoke_refinement_stub.py /path/to/object_package.zip /tmp/jobs
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from artifixer_service.refinement.queue import InMemoryQueue
from artifixer_service.refinement.routes import reset_runtime, router
from artifixer_service.refinement.storage import JobStorage


def main(archive_path: str, job_root: str) -> int:
    reset_runtime(JobStorage(Path(job_root)), InMemoryQueue(max_workers=1))
    app = FastAPI()
    app.include_router(router)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/healthz").json()["ok"] is True

    archive = Path(archive_path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        manifest = zf.read("manifest.json").decode()

    r = client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "smoke:obj_smoke:v1"},
    )
    print("create", r.status_code, r.text)
    r.raise_for_status()
    job_id = r.json()["job_id"]

    for _ in range(100):
        s = client.get(f"/v1/refinement-jobs/{job_id}").json()
        print("status", s["status"], s.get("stage"), s.get("progress"), s.get("message"), s.get("error"))
        if s["status"] in {"completed", "failed", "cancelled", "completed_with_validation_failure"}:
            break
        time.sleep(0.1)
    else:
        print("timeout", file=sys.stderr)
        return 1

    if s["status"] != "completed":
        print("failed status", s, file=sys.stderr)
        return 1

    arts = client.get(f"/v1/refinement-jobs/{job_id}/artifacts")
    print("artifacts", arts.status_code, list(arts.json().keys()))
    arts.raise_for_status()
    dl = client.get(f"/v1/refinement-jobs/{job_id}/artifacts/download")
    print("download", dl.status_code, len(dl.content))
    dl.raise_for_status()

    r2 = client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers={"Idempotency-Key": "smoke:obj_smoke:v1"},
    )
    print("idempotent", r2.status_code, r2.json())
    assert r2.json()["job_id"] == job_id
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
