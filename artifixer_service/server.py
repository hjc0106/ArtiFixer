# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from model_eval.checkpoint_loading import load_transformer_checkpoint
from model_eval.run_inference import (
    clear_existing_scene_outputs,
    create_dataset,
    finalize_video_outputs,
    get_eval_pipe,
    get_output_dir,
    parse_args as parse_inference_args,
    process_items_with_context_parallel,
)


class JobCancelled(Exception):
    """Raised when a job is cancelled while running or before start."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InferenceRequest(BaseModel):
    split_path: str = Field(description="Container-visible path to a prepared split.json")
    render_trajectory: Literal["val_frames", "all_frames", "trajectory"] = "all_frames"
    scene_id: str | None = None
    num_views: int | None = Field(default=None, ge=1)
    num_inference_steps: int = Field(default=4, ge=1)
    max_neighbors_per_encode: int | None = Field(default=None, ge=1)
    output_fps: int = Field(default=15, ge=1)
    save_frame_outputs_only: bool = False
    replace_if_exists: bool = False


class JobRecord(BaseModel):
    id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    request: InferenceRequest
    output_dir: str | None = None
    error: str | None = None


class InferenceEngine:
    def __init__(
        self,
        checkpoint: Path,
        save_dir: Path,
        model_id: str,
        attention_backend: str | None,
        nproc_per_node: int,
        context_parallel_size: int,
        inference_pipeline: str,
        max_neighbors_per_encode: int | None,
        distributed_timeout_minutes: int,
    ):
        argv = [
            "--evalset", "reconstructed_colmap",
            "--checkpoint_pt", str(checkpoint),
            "--save_dir", str(save_dir),
            "--split_path", "/tmp/artifixer-service-placeholder-split.json",
            "--model_id", model_id,
            "--inference_pipeline", inference_pipeline,
            "--context_parallel_size", str(context_parallel_size),
        ]
        if attention_backend:
            argv.extend(["--attention_backend", attention_backend])
        if max_neighbors_per_encode is not None:
            argv.extend(["--max_neighbors_per_encode", str(max_neighbors_per_encode)])
        self.base_args = parse_inference_args(argv)
        self.checkpoint = checkpoint
        self.save_dir = save_dir
        self.model_id = model_id
        self.attention_backend = attention_backend
        self.nproc_per_node = nproc_per_node
        self.context_parallel_size = context_parallel_size
        self.inference_pipeline = inference_pipeline
        self.max_neighbors_per_encode = max_neighbors_per_encode
        self.distributed_timeout_minutes = distributed_timeout_minutes
        self.device = torch.device("cuda:0")
        self.pipe = None
        self.multi_gpu = nproc_per_node > 1
        self._lock = threading.Lock()
        self._cancel_requested: set[str] = set()
        self._active_procs: dict[str, subprocess.Popen] = {}

    def load(self) -> None:
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside the container")
        visible = torch.cuda.device_count()
        if self.nproc_per_node > visible:
            raise RuntimeError(
                f"nproc_per_node={self.nproc_per_node} exceeds visible CUDA devices ({visible})"
            )
        if self.nproc_per_node % self.context_parallel_size != 0:
            raise RuntimeError(
                f"nproc_per_node={self.nproc_per_node} must be divisible by "
                f"context_parallel_size={self.context_parallel_size}"
            )
        self.save_dir.mkdir(parents=True, exist_ok=True)

        if self.multi_gpu:
            print(
                f"Multi-GPU service mode: nproc_per_node={self.nproc_per_node}, "
                f"context_parallel_size={self.context_parallel_size}, "
                f"inference_pipeline={self.inference_pipeline}. "
                "Each job launches torchrun and loads the model on the worker GPUs.",
                flush=True,
            )
            return

        torch.cuda.set_device(self.device)
        print(f"Loading ArtiFixer pipeline on {torch.cuda.get_device_name(0)}", flush=True)
        self.pipe = get_eval_pipe(self.base_args, self.device)
        load_transformer_checkpoint(self.pipe.transformer, self.base_args)
        self.pipe.transformer.eval()
        print(f"Loaded checkpoint: {self.checkpoint}", flush=True)

    def _build_job_args(self, job_id: str, request: InferenceRequest):
        split_path = Path(request.split_path).resolve()
        if not split_path.is_file():
            raise FileNotFoundError(f"split_path not found inside container: {split_path}")

        args = copy(self.base_args)
        args.split_path = split_path
        args.render_trajectory = request.render_trajectory
        args.scene_id = request.scene_id
        args.num_views = request.num_views
        args.num_inference_steps = request.num_inference_steps
        args.max_neighbors_per_encode = (
            request.max_neighbors_per_encode
            if request.max_neighbors_per_encode is not None
            else self.max_neighbors_per_encode
        )
        args.output_fps = request.output_fps
        args.save_frame_outputs_only = request.save_frame_outputs_only
        args.replace_if_exists = request.replace_if_exists
        args.save_dir = self.save_dir / job_id
        args.inference_pipeline = self.inference_pipeline
        args.context_parallel_size = self.context_parallel_size
        args.distributed_timeout_minutes = self.distributed_timeout_minutes
        return args

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancel_requested

    def request_cancel(self, job_id: str) -> bool:
        """Mark job cancelled and kill its torchrun process group if running.

        Returns True if a running subprocess was signaled.
        """
        with self._lock:
            self._cancel_requested.add(job_id)
            proc = self._active_procs.get(job_id)
        if proc is None or proc.poll() is not None:
            return False
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return False
        print(f"Job {job_id}: sent SIGTERM to process group {proc.pid}", flush=True)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            print(f"Job {job_id}: sent SIGKILL to process group {proc.pid}", flush=True)
        return True

    def clear_cancel(self, job_id: str) -> None:
        with self._lock:
            self._cancel_requested.discard(job_id)
            self._active_procs.pop(job_id, None)

    @torch.inference_mode()
    def infer_single_gpu(self, job_id: str, request: InferenceRequest) -> str:
        if self.pipe is None:
            raise RuntimeError("Inference pipeline is not loaded")
        if self.is_cancel_requested(job_id):
            raise JobCancelled(f"Job {job_id} was cancelled")
        args = self._build_job_args(job_id, request)
        dataset = create_dataset(args, rank=0)
        output_dir = get_output_dir(args)
        if args.replace_if_exists:
            clear_existing_scene_outputs(output_dir, dataset)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Job {job_id}: writing outputs to {output_dir}", flush=True)
        process_items_with_context_parallel(
            self.pipe, dataset, args, output_dir,
            rank=0, world_size=1, device=self.device,
        )
        if self.is_cancel_requested(job_id):
            raise JobCancelled(f"Job {job_id} was cancelled")
        if not args.save_frame_outputs_only:
            finalize_video_outputs(output_dir, fps=args.output_fps, replace=args.replace_if_exists)
        torch.cuda.empty_cache()
        return str(output_dir)

    def infer_multi_gpu(self, job_id: str, request: InferenceRequest) -> str:
        if self.is_cancel_requested(job_id):
            raise JobCancelled(f"Job {job_id} was cancelled")
        args = self._build_job_args(job_id, request)
        args.save_dir.mkdir(parents=True, exist_ok=True)
        output_dir = get_output_dir(args)
        # Master port unique per job; jobs are serial so collisions are unlikely.
        master_port = 29500 + (int(job_id[:4], 16) % 1000)

        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={self.nproc_per_node}",
            f"--master_port={master_port}",
            "-m", "model_eval.run_inference",
            "--evalset", "reconstructed_colmap",
            "--checkpoint_pt", str(self.checkpoint),
            "--model_id", self.model_id,
            "--save_dir", str(args.save_dir),
            "--split_path", str(args.split_path),
            "--render_trajectory", args.render_trajectory,
            "--inference_pipeline", self.inference_pipeline,
            "--context_parallel_size", str(self.context_parallel_size),
            "--num_inference_steps", str(args.num_inference_steps),
            "--output_fps", str(args.output_fps),
            "--distributed_timeout_minutes", str(self.distributed_timeout_minutes),
        ]
        if self.attention_backend:
            cmd.extend(["--attention_backend", self.attention_backend])
        if args.scene_id:
            cmd.extend(["--scene_id", args.scene_id])
        if args.num_views is not None:
            cmd.extend(["--num_views", str(args.num_views)])
        if args.max_neighbors_per_encode is not None:
            cmd.extend(["--max_neighbors_per_encode", str(args.max_neighbors_per_encode)])
        if args.save_frame_outputs_only:
            cmd.append("--save_frame_outputs_only")
        if args.replace_if_exists:
            cmd.append("--replace_if_exists")

        print(f"Job {job_id}: launching multi-GPU inference -> {output_dir}", flush=True)
        print(" ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, start_new_session=True)
        with self._lock:
            self._active_procs[job_id] = proc
        try:
            if self.is_cancel_requested(job_id):
                self.request_cancel(job_id)
                raise JobCancelled(f"Job {job_id} was cancelled")
            returncode = proc.wait()
            if self.is_cancel_requested(job_id):
                raise JobCancelled(f"Job {job_id} was cancelled")
            if returncode != 0:
                raise RuntimeError(
                    f"torchrun inference failed with exit code {returncode} for job {job_id}"
                )
            if not output_dir.is_dir():
                raise RuntimeError(f"Expected output directory was not created: {output_dir}")
            return str(output_dir)
        finally:
            with self._lock:
                self._active_procs.pop(job_id, None)

    def infer(self, job_id: str, request: InferenceRequest) -> str:
        if self.multi_gpu:
            return self.infer_multi_gpu(job_id, request)
        return self.infer_single_gpu(job_id, request)


def create_app(
    checkpoint: Path,
    save_dir: Path,
    model_id: str = "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    attention_backend: str | None = None,
    api_key: str | None = None,
    nproc_per_node: int = 1,
    context_parallel_size: int = 1,
    inference_pipeline: str = "kv_cache",
    max_neighbors_per_encode: int | None = None,
    distributed_timeout_minutes: int = 60,
) -> FastAPI:
    engine = InferenceEngine(
        checkpoint=checkpoint,
        save_dir=save_dir,
        model_id=model_id,
        attention_backend=attention_backend,
        nproc_per_node=nproc_per_node,
        context_parallel_size=context_parallel_size,
        inference_pipeline=inference_pipeline,
        max_neighbors_per_encode=max_neighbors_per_encode,
        distributed_timeout_minutes=distributed_timeout_minutes,
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="artifixer-gpu")
    jobs: dict[str, JobRecord] = {}
    jobs_lock = threading.Lock()
    ready = False

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal ready
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, engine.load)
        ready = True
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="ArtiFixer Inference Service", version="1.0.0", lifespan=lifespan)

    def authorize(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and x_api_key != api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    def update_job(job_id: str, **updates) -> None:
        with jobs_lock:
            jobs[job_id] = jobs[job_id].model_copy(update=updates)

    def execute_job(job_id: str, request: InferenceRequest) -> str:
        if engine.is_cancel_requested(job_id):
            raise JobCancelled(f"Job {job_id} was cancelled before start")
        update_job(job_id, status="running", started_at=utc_now())
        return engine.infer(job_id, request)

    async def run_job(job_id: str, request: InferenceRequest) -> None:
        try:
            loop = asyncio.get_running_loop()
            output_dir = await loop.run_in_executor(executor, execute_job, job_id, request)
            if engine.is_cancel_requested(job_id):
                update_job(
                    job_id,
                    status="cancelled",
                    finished_at=utc_now(),
                    error="Cancelled by client",
                )
            else:
                update_job(job_id, status="succeeded", output_dir=output_dir, finished_at=utc_now())
        except JobCancelled as exc:
            print(f"Job {job_id} cancelled: {exc}", flush=True)
            update_job(
                job_id,
                status="cancelled",
                finished_at=utc_now(),
                error=str(exc),
            )
        except Exception:
            if engine.is_cancel_requested(job_id):
                update_job(
                    job_id,
                    status="cancelled",
                    finished_at=utc_now(),
                    error="Cancelled by client",
                )
            else:
                error = traceback.format_exc()
                print(f"Job {job_id} failed:\n{error}", flush=True)
                update_job(job_id, status="failed", error=error, finished_at=utc_now())
        finally:
            engine.clear_cancel(job_id)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ready" if ready else "starting",
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "nproc_per_node": nproc_per_node,
            "context_parallel_size": context_parallel_size,
            "inference_pipeline": inference_pipeline,
            "checkpoint": str(checkpoint),
        }

    @app.post("/v1/inference", response_model=JobRecord, dependencies=[Depends(authorize)])
    async def submit(request: InferenceRequest) -> JobRecord:
        if not ready:
            raise HTTPException(status_code=503, detail="Model is still loading")
        job_id = uuid.uuid4().hex
        job = JobRecord(id=job_id, status="queued", created_at=utc_now(), request=request)
        with jobs_lock:
            jobs[job_id] = job
        asyncio.create_task(run_job(job_id, request))
        return job

    @app.get("/v1/jobs/{job_id}", response_model=JobRecord, dependencies=[Depends(authorize)])
    def get_job(job_id: str) -> JobRecord:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/v1/jobs/{job_id}/cancel", response_model=JobRecord, dependencies=[Depends(authorize)])
    def cancel_job(job_id: str) -> JobRecord:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status in ("succeeded", "failed", "cancelled"):
            raise HTTPException(status_code=409, detail=f"Job is already {job.status}")

        signaled = engine.request_cancel(job_id)
        if job.status == "queued":
            update_job(
                job_id,
                status="cancelled",
                finished_at=utc_now(),
                error="Cancelled by client before start",
            )
        elif job.status == "running" and not engine.multi_gpu and not signaled:
            # Single-GPU runs in-process; mid-run cancel is best-effort after current step.
            print(
                f"Job {job_id}: cancel requested for in-process single-GPU run "
                "(stops after the current blocking call returns)",
                flush=True,
            )
        with jobs_lock:
            return jobs[job_id]

    @app.get("/v1/jobs", response_model=list[JobRecord], dependencies=[Depends(authorize)])
    def list_jobs() -> list[JobRecord]:
        with jobs_lock:
            return list(reversed(jobs.values()))

    @app.get("/v1/jobs/{job_id}/download", dependencies=[Depends(authorize)])
    def download_job(job_id: str) -> FileResponse:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "succeeded" or job.output_dir is None:
            raise HTTPException(status_code=409, detail=f"Job is not ready: {job.status}")

        output_dir = Path(job.output_dir)
        if not output_dir.is_dir():
            raise HTTPException(status_code=404, detail="Job output directory is missing")
        archive_base = save_dir / job_id / "artifixer-result"
        archive_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=output_dir))
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"artifixer-{job_id}.zip",
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve ArtiFixer inference over HTTP")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-id", default="Wan-AI/Wan2.1-T2V-14B-Diffusers")
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--api-key", default=os.environ.get("ARTIFIXER_API_KEY"))
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="GPUs per inference job. Values >1 launch torchrun with context parallelism.",
    )
    parser.add_argument(
        "--context-parallel-size",
        type=int,
        default=None,
        help="Context-parallel group size. Defaults to --nproc-per-node.",
    )
    parser.add_argument(
        "--inference-pipeline",
        choices=["kv_cache", "bidirectional"],
        default=None,
        help="Inference pipeline. Defaults to bidirectional when nproc>1, else kv_cache.",
    )
    parser.add_argument(
        "--max-neighbors-per-encode",
        type=int,
        default=None,
        help="Default max neighbor RGB frames to VAE-encode at once (overridable per request).",
    )
    parser.add_argument("--distributed-timeout-minutes", type=int, default=60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    nproc = args.nproc_per_node
    context_parallel_size = args.context_parallel_size or nproc
    inference_pipeline = args.inference_pipeline or ("bidirectional" if nproc > 1 else "kv_cache")
    import uvicorn

    app = create_app(
        checkpoint=args.checkpoint,
        save_dir=args.save_dir,
        model_id=args.model_id,
        attention_backend=args.attention_backend,
        api_key=args.api_key,
        nproc_per_node=nproc,
        context_parallel_size=context_parallel_size,
        inference_pipeline=inference_pipeline,
        max_neighbors_per_encode=args.max_neighbors_per_encode,
        distributed_timeout_minutes=args.distributed_timeout_minutes,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
