# SPDX-License-Identifier: Apache-2.0
"""Unified ArtiFixer HTTP service: legacy inference + WorldAct refinement Jobs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from artifixer_service.refinement.routes import router as refinement_router
from artifixer_service.server import build_parser as build_inference_parser
from artifixer_service.server import create_app as create_inference_app


def create_unified_app(
    *,
    checkpoint: Path,
    save_dir: Path,
    model_id: str,
    attention_backend: str | None = None,
    api_key: str | None = None,
    nproc_per_node: int = 1,
    context_parallel_size: int = 1,
    inference_pipeline: str = "kv_cache",
    max_neighbors_per_encode: int | None = None,
    distributed_timeout_minutes: int = 60,
) -> FastAPI:
    # Publish service config for official refinement workers (subprocess inference / AF3D).
    os.environ["ARTIFIXER_CHECKPOINT"] = str(Path(checkpoint).resolve())
    os.environ["ARTIFIXER_MODEL_ID"] = model_id
    os.environ["ARTIFIXER_NPROC_PER_NODE"] = str(nproc_per_node)
    os.environ["ARTIFIXER_CONTEXT_PARALLEL_SIZE"] = str(context_parallel_size)
    os.environ["ARTIFIXER_INFERENCE_PIPELINE"] = inference_pipeline
    os.environ["ARTIFIXER_DISTRIBUTED_TIMEOUT_MINUTES"] = str(distributed_timeout_minutes)
    if attention_backend:
        os.environ["ARTIFIXER_ATTENTION_BACKEND"] = attention_backend
    if max_neighbors_per_encode is not None:
        os.environ["ARTIFIXER_MAX_NEIGHBORS_PER_ENCODE"] = str(max_neighbors_per_encode)

    # Reuse the existing inference FastAPI app as the base so /v1/inference stays intact.
    app = create_inference_app(
        checkpoint=checkpoint,
        save_dir=save_dir,
        model_id=model_id,
        attention_backend=attention_backend,
        api_key=api_key,
        nproc_per_node=nproc_per_node,
        context_parallel_size=context_parallel_size,
        inference_pipeline=inference_pipeline,
        max_neighbors_per_encode=max_neighbors_per_encode,
        distributed_timeout_minutes=distributed_timeout_minutes,
    )
    app.title = "ArtiFixer Service"
    app.include_router(refinement_router)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = build_inference_parser()
    parser.description = "Serve ArtiFixer inference + WorldAct refinement Jobs"
    return parser


def main() -> None:
    args = build_parser().parse_args()
    nproc = args.nproc_per_node
    context_parallel_size = args.context_parallel_size or nproc
    inference_pipeline = args.inference_pipeline or ("bidirectional" if nproc > 1 else "kv_cache")
    app = create_unified_app(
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
