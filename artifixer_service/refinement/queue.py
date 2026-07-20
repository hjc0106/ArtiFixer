# SPDX-License-Identifier: Apache-2.0
"""Serialized in-process Job queue (MVP). Optional Redis/RQ later."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class JobQueue:
    def enqueue(self, func: Callable[..., Any], *args, **kwargs) -> None:
        raise NotImplementedError


class InMemoryQueue(JobQueue):
    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def enqueue(self, func: Callable[..., Any], *args, **kwargs) -> None:
        self._executor.submit(func, *args, **kwargs)


def build_queue() -> JobQueue:
    workers = int(os.environ.get("ARTIFIXER_QUEUE_WORKERS", "1"))
    return InMemoryQueue(max_workers=workers)
