# SPDX-License-Identifier: Apache-2.0
"""Shared pipeline exceptions."""

from __future__ import annotations


class PipelineError(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
