#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write an authored ArtiFixer text condition as a valid caption HDF5 file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-path", type=Path, required=True, help="Output caption.h5 path")
    parser.add_argument("--caption", required=True, help="Exact English prompt to encode")
    parser.add_argument(
        "--text-encoder-model-id",
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        help="Local path or Hugging Face ID for the Wan text encoder used by inference",
    )
    parser.add_argument("--text-encoder-max-sequence-length", type=int, default=512)
    parser.add_argument("--replace", action="store_true", help="Replace an existing caption HDF5")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from data_processing.captioning.generate_captions import write_caption_embedding_hdf5
    if args.output_path.exists() and not args.replace:
        raise SystemExit(f"Refusing to overwrite {args.output_path}; pass --replace after checking the target.")
    result = write_caption_embedding_hdf5(
        args.output_path,
        args.caption,
        text_encoder_model_id=args.text_encoder_model_id,
        text_encoder_max_sequence_length=args.text_encoder_max_sequence_length,
    )
    print(json.dumps({"output_path": str(args.output_path), **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
