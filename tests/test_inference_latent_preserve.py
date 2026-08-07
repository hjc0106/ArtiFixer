import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_INFERENCE_PATH = REPO_ROOT / "model_eval" / "run_inference.py"
PIPELINE_PATH = REPO_ROOT / "model_training" / "pipeline" / "pipeline.py"
KV_PIPELINE_PATH = REPO_ROOT / "model_training" / "pipeline" / "kv_cache_pipeline.py"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_artifixer_front_views_pipeline.sh"


def _load_functions(path: Path, names: set[str], extra_globals: dict | None = None) -> dict:
    tree = ast.parse(path.read_text())
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names
    ]
    found = {node.name for node in selected}
    assert found == names, f"missing functions in {path}: {names - found}"
    namespace = {"argparse": argparse, "Path": Path, "torch": torch}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _output_helpers() -> dict:
    return _load_functions(
        RUN_INFERENCE_PATH,
        {
            "_to_list",
            "_valid_mask_list",
            "_values_for_valid_frames",
            "_eval_frame_metadata",
            "output_frame_name",
            "expected_output_frame_names",
            "expected_video_frame_names",
            "output_kinds",
            "requested_output_kinds",
            "requested_mask_diagnostic_kinds",
            "output_frames_complete",
            "output_mask_diagnostics_complete",
            "output_video_frames_complete",
        },
    )


def test_optional_outputs_participate_in_completion_check(tmp_path):
    helpers = _output_helpers()
    item = {
        "rgb_rendered": torch.zeros(2, 3, 4, 4),
        "frame_indices": torch.tensor([101, 202]),
        "gt_index": torch.tensor([7, -1]),
    }
    args = SimpleNamespace(
        latent_preserve_mode="object_roi",
        composite_outside_roi=True,
        save_latent_mask_diagnostics=True,
        hard_preserve_background=True,
    )
    scene_dir = tmp_path / "scene"
    frames_dir = scene_dir / "frames" / "batch_0000"
    for kind in ("pred", "rendered"):
        (frames_dir / kind).mkdir(parents=True, exist_ok=True)
        (frames_dir / kind / "00007.png").touch()

    assert not helpers["output_frames_complete"](scene_dir, item, args)
    (frames_dir / "pred_composited").mkdir()
    (frames_dir / "pred_composited" / "00007.png").touch()
    assert helpers["output_frames_complete"](scene_dir, item, args)
    assert not helpers["output_mask_diagnostics_complete"](scene_dir, item, args)

    for kind in ("true_opacity", "true_opacity_bands", "edit_roi", "latent_condition", "hard_preserve"):
        path = scene_dir / "mask_diagnostics" / kind
        path.mkdir(parents=True, exist_ok=True)
        path.joinpath("00007.png").touch()
    assert helpers["output_mask_diagnostics_complete"](scene_dir, item, args)



def test_region_mask_requests_input_mask_diagnostic_and_composited_output():
    helpers = _output_helpers()
    args = SimpleNamespace(
        latent_preserve_mode="region_mask",
        composite_outside_roi=True,
        save_latent_mask_diagnostics=True,
        hard_preserve_background=True,
    )
    kinds = helpers["requested_mask_diagnostic_kinds"](args)
    assert "input_edit_mask" in kinds
    assert kinds[-1] == "hard_preserve"
    item = {"rgb_rendered": torch.zeros(1, 3, 4, 4)}
    assert "pred_composited" in helpers["requested_output_kinds"](item, args)

def test_output_filename_is_shared_and_skips_negative_indices():
    helpers = _output_helpers()
    assert helpers["output_frame_name"](7) == "00007.png"
    assert helpers["output_frame_name"](-1) is None
    item = {
        "rgb_rendered": torch.zeros(2, 3, 4, 4),
        "gt_index": torch.tensor([7, -1]),
    }
    assert helpers["expected_output_frame_names"](item) == ["00007.png"]


def test_hard_preserve_negative_cli_matches_shell_script():
    namespace = _load_functions(
        RUN_INFERENCE_PATH,
        {"add_inference_args"},
        {"add_checkpoint_args": lambda parser: None},
    )
    parser = argparse.ArgumentParser()
    namespace["add_inference_args"](parser)
    default_args = parser.parse_args(["--save_dir", "/tmp/out"])
    assert default_args.latent_preserve_mode == "opacity"
    assert default_args.region_mask_dir is None
    args = parser.parse_args(["--save_dir", "/tmp/out", "--no-hard_preserve_background"])
    assert args.hard_preserve_background is False
    script = SCRIPT_PATH.read_text()
    assert "--no-hard_preserve_background" in script
    assert "--no-hard-preserve-background" not in script
    region_args = parser.parse_args(
        ["--save_dir", "/tmp/out", "--latent_preserve_mode", "region_mask", "--region_mask_dir", "/tmp/masks"]
    )
    assert region_args.latent_preserve_mode == "region_mask"
    assert region_args.region_mask_dir == Path("/tmp/masks")
    assert region_args.region_mask_edit_strength == 1.0
    assert "--region_mask_dir" in script


def test_transformer_keeps_true_opacity_and_both_pipelines_clamp():
    bidirectional = PIPELINE_PATH.read_text()
    kv_cache = KV_PIPELINE_PATH.read_text()
    assert "opacity=rendered_opacity" in bidirectional
    assert "opacity=chunk_opacity" in kv_cache
    assert "opacity=latent_condition_mask" not in bidirectional + kv_cache
    assert bidirectional.count("self.apply_hard_preserve(") >= 1
    # KV-cache clamps after scheduler.step, after add_noise, and on the final step.
    assert kv_cache.count("self.apply_hard_preserve(") >= 3
    add_noise = kv_cache.index("latents = self.scheduler.add_noise(")
    assert "self.apply_hard_preserve(" in kv_cache[add_noise:]
