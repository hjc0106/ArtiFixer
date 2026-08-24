import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from model_training.pipeline.latent_masks import remap_repair_priority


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
            "build_output_composite_mask",
            "_to_cpu_float",
            "build_shared_latent_cell_spill",
            "build_high_precision_spill",
            "output_frames_complete",
            "output_mask_diagnostics_complete",
            "output_video_frames_complete",
        },
        {"remap_repair_priority": remap_repair_priority},
    )


def test_latent_mask_diagnostic_uses_causal_temporal_blocks():
    helpers = _load_functions(
        RUN_INFERENCE_PATH,
        {"_upsample_latent_mask"},
        {"F": torch.nn.functional, "math": __import__("math")},
    )
    latent = torch.arange(9, dtype=torch.float32).reshape(1, 1, 9, 1, 1) / 8.0

    expanded = helpers["_upsample_latent_mask"](
        latent,
        frames=32,
        height=1,
        width=1,
        temporal_scale=4,
    )

    expected_indices = [0] + [1 + (frame - 1) // 4 for frame in range(1, 32)]
    expected = torch.tensor(expected_indices, dtype=torch.float32) / 8.0
    assert torch.allclose(expanded[0, 0, :, 0, 0], expected)
    assert expanded[0, 0, 17, 0, 0] == latent[0, 0, 5, 0, 0]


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

    for kind in (
        "true_opacity",
        "true_opacity_bands",
        "edit_roi",
        "latent_condition",
        "latent_edit_roi",
        "latent_condition_actual",
        "latent_noise_fraction",
        "latent_hard_preserve_actual",
        "hard_preserve",
    ):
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

def test_local_refinement_requests_mask_diagnostic_and_composited_output():
    helpers = _output_helpers()
    args = SimpleNamespace(
        latent_preserve_mode="local_refinement",
        composite_outside_roi=True,
        save_latent_mask_diagnostics=True,
        hard_preserve_background=True,
    )
    kinds = helpers["requested_mask_diagnostic_kinds"](args)
    assert "input_edit_mask" in kinds
    assert "composite_roi" in kinds
    assert "hard_preserve" in kinds
    item = {"rgb_rendered": torch.zeros(1, 3, 4, 4)}
    assert "pred_composited" in helpers["requested_output_kinds"](item, args)


def test_repair_priority_requests_input_diagnostic_and_composited_output():
    helpers = _output_helpers()
    args = SimpleNamespace(
        latent_preserve_mode="repair_priority",
        composite_outside_roi=True,
        save_latent_mask_diagnostics=True,
        hard_preserve_background=True,
    )
    kinds = helpers["requested_mask_diagnostic_kinds"](args)
    assert "input_repair_priority" in kinds
    assert "composite_roi" in kinds
    assert kinds[-1] == "hard_preserve"
    item = {"rgb_rendered": torch.zeros(1, 3, 4, 4)}
    assert "pred_composited" in helpers["requested_output_kinds"](item, args)


def test_repair_priority_composite_preserves_zero_priority_inside_roi():
    helpers = _output_helpers()
    args = SimpleNamespace(latent_preserve_mode="repair_priority", repair_priority_strength=1.0)
    roi = torch.tensor([[[1.0, 1.0, 0.5, 0.0]]])
    priority = torch.tensor([[[0.0, 0.35, 0.85, 1.0]]])

    mask = helpers["build_output_composite_mask"](args, roi, priority)

    assert torch.allclose(mask, torch.tensor([[[0.0, 0.8, 0.5, 0.0]]]))


def test_train_aligned_requests_v4_diagnostics_and_uses_priority_composite():
    helpers = _output_helpers()
    args = SimpleNamespace(
        latent_preserve_mode="texture_disorder_train_aligned",
        composite_outside_roi=True,
        save_latent_mask_diagnostics=True,
        hard_preserve_background=True,
        repair_priority_strength=1.0,
    )
    kinds = helpers["requested_mask_diagnostic_kinds"](args)
    assert kinds == (
        "true_opacity",
        "training_expected_noise",
        "texture_disorder",
        "input_region_missing",
        "disorder_noise_extra",
        "latent_noise_fraction",
        "noise_distribution_shift",
        "disorder_support_fraction",
        "disorder_support_gate",
        "effective_disorder",
        "disorder_noise_before_gate",
        "disorder_noise_after_gate",
        "high_precision_spill",
        "high_opacity_high_precision_spill",
        "latent_editable_support",
        "high_precision_fraction",
        "low_precision_fraction",
        "missing_fraction",
        "low_precision_purity",
        "high_precision_dominance",
        "spill_cap_map",
        "extra_noise_before_spill_gate",
        "extra_noise_after_spill_gate",
        "suppressed_spill",
        "latent_cell_class",
        "region_missing",
        "region_low",
        "region_high_core",
        "region_transition",
        "hard_preserve",
        "latent_hard_preserve_actual",
        "composite_roi",
        "shared_latent_cell_spill",
    )
    item = {"rgb_rendered": torch.zeros(1, 3, 4, 4)}
    assert "pred_composited" in helpers["requested_output_kinds"](item, args)
    roi = torch.tensor([[[1.0, 1.0, 0.5, 0.0]]])
    priority = torch.tensor([[[0.0, 0.35, 0.85, 1.0]]])
    mask = helpers["build_output_composite_mask"](args, roi, priority)
    assert torch.allclose(mask, torch.tensor([[[0.0, 0.8, 0.5, 0.0]]]))
    exact = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    masked = helpers["build_output_composite_mask"](args, roi, priority, exact)
    assert torch.allclose(masked, torch.tensor([[[0.0, 0.0, 0.5, 0.0]]]))
    pred = torch.ones(1, 3, 1, 4)
    rendered = torch.full_like(pred, 0.25)
    composited = pred * mask[:, None] + rendered * (1.0 - mask[:, None])
    assert torch.all(composited[..., 0] == rendered[..., 0])


def test_shared_latent_cell_spill_aligns_cpu_and_cuda_inputs():
    helpers = _output_helpers()
    opacity = torch.tensor([[[1.0, 1.0, 0.2]]])
    disorder = torch.tensor([[[0.0, 0.8, 0.0]]])
    cells = torch.tensor([[[1.0, 1.0, 0.0]]])
    roi = torch.tensor([[[1.0, 1.0, 1.0]]])

    spill = helpers["build_shared_latent_cell_spill"](
        opacity,
        disorder,
        cells,
        roi,
        solid_opacity=0.5,
        preserve_threshold=0.02,
    )
    assert spill.device.type == "cpu"
    assert torch.equal(spill, torch.tensor([[[1.0, 0.0, 0.0]]]))

    mixed = helpers["build_shared_latent_cell_spill"](
        opacity.cpu(),
        disorder.cpu(),
        cells,
        roi.cpu(),
        solid_opacity=0.5,
        preserve_threshold=0.02,
    )
    assert mixed.device.type == "cpu"
    assert torch.equal(mixed, spill)


def test_high_precision_spill_uses_actual_shift_and_editable_fraction():
    helpers = _output_helpers()
    opacity = torch.tensor([[[0.9, 0.9, 0.4]]])
    disorder = torch.tensor([[[0.0, 0.03, 0.0]]])
    shift = torch.tensor([[[0.10, 0.20, 0.30]]])
    roi = torch.ones_like(opacity)
    hard_preserve = torch.tensor([[[0.25, 0.0, 0.0]]])

    spill = helpers["build_high_precision_spill"](
        opacity,
        disorder,
        shift,
        roi,
        hard_preserve,
        solid_opacity=0.5,
        preserve_threshold=0.02,
    )

    assert torch.allclose(spill, torch.tensor([[[0.075, 0.0, 0.0]]]))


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
    local_args = parser.parse_args(
        [
            "--save_dir",
            "/tmp/out",
            "--latent_preserve_mode",
            "local_refinement",
            "--local_refinement_mask_dir",
            "/tmp/local_masks",
        ]
    )
    assert local_args.local_refinement_mask_dir == Path("/tmp/local_masks")
    assert local_args.local_refinement_edit_strength == 0.15
    assert local_args.local_refinement_preserve_threshold == 0.15
    assert local_args.local_refinement_composite_strength == 0.25
    priority_args = parser.parse_args(
        [
            "--save_dir",
            "/tmp/out",
            "--latent_preserve_mode",
            "repair_priority",
            "--repair_priority_dir",
            "/tmp/priorities",
        ]
    )
    assert priority_args.latent_preserve_mode == "repair_priority"
    assert priority_args.repair_priority_dir == Path("/tmp/priorities")
    assert priority_args.repair_priority_strength == 1.0
    assert priority_args.repair_priority_preserve_threshold == 0.01
    assert priority_args.repair_priority_low_reference == 0.35
    assert priority_args.repair_priority_missing_reference == 0.85
    assert priority_args.repair_priority_latent_low_strength == 0.65
    assert priority_args.repair_priority_latent_missing_strength == 0.90
    assert priority_args.repair_priority_composite_low_strength == 0.80
    assert priority_args.repair_priority_composite_missing_strength == 1.0
    assert "--repair_priority_dir" in script
    train_aligned_args = parser.parse_args(
        [
            "--save_dir",
            "/tmp/out",
            "--latent_preserve_mode",
            "texture_disorder_train_aligned",
            "--texture_disorder_dir",
            "/tmp/low_precision",
            "--region_missing_dir",
            "/tmp/missing",
            "--repair_priority_dir",
            "/tmp/priorities",
        ]
    )
    assert train_aligned_args.latent_preserve_mode == "texture_disorder_train_aligned"
    assert train_aligned_args.texture_disorder_dir == Path("/tmp/low_precision")
    assert train_aligned_args.region_missing_dir == Path("/tmp/missing")
    assert train_aligned_args.disorder_extra_noise_scale == 0.15
    assert train_aligned_args.disorder_extra_noise_cap == 0.15
    assert train_aligned_args.disorder_preserve_threshold == 0.02
    assert train_aligned_args.disorder_solid_opacity == 0.5
    assert train_aligned_args.disorder_support_threshold == 0.10
    assert train_aligned_args.disorder_support_gate_start == 0.10
    assert train_aligned_args.disorder_support_gate_full == 0.35
    assert train_aligned_args.disorder_gamma == 1.5
    assert train_aligned_args.disorder_gate_hard_preserve is False
    assert train_aligned_args.disorder_spill_cap == 0.03
    assert train_aligned_args.disorder_soft_preserve == 0.0
    assert train_aligned_args.disorder_high_precision_opacity == 0.8
    assert train_aligned_args.roi_zoom is False
    assert train_aligned_args.roi_zoom_context_scale == 1.15
    assert train_aligned_args.disorder_high_core_erode == 4
    assert train_aligned_args.disorder_transition_ring == 8
    assert train_aligned_args.disorder_core_preserve_schedule == ()
    assert train_aligned_args.disorder_ring_preserve_schedule == ()
    zoom_args = parser.parse_args(
        [
            "--save_dir",
            "/tmp/out",
            "--latent_preserve_mode",
            "texture_disorder_train_aligned",
            "--texture_disorder_dir",
            "/tmp/low_precision",
            "--region_missing_dir",
            "/tmp/missing",
            "--repair_priority_dir",
            "/tmp/priorities",
            "--roi_zoom",
            "--disorder_core_preserve_schedule",
            "0,0,0.5,1",
            "--disorder_ring_preserve_schedule",
            "0,0.15,0.4,0.7",
        ]
    )
    assert zoom_args.roi_zoom is True
    assert zoom_args.disorder_core_preserve_schedule == (0.0, 0.0, 0.5, 1.0)
    assert zoom_args.disorder_ring_preserve_schedule == (0.0, 0.15, 0.4, 0.7)
    assert train_aligned_args.inference_seed == 0
    assert train_aligned_args.repair_priority_composite_low_strength == 0.80
    assert "--texture_disorder_dir" in script
    assert "--region_missing_dir" in script
    assert "REGION_MISSING_DIR" in script
    assert "texture_disorder_train_aligned" in script
    assert "DISORDER_EXTRA_NOISE_SCALE" in script
    assert "DISORDER_SUPPORT_THRESHOLD" in script
    assert "DISORDER_SUPPORT_GATE_START" in script
    assert "DISORDER_SUPPORT_GATE_FULL" in script
    assert "DISORDER_GAMMA" in script
    assert "DISORDER_GATE_HARD_PRESERVE" in script
    assert "DISORDER_SPILL_CAP" in script
    assert "DISORDER_SOFT_PRESERVE" in script
    assert "ROI_ZOOM" in script
    assert "DISORDER_CORE_PRESERVE_SCHEDULE" in script
    assert "INFERENCE_SEED" in script
    assert "--inference_seed ${INFERENCE_SEED}" in script
    assert "--no-disorder_gate_hard_preserve" in script
    assert "LATENT_PRESERVE_MODE=${LATENT_PRESERVE_MODE:-opacity}" in script


def test_transformer_keeps_true_opacity_and_both_pipelines_clamp():
    bidirectional = PIPELINE_PATH.read_text()
    kv_cache = KV_PIPELINE_PATH.read_text()
    assert "opacity=rendered_opacity" in bidirectional
    assert "opacity=chunk_opacity" in kv_cache
    assert "opacity=latent_condition_mask" not in bidirectional + kv_cache
    assert "opacity=texture_disorder" not in bidirectional + kv_cache
    assert "opacity=train_aligned_roi" not in bidirectional + kv_cache
    assert bidirectional.count("self.apply_step_preserve(") >= 1
    # KV-cache clamps after scheduler.step, after add_noise, and on the final step.
    assert kv_cache.count("self.apply_step_preserve(") >= 3
    add_noise = kv_cache.index("latents = self.scheduler.add_noise(")
    assert "self.apply_step_preserve(" in kv_cache[add_noise:]


def test_inference_item_seed_is_stable_per_scene():
    helpers = _load_functions(
        RUN_INFERENCE_PATH,
        {"inference_item_seed"},
        {"hashlib": hashlib},
    )
    seed_fn = helpers["inference_item_seed"]
    assert seed_fn(0, "tan_tank_24_front_views") == seed_fn(0, "tan_tank_24_front_views")
    assert seed_fn(0, "scene_a") != seed_fn(0, "scene_b")
    assert seed_fn(0, "scene_a") != seed_fn(1, "scene_a")
