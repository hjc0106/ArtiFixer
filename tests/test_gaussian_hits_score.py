import math
import sys
from pathlib import Path

import pytest
import torch

_WORLDACT_ROOT = Path(__file__).resolve().parents[1] / "worldact"
if str(_WORLDACT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORLDACT_ROOT))

from model_eval.gaussian_hits_diagnostics import colorize_hit_count
from worldact.rendering.rasterizer import effective_hit_count_from_weights, hits_from_alpha, visible_hit_count_from_pixel_ids


def test_hits_from_alpha_recovers_known_count():
    eps = 1e-3
    for n in (0, 1, 5, 50, 500):
        alpha = 1.0 - (1.0 - eps) ** n
        hits = hits_from_alpha(torch.tensor([alpha]), eps)
        assert math.isclose(float(hits[0]), n, rel_tol=1e-3, abs_tol=1e-3)


def test_hits_from_alpha_zero_alpha_is_zero_hits():
    hits = hits_from_alpha(torch.tensor([0.0]), 1e-3)
    assert float(hits[0]) == 0.0


def test_hits_from_alpha_clamps_saturated_alpha():
    hits = hits_from_alpha(torch.tensor([1.0, 0.9999999]), 1e-3)
    assert torch.isfinite(hits).all()
    assert bool((hits >= 0.0).all())


def test_hits_from_alpha_rejects_invalid_eps():
    with pytest.raises(ValueError):
        hits_from_alpha(torch.tensor([0.5]), 0.0)
    with pytest.raises(ValueError):
        hits_from_alpha(torch.tensor([0.5]), 1.0)


def test_colorize_hit_count_monotonic_and_bounded():
    vmax = 100.0
    hits = torch.tensor([[0.0, 10.0], [50.0, 100.0]])
    colorized = colorize_hit_count(hits, vmax)
    assert colorized.shape == (3, 2, 2)
    assert float(colorized.min()) >= 0.0 and float(colorized.max()) <= 1.0

    low_color = colorized[:, 0, 0]
    high_color = colorized[:, 1, 1]
    assert not torch.allclose(low_color, high_color)


def test_colorize_hit_count_clamps_values_above_vmax():
    vmax = 10.0
    hits = torch.tensor([[0.0, 1000.0]])
    colorized = colorize_hit_count(hits, vmax)
    assert float(colorized.min()) >= 0.0 and float(colorized.max()) <= 1.0


def test_colorize_hit_count_rejects_wrong_shape():
    with pytest.raises(ValueError):
        colorize_hit_count(torch.zeros(2, 2, 2), 10.0)

def test_visible_hit_count_from_pixel_ids_counts_contributors():
    pixel_ids = torch.tensor([0, 0, 1, 5, 5, 5], dtype=torch.int64)
    counts = visible_hit_count_from_pixel_ids(pixel_ids, height=2, width=3)
    assert counts.dtype == torch.int32
    assert torch.equal(counts, torch.tensor([[2, 1, 0], [0, 0, 3]], dtype=torch.int32))


def test_visible_hit_count_from_pixel_ids_handles_empty_input():
    counts = visible_hit_count_from_pixel_ids(torch.empty(0, dtype=torch.int64), height=2, width=2)
    assert torch.equal(counts, torch.zeros(2, 2, dtype=torch.int32))


def test_visible_hit_count_from_pixel_ids_validates_indices():
    with pytest.raises(ValueError):
        visible_hit_count_from_pixel_ids(torch.tensor([4]), height=2, width=2)
    with pytest.raises(ValueError):
        visible_hit_count_from_pixel_ids(torch.zeros(1, 1, dtype=torch.int64), height=2, width=2)


def test_effective_hit_count_from_weights_is_participation_ratio():
    pixel_ids = torch.tensor([0, 0, 1], dtype=torch.int64)
    weights = torch.tensor([0.5, 0.5, 1.0])
    effective = effective_hit_count_from_weights(pixel_ids, weights, height=1, width=2)
    assert torch.allclose(effective, torch.tensor([[2.0, 1.0]]), atol=1e-6)


def test_effective_hit_count_from_weights_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        effective_hit_count_from_weights(
            torch.tensor([0, 1]),
            torch.tensor([1.0]),
            height=1,
            width=2,
        )
