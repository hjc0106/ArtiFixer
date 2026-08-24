import torch

from model_training.pipeline.texture_detail import (
    compute_local_detail_energy,
    compute_texture_detail_score,
    normalize_detail_score,
)


def _checkerboard(size: int) -> torch.Tensor:
    rows = torch.arange(size).view(size, 1)
    cols = torch.arange(size).view(1, size)
    return ((rows + cols) % 2).float()


def test_local_detail_energy_is_higher_for_high_frequency_regions():
    flat = torch.full((8, 8), 0.5)
    noisy = _checkerboard(8)
    rgb = torch.zeros(2, 3, 8, 8)
    rgb[0] = flat.unsqueeze(0).expand(3, -1, -1)
    rgb[1] = noisy.unsqueeze(0).expand(3, -1, -1)

    energy = compute_local_detail_energy(rgb, local_window=1)
    assert energy.shape == (2, 8, 8)
    assert float(energy[0].mean()) == 0.0
    assert float(energy[1].mean()) > float(energy[0].mean())


def test_normalize_detail_score_range_and_roi_fallback():
    energy = torch.rand(1, 6, 6)
    score_no_roi = normalize_detail_score(energy)
    assert score_no_roi.shape == energy.shape
    assert float(score_no_roi.min()) >= 0.0 and float(score_no_roi.max()) <= 1.0

    empty_roi = torch.zeros_like(energy)
    score_empty_roi = normalize_detail_score(energy, roi=empty_roi)
    assert torch.allclose(score_empty_roi, score_no_roi)


def test_normalize_detail_score_rejects_mismatched_roi_shape():
    energy = torch.rand(1, 6, 6)
    roi = torch.ones(1, 4, 4)
    try:
        normalize_detail_score(energy, roi=roi)
    except ValueError:
        return
    raise AssertionError("expected ValueError for mismatched roi shape")


def test_texture_detail_score_scores_blurry_region_lower_than_sharp_region():
    size = 32
    rgb = torch.zeros(1, 3, size, size)
    # Left half: flat/blurry. Right half: high-frequency/sharp.
    rgb[:, :, :, size // 2 :] = _checkerboard(size)[:, size // 2 :]
    roi = torch.ones(1, size, size)

    score = compute_texture_detail_score(rgb, roi=roi, local_window=3)
    assert score.shape == (1, size, size)
    assert float(score.min()) >= 0.0 and float(score.max()) <= 1.0

    blurry_score = score[:, :, : size // 2].mean()
    sharp_score = score[:, :, size // 2 :].mean()
    assert float(sharp_score) > float(blurry_score)
