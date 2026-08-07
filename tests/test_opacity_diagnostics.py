import torch

from model_eval.opacity_diagnostics import colorize_opacity_bands


def test_high_opacity_bands_are_distinct_and_never_white():
    opacity = torch.tensor([[0.0, 0.5, 0.90, 0.95, 0.98, 252 / 255, 253 / 255, 254 / 255, 1.0]])

    colorized = colorize_opacity_bands(opacity)

    assert colorized.shape == (3, 1, opacity.shape[1])
    high_colors = colorized[:, 0, 2:].T
    assert torch.unique(high_colors, dim=0).shape[0] == high_colors.shape[0]
    assert not torch.any(torch.all(high_colors == 1.0, dim=1))
    assert torch.all(colorized[:, 0, 0] == 0.0)
