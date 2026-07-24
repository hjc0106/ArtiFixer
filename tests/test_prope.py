import torch

from model_training.net.prope import PropeDotProductAttention, _apply_block_diagonal, apply_prope_transform


def test_apply_block_diagonal_chunks_heads_during_inference():
    observed_head_counts = []

    def scale(block: torch.Tensor) -> torch.Tensor:
        observed_head_counts.append(block.shape[1])
        return block * 2

    def shift(block: torch.Tensor) -> torch.Tensor:
        observed_head_counts.append(block.shape[1])
        return block + 3

    features = torch.randn(2, 17, 5, 8)
    with torch.no_grad():
        actual = _apply_block_diagonal(features, [(scale, 4), (shift, 4)])

    expected = torch.cat((features[..., :4] * 2, features[..., 4:] + 3), dim=-1)
    torch.testing.assert_close(actual, expected)
    assert max(observed_head_counts) <= 1


def test_apply_block_diagonal_preserves_training_autograd_path():
    observed_head_counts = []

    def square(block: torch.Tensor) -> torch.Tensor:
        observed_head_counts.append(block.shape[1])
        return block.square()

    features = torch.randn(1, 17, 3, 8, requires_grad=True)
    actual = _apply_block_diagonal(features, [(square, 8)])
    actual.sum().backward()

    torch.testing.assert_close(actual, features.square())
    torch.testing.assert_close(features.grad, 2 * features.detach())
    assert observed_head_counts == [17]


def test_real_prope_transforms_match_chunked_inference():
    attention = PropeDotProductAttention(head_dim=8)
    attention.update_coeffs(patches_x=2, patches_y=2, device="cpu")

    viewmats = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1)
    viewmats[:, 1, 0, 3] = 0.25
    intrinsics = torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1)
    attention._precompute_and_cache_apply_fns(viewmats, intrinsics)

    features = torch.randn(1, 17, 8, 8, dtype=torch.bfloat16)
    expected = (
        attention._apply_to_q(features.float()).to(features.dtype),
        attention._apply_to_kv(features.float()).to(features.dtype),
        attention._apply_to_o(features.float()).to(features.dtype),
    )
    with torch.no_grad():
        actual = (
            apply_prope_transform(features, attention._apply_to_q),
            apply_prope_transform(features, attention._apply_to_kv),
            apply_prope_transform(features, attention._apply_to_o),
        )

    for chunked, unchunked in zip(actual, expected):
        torch.testing.assert_close(chunked, unchunked)
