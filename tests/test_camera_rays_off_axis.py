import numpy as np
import torch

from model_training.data.utils import _opencv_pinhole_camera_rays
from threedgrut.datasets.camera_models import (
    OpenCVPinholeCameraModelParameters,
    ShutterType,
)


def _ray_kwargs(principal_point: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "principal_point": principal_point,
        "focal_length": torch.tensor([80.0, 70.0]),
        "radial_coeffs": torch.tensor([0.01, -0.002, 0.0, 0.0, 0.0, 0.0]),
        "tangential_coeffs": torch.tensor([0.001, -0.001]),
        "thin_prism_coeffs": torch.zeros(4),
    }


def test_opencv_unprojection_matches_3dgrut_for_in_frame_principal_point():
    image_points = torch.tensor(
        [[0.5, 0.5], [12.5, 23.5], [63.5, 47.5]],
        dtype=torch.float32,
    )
    kwargs = _ray_kwargs(torch.tensor([32.0, 24.0]))
    params = OpenCVPinholeCameraModelParameters(
        resolution=np.array([64, 48], dtype=np.int64),
        shutter_type=ShutterType.GLOBAL,
        principal_point=kwargs["principal_point"].numpy(),
        focal_length=kwargs["focal_length"].numpy(),
        radial_coeffs=kwargs["radial_coeffs"].numpy(),
        tangential_coeffs=kwargs["tangential_coeffs"].numpy(),
        thin_prism_coeffs=kwargs["thin_prism_coeffs"].numpy(),
    )

    expected = params._image_points_to_camera_rays_impl(image_points)
    actual = _opencv_pinhole_camera_rays(image_points, **kwargs)

    torch.testing.assert_close(actual, expected)


def test_opencv_unprojection_accepts_off_axis_principal_point():
    image_points = torch.tensor(
        [[0.5, 0.5], [63.5, 47.5]],
        dtype=torch.float32,
    )
    principal_point = torch.tensor([-20.0, 24.0])
    focal_length = torch.tensor([80.0, 70.0])
    actual = _opencv_pinhole_camera_rays(
        image_points,
        principal_point=principal_point,
        focal_length=focal_length,
        radial_coeffs=torch.zeros(6),
        tangential_coeffs=torch.zeros(2),
        thin_prism_coeffs=torch.zeros(4),
    )
    normalized_xy = (image_points - principal_point) / focal_length
    expected = torch.cat(
        (normalized_xy, torch.ones_like(normalized_xy[:, :1])),
        dim=1,
    )
    expected = expected / torch.linalg.norm(expected, dim=1, keepdim=True)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


def test_opencv_unprojection_rejects_invalid_focal_length():
    with np.testing.assert_raises_regex(ValueError, "focal_length must be positive"):
        _opencv_pinhole_camera_rays(
            torch.tensor([[0.5, 0.5]]),
            principal_point=torch.tensor([-20.0, 24.0]),
            focal_length=torch.tensor([0.0, 70.0]),
            radial_coeffs=torch.zeros(6),
            tangential_coeffs=torch.zeros(2),
            thin_prism_coeffs=torch.zeros(4),
        )
