"""Mapping of 2D keypoints between cameras with different intrinsics."""

import numpy as np

# Camera of the synthetic Go2 training set (1280 x 720).
K_TRAIN = np.array([[1108.512451, 0.0, 640.0],
                    [0.0, 1108.512451, 360.0],
                    [0.0, 0.0, 1.0]])


def map_to_training_camera(uv: np.ndarray, K: np.ndarray, K_train: np.ndarray = K_TRAIN) -> np.ndarray:
    """
    Move pixels of a camera K to the pixels the training camera would see.

    Stage 3 was trained with one focal length. Its inputs contain the size of the
    robot in pixels, so a camera with another focal length must be mapped first.
    The 3D pose does not change, because the viewing rays stay the same.

    Args:
        uv: (..., 2) undistorted pixels
        K: (3, 3), or (N, 3, 3) for uv of shape (N, P, 2)
    """
    K = np.asarray(K, dtype=np.float64)
    f, c = K[..., [0, 1], [0, 1]], K[..., [0, 1], [2, 2]]
    if K.ndim == 3:
        f, c = f[:, None], c[:, None]
    return (uv - c) / f * K_train[[0, 1], [0, 1]] + K_train[[0, 1], [2, 2]]
