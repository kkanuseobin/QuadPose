"""Position fitting: the last step of the Go2 model, without any learned or tuned value."""

import numpy as np


def fit_position(points_cam: np.ndarray, translation: np.ndarray, uv: np.ndarray, K: np.ndarray):
    """
    Move the predicted robot so that its projection agrees with the 2D keypoints.

    The base rotation and the joint angles stay fixed. Only the three position values
    are solved, by linear least squares over the 12 viewing rays.

    Args:
        points_cam: (N, 12, 3) predicted 3D keypoints in the camera frame
        translation: (N, 3) predicted base position in the camera frame
        uv: (N, 12, 2) predicted 2D keypoints in undistorted pixels
        K: (N, 3, 3) intrinsics of the camera that `uv` belongs to

    Returns the moved points and base position. If a point would end up behind the
    camera, the prediction of that frame is kept.
    """
    X = np.asarray(points_cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    rays = (uv - K[:, None, [0, 1], [2, 2]]) / K[:, None, [0, 1], [0, 1]]

    # x + dx = ray_x * (z + dz) and y + dy = ray_y * (z + dz) for every keypoint
    A = np.zeros((len(X), 24, 3))
    A[:, :12, 0] = 1
    A[:, 12:, 1] = 1
    A[:, :12, 2] = -rays[..., 0]
    A[:, 12:, 2] = -rays[..., 1]
    b = np.concatenate([rays[..., 0] * X[..., 2] - X[..., 0],
                        rays[..., 1] * X[..., 2] - X[..., 1]], axis=1)
    At = A.transpose(0, 2, 1)
    shift = np.linalg.solve(At @ A, At @ b[..., None])[..., 0]
    shift[(X[..., 2] + shift[:, 2:]).min(axis=1) <= 0.1] = 0
    return X + shift[:, None], translation + shift
