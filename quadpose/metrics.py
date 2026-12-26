"""Evaluation metrics of the paper."""

import numpy as np


def auc(errors: np.ndarray, max_threshold: float, steps: int = 301) -> float:
    """Area under the accuracy curve from 0 to max_threshold, in percent."""
    acc = np.array([(errors <= t).mean() for t in np.linspace(0, max_threshold, steps)])
    return float((acc[1:] + acc[:-1]).mean() * 50)


def keypoint_metrics(pred_2d: np.ndarray, gt_2d: np.ndarray, visible: np.ndarray) -> dict:
    """PCK and PCK AUC (0 to 30 px) over the keypoints inside the image. NaN predictions fail."""
    err = np.linalg.norm(pred_2d - gt_2d, axis=-1)[visible]
    err = np.where(np.isfinite(err), err, np.inf)
    return {
        'pck@2.5': float((err <= 2.5).mean() * 100),
        'pck@5': float((err <= 5).mean() * 100),
        'pck@10': float((err <= 10).mean() * 100),
        'pck_auc': auc(err, 30),
        'median_px': float(np.median(err)),
        'n_points': int(err.size),
    }


def add_error(pred_3d: np.ndarray, gt_3d: np.ndarray) -> np.ndarray:
    """ADD per frame: mean 3D distance over the 12 keypoints, in cm. Unsolved frames are inf."""
    err = np.linalg.norm(pred_3d - gt_3d, axis=-1).mean(-1) * 100
    return np.where(np.isfinite(err), err, np.inf)


def add_metrics(add_cm: np.ndarray) -> dict:
    """ADD@10 cm, ADD AUC (0 to 30 cm), and the median over all frames."""
    solved = np.isfinite(add_cm)
    return {
        'add@10cm': float((add_cm <= 10).mean() * 100),
        'add_auc': auc(add_cm, 30),
        'add_median_cm': float(np.median(add_cm)),
        'solved_%': float(solved.mean() * 100),
        'n_frames': int(add_cm.size),
    }


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    cos = (np.einsum('nij,nij->n', R_pred, R_gt) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))
