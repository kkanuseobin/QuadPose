"""
Evaluate QuadPose on Go2 video, from the box crop to the metric 3D pose.

Synthetic test split:
    python test/eval_go2.py --data_root ./data/go2_syn \
        --split_file ./configs/go2_full_splits.json --weights ./weights/go2

Real Go2 (the camera differs from the training camera, so map its intrinsics):
    python test/eval_go2.py --data_root ./data/go2_real --weights ./weights/go2 --map_intrinsics

Boxes come from the ground-truth keypoints. Every frame is evaluated. Rows of the output:
    QuadPose              2D keypoints and joint angles predicted, with the position fitting
    Without fitting       the same, directly from Stage 3 (--no_position_fit reports only this)
    QuadPose + GT joints  PnP between the predicted 2D keypoints and the 3D keypoints given by
                          the ground-truth joint angles (needs opencv-python)
    GT 2D input           ground-truth 2D keypoints as the input of Stage 3
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from quadpose.camera import K_TRAIN, map_to_training_camera
from quadpose.dataset_go2 import Go2SynDataset2DPred, load_splits, split_indices
from quadpose.fitting import fit_position
from quadpose.metrics import add_error, add_metrics, keypoint_metrics, rotation_error_deg
from quadpose.network_04 import load_keypoint_detector
from quadpose.network_pose_07_go2 import load_pose_estimator
from quadpose.temporal_go2 import centered_windows

GT_KEYS = ('intrinsic_matrix', 'keypoints_3d_cam', 'keypoints_2d', 'keypoints_visible',
           'translation_cam', 'rotation_cam', 'joint_angles', 'image_size')
POSE_KEYS = ('keypoints_3d_cam', 'body_translation', 'body_rotation', 'joint_angles')


def parse_args():
    p = argparse.ArgumentParser(description='Go2 evaluation')
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--weights', type=str, default='./weights/go2',
                   help='folder with stage1_keypoint.pth and stage3_pose.pth')
    p.add_argument('--split_file', type=str, default=None,
                   help='evaluate one split of this file (default: all frames of data_root)')
    p.add_argument('--split', type=str, default='test')
    p.add_argument('--map_intrinsics', action='store_true',
                   help='map the 2D keypoints to the training camera before Stage 3')
    p.add_argument('--no_position_fit', action='store_true',
                   help='report the output of Stage 3 without the position fitting')
    p.add_argument('--output_dir', type=str, default='./outputs/eval_go2')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', type=str, default='cuda')
    return p.parse_args()


# ============================================================================
# Stages
# ============================================================================

@torch.no_grad()
def predict_keypoints(model, dataset, indices, args, device):
    """Stage 1 on every frame. Returns (N, 12, 2) image pixels and the ground truth."""
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        num_workers=args.num_workers)
    pred, gt = [], {k: [] for k in GT_KEYS}
    for batch in tqdm(loader, desc='Stage 1', mininterval=2):
        coords = model.get_coordinates(*model(batch['image_bbox'].to(device))).cpu()
        size, corner = batch['bbox_size'][:, None], batch['bbox'][:, None, :2]
        pred.append((coords * size / float(model.heatmap_size) + corner).numpy())
        for k in GT_KEYS:
            gt[k].append(batch[k].numpy())
    return np.concatenate(pred), {k: np.concatenate(v) for k, v in gt.items()}


@torch.no_grad()
def estimate_pose(model, dataset, uv, K, image_size, windows, map_intrinsics, device,
                  batch_size=256):
    """Stages 2 and 3 on one window per frame. `uv` holds the 2D keypoints of all frames."""
    if map_intrinsics:
        uv, K = map_to_training_camera(uv, K), np.repeat(K_TRAIN[None], len(K), 0)
    uv, K = uv.astype(np.float32), K.astype(np.float32)

    # The box is computed again from the keypoints that Stage 3 receives.
    boxes = np.stack([dataset.compute_bbox(p, int(w), int(h)) for p, (w, h) in zip(uv, image_size)])
    uv_bbox, size = uv - boxes[:, None, :2], boxes[:, 2:] - boxes[:, :2]

    out = {k: [] for k in POSE_KEYS}
    center = windows.shape[1] // 2
    for i in range(0, len(windows), batch_size):
        w = windows[i:i + batch_size]
        pred = model(*(torch.from_numpy(x).to(device)
                       for x in (uv[w], K[w[:, center]], uv_bbox[w], size[w])))
        for k in POSE_KEYS:
            out[k].append(pred[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def solve_pnp(uv, points_base, K):
    """3D keypoints in the camera frame from 2D keypoints and known joint angles. NaN if unsolved."""
    import cv2
    out = np.full(points_base.shape, np.nan)
    for i in range(len(uv)):
        obj = points_base[i].reshape(-1, 1, 3).astype(np.float64)
        img = uv[i].reshape(-1, 1, 2).astype(np.float64)
        cam = K[i].astype(np.float64)
        try:
            ok, r, t = cv2.solvePnP(obj, img, cam, None, flags=cv2.SOLVEPNP_EPNP)
            if ok:
                ok, r, t = cv2.solvePnP(obj, img, cam, None, r, t, True,
                                        flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            continue
        points = obj[:, 0] @ cv2.Rodrigues(r)[0].T + t[:, 0] if ok else None
        if ok and points[:, 2].min() > 0:
            out[i] = points
    return out


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = Go2SynDataset2DPred(args.data_root, transform=transform)
    if args.split_file:
        indices = split_indices(dataset, load_splits(args.split_file)[args.split], args.split)
    else:
        indices = list(range(len(dataset)))

    # Stage 1
    detector = load_keypoint_detector(os.path.join(args.weights, 'stage1_keypoint.pth'), device)
    uv, gt = predict_keypoints(detector, dataset, indices, args, device)
    del detector

    K, gt_3d = gt['intrinsic_matrix'], gt['keypoints_3d_cam']
    fx = float(np.median(K[:, 0, 0]))
    if not args.map_intrinsics and abs(fx / K_TRAIN[0, 0] - 1) > 0.01:
        print(f"⚠️  fx is {fx:.1f} but the model was trained with {K_TRAIN[0, 0]:.1f}. "
              "Use --map_intrinsics, or the estimated distance will be wrong.")

    # Stages 2 and 3
    model = load_pose_estimator(os.path.join(args.weights, 'stage3_pose.pth'), device)
    windows = centered_windows(dataset, indices, model.window_size)

    def run(points):
        return estimate_pose(model, dataset, points, K, gt['image_size'], windows,
                             args.map_intrinsics, device)

    def fit(pose, points):
        """Position fitting with the original pixels and intrinsics."""
        if args.no_position_fit:
            return pose
        points_3d, translation = fit_position(pose['keypoints_3d_cam'], pose['body_translation'],
                                              points, K)
        return {**pose, 'keypoints_3d_cam': points_3d, 'body_translation': translation}

    stage3 = run(uv)
    pose = fit(stage3, uv)
    add = {'QuadPose': add_error(pose['keypoints_3d_cam'], gt_3d)}
    if not args.no_position_fit:
        add['Without fitting'] = add_error(stage3['keypoints_3d_cam'], gt_3d)
    try:
        points_base = np.einsum('nki,nij->nkj', gt_3d.astype(np.float64) - gt['translation_cam'][:, None],
                                gt['rotation_cam'])
        add['QuadPose + GT joints'] = add_error(solve_pnp(uv, points_base, K), gt_3d)
    except ImportError:
        print("ℹ️  opencv-python is not installed, so 'QuadPose + GT joints' is skipped")
    gt_2d = gt['keypoints_2d']
    add['GT 2D input'] = add_error(fit(run(gt_2d), gt_2d)['keypoints_3d_cam'], gt_3d)

    # Report
    results = {
        'keypoints_2d': keypoint_metrics(uv, gt['keypoints_2d'], gt['keypoints_visible']),
        'pose': {name: add_metrics(a) for name, a in add.items()},
        'joint_mae_deg': float(np.degrees(np.abs(pose['joint_angles'] - gt['joint_angles'])).mean()),
        'rotation_median_deg': float(np.median(rotation_error_deg(pose['body_rotation'],
                                                                  gt['rotation_cam']))),
        'args': vars(args),
    }
    m = results['keypoints_2d']
    print(f"\n📊 {len(indices):,} frames, {m['n_points']:,} keypoints inside the image")
    print(f"2D: PCK@2.5 {m['pck@2.5']:.2f} | PCK@5 {m['pck@5']:.2f} | PCK@10 {m['pck@10']:.2f} | "
          f"AUC {m['pck_auc']:.2f} | median {m['median_px']:.2f} px")
    print(f"\n{'3D':<22}{'ADD@10 cm':>11}{'ADD AUC':>10}{'median (cm)':>13}{'solved (%)':>12}")
    for name, r in results['pose'].items():
        print(f"{name:<22}{r['add@10cm']:>11.2f}{r['add_auc']:>10.2f}"
              f"{r['add_median_cm']:>13.2f}{r['solved_%']:>12.1f}")
    print(f"\nJoint angles: mean error {results['joint_mae_deg']:.2f}° | "
          f"base rotation: median error {results['rotation_median_deg']:.2f}°")

    # Files
    os.makedirs(args.output_dir, exist_ok=True)
    names = np.array([dataset.samples[i] for i in indices])
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    np.savez(os.path.join(args.output_dir, 'predictions.npz'), name=names, keypoints_2d=uv,
             add_cm=add['QuadPose'], **pose)

    scenes = np.array([dataset.get_scene_key(n) for n in names])
    with open(os.path.join(args.output_dir, 'per_scene.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scene', 'method', 'frames', 'pck@5', 'pck_auc', 'add@10cm', 'add_auc',
                         'add_median_cm'])
        for scene in np.unique(scenes):
            s = scenes == scene
            k = keypoint_metrics(uv[s], gt['keypoints_2d'][s], gt['keypoints_visible'][s])
            for name, a in add.items():
                r = add_metrics(a[s])
                pck = ('', '') if name == 'GT 2D input' else (f"{k['pck@5']:.2f}", f"{k['pck_auc']:.2f}")
                writer.writerow([scene, name, int(s.sum()), *pck, f"{r['add@10cm']:.2f}",
                                 f"{r['add_auc']:.2f}", f"{r['add_median_cm']:.2f}"])
    print(f"💾 {args.output_dir}/metrics.json, per_scene.csv, predictions.npz")


if __name__ == "__main__":
    main()
