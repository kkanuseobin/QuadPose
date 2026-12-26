"""
Stage 2: train JointNet (2D keypoints -> joint angles) on Unitree Go2.

    python train/train_joints_go2.py --data_root ./data/go2_syn \
        --split_file ./configs/go2_full_splits.json --batch_size 256 --epochs 100

By default JointNet is trained on ground-truth 2D keypoints. To train it on the
output of Stage 1, run predict_keypoints_go2.py first and pass
--use_predicted_keypoints --pred_root <folder>.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from quadpose.dataset_go2 import (JOINT_LIMITS, JOINT_NAMES, Go2SynDataset2DPred,
                                  load_splits, split_indices)
from quadpose.network_joints_01 import JointEstimationMLP

RAD2DEG = 180.0 / np.pi


# ============================================================================
# Loss
# ============================================================================

class JointAngleLoss(nn.Module):
    """L1 + L2 on joint angles (radians)."""

    def __init__(self, l1_weight: float = 0.5, l2_weight: float = 0.5):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()

    def forward(self, pred, target) -> Tuple[torch.Tensor, Dict]:
        l1 = self.l1_loss(pred, target)
        l2 = self.l2_loss(pred, target)
        total = self.l1_weight * l1 + self.l2_weight * l2
        with torch.no_grad():
            mae_deg = torch.abs(pred - target).mean().item() * RAD2DEG
        return total, {'l1': l1.item(), 'l2': l2.item(),
                       'total': total.item(), 'mae_deg': mae_deg}


# ============================================================================
# Metrics
# ============================================================================

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    abs_rad = np.abs(pred - target)
    abs_deg = abs_rad * RAD2DEG
    metrics = {
        'mae_deg': float(abs_deg.mean()),
        'rmse_deg': float(np.sqrt(np.square(abs_deg).mean())),
        'mae_rad': float(abs_rad.mean()),
    }
    per_joint = abs_deg.mean(axis=0)
    for i, name in enumerate(JOINT_NAMES):
        metrics[f'mae_{name}'] = float(per_joint[i])
    # grouped view: hip / thigh / calf
    for k, offset in [('hip', 0), ('thigh', 1), ('calf', 2)]:
        metrics[f'mae_{k}_deg'] = float(abs_deg[:, offset::3].mean())
    return metrics


def check_joint_limits(dataset, indices, n_probe=500):
    """Warn if the ground-truth angles are outside the Go2 URDF range."""
    lim = JOINT_LIMITS
    probe = indices[::max(1, len(indices) // n_probe)][:n_probe]
    angles = np.stack([dataset[i]['joint_angles'] for i in probe], axis=0)

    lo_viol = (angles < lim[:, 0] - 1e-3).mean(axis=0)
    hi_viol = (angles > lim[:, 1] + 1e-3).mean(axis=0)
    bad = [(JOINT_NAMES[i], lo_viol[i], hi_viol[i])
           for i in range(12) if lo_viol[i] + hi_viol[i] > 0.01]

    if bad:
        print("⚠️  GT joint angles fall outside the Go2 URDF limits, "
              "check the leg order of the annotations:")
        for name, lo, hi in bad:
            print(f"     {name}: {lo * 100:.1f}% below min, {hi * 100:.1f}% above max")
    else:
        print(f"✅ GT joint angles within Go2 limits ({len(probe)} frames probed)")


# ============================================================================
# Train / Validate / Evaluate
# ============================================================================

def _get_keypoints(batch, device, use_pred):
    key = 'pred_keypoints_2d_bbox' if use_pred else 'keypoints_2d_bbox'
    return batch[key].to(device)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch,
                    use_predicted_keypoints=False):
    model.train()
    total_loss = total_mae = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        keypoints_2d = _get_keypoints(batch, device, use_predicted_keypoints)
        bbox_size = batch['bbox_size'].to(device)
        gt = batch['joint_angles'].to(device)

        pred = model(keypoints_2d, bbox_size)
        loss, d = criterion(pred, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += d['total']
        total_mae += d['mae_deg']
        pbar.set_postfix({'loss': f"{d['total']:.4f}", 'mae': f"{d['mae_deg']:.2f}°"})

    n = len(dataloader)
    return total_loss / n, {'total': total_loss / n, 'mae_deg': total_mae / n}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch,
             use_predicted_keypoints=False):
    model.eval()
    total_loss = total_mae = 0.0

    for batch in tqdm(dataloader, desc=f"Epoch {epoch} [Val]", leave=False):
        keypoints_2d = _get_keypoints(batch, device, use_predicted_keypoints)
        bbox_size = batch['bbox_size'].to(device)
        gt = batch['joint_angles'].to(device)

        _, d = criterion(model(keypoints_2d, bbox_size), gt)
        total_loss += d['total']
        total_mae += d['mae_deg']

    n = len(dataloader)
    return total_loss / n, {'total': total_loss / n, 'mae_deg': total_mae / n}


@torch.no_grad()
def evaluate_model(model, dataloader, device, use_predicted_keypoints=False):
    model.eval()
    all_pred, all_gt = [], []
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        keypoints_2d = _get_keypoints(batch, device, use_predicted_keypoints)
        bbox_size = batch['bbox_size'].to(device)
        all_pred.append(model(keypoints_2d, bbox_size).cpu().numpy())
        all_gt.append(batch['joint_angles'].numpy())
    return compute_metrics(np.concatenate(all_pred), np.concatenate(all_gt))


# ============================================================================
# Main
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Go2 joint angle estimation')

    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--split_file', type=str, default='./configs/go2_full_splits.json')
    p.add_argument('--checkpoint_dir', type=str,
                   default='./checkpoints/go2_joint')

    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=8)

    p.add_argument('--hidden_dims', type=int, nargs='+', default=[256, 512, 512, 256])
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--no_batchnorm', action='store_true')
    p.add_argument('--no_normalize_input', action='store_true')

    p.add_argument('--l1_weight', type=float, default=0.5)
    p.add_argument('--l2_weight', type=float, default=0.5)

    p.add_argument('--use_predicted_keypoints', action='store_true')
    p.add_argument('--pred_root', type=str, default=None,
                   help='folder written by predict_keypoints_go2.py')

    p.add_argument('--bbox_padding', type=float, default=0.15)
    p.add_argument('--eval_stride', type=int, default=5)
    p.add_argument('--skip_limit_check', action='store_true')

    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.use_predicted_keypoints and not args.pred_root:
        p.error('--use_predicted_keypoints needs --pred_root')
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("\n" + "=" * 80)
    print("⚙️  Go2 Stage 2: joint angles")
    print("=" * 80)
    print(f"📂 Data: {args.data_root}")
    print(f"📊 Keypoints: {'predicted' if args.use_predicted_keypoints else 'GT'}")
    print(f"📉 Loss: L1({args.l1_weight}) + L2({args.l2_weight})")
    print(f"🎓 Batch {args.batch_size}, Epochs {args.epochs}, LR {args.lr}")
    print("📐 Angle metrics in degrees")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}\n")

    splits = load_splits(args.split_file)

    full_dataset = Go2SynDataset2DPred(
        data_root=args.data_root,
        load_bbox_crop=False,      # Stage 2 needs coordinates only
        pred_root=args.pred_root if args.use_predicted_keypoints else None,
        require_predictions=args.use_predicted_keypoints,
        bbox_padding=args.bbox_padding,
    )

    train_idx, val_idx, test_idx = (split_indices(full_dataset, splits[k], k)
                                    for k in ('train', 'val', 'test'))

    if not args.skip_limit_check:
        check_joint_limits(full_dataset, train_idx)

    val_eval_idx = val_idx[::args.eval_stride]
    test_eval_idx = test_idx[::args.eval_stride]
    print(f"   eval subsets: val {len(val_eval_idx):,}, test {len(test_eval_idx):,}\n")

    def make_loader(idx, shuffle):
        return DataLoader(Subset(full_dataset, idx), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=True)

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)
    val_eval_loader = make_loader(val_eval_idx, False)
    test_eval_loader = make_loader(test_eval_idx, False)

    model = JointEstimationMLP(
        input_dim=24, output_dim=12,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout,
        use_batchnorm=not args.no_batchnorm,
        normalize_input=not args.no_normalize_input,
    ).to(device)

    print(f"🤖 JointNet: "
          f"{sum(p.numel() for p in model.parameters()):,} params")

    criterion = JointAngleLoss(args.l1_weight, args.l2_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("\n" + "=" * 80 + "\n🚀 Training\n" + "=" * 80)

    best_val_loss = float('inf')
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_d = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            args.use_predicted_keypoints)
        val_loss, val_d = validate(
            model, val_loader, criterion, device, epoch,
            args.use_predicted_keypoints)
        elapsed = time.time() - start
        scheduler.step(val_loss)

        print(f"\n📊 Train: {train_loss:.6f} | {train_d['mae_deg']:.2f}°")
        print(f"📊 Val:   {val_loss:.6f} | {val_d['mae_deg']:.2f}°  ({elapsed:.1f}s)")

        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'train_mae_deg': train_d['mae_deg'],
                        'val_loss': val_loss, 'val_mae_deg': val_d['mae_deg']})

        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': val_loss, 'args': vars(args)},
                       os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print(f"   💾 best (epoch {epoch})")

    with open(os.path.join(args.checkpoint_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 80 + "\n📊 Final Evaluation (degrees)\n" + "=" * 80)

    ckpt = torch.load(os.path.join(args.checkpoint_dir, 'best_model.pth'),
                      map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"✅ best epoch: {best_epoch}\n")

    val_metrics = evaluate_model(model, val_eval_loader, device,
                                 args.use_predicted_keypoints)
    test_metrics = evaluate_model(model, test_eval_loader, device,
                                  args.use_predicted_keypoints)

    print(f"Val:  MAE={val_metrics['mae_deg']:.2f}°, RMSE={val_metrics['rmse_deg']:.2f}°")
    print(f"Test: MAE={test_metrics['mae_deg']:.2f}°, RMSE={test_metrics['rmse_deg']:.2f}°")

    print("\nBy joint type (Test):")
    for k in ['hip', 'thigh', 'calf']:
        print(f"  {k:6s}: {test_metrics[f'mae_{k}_deg']:.2f}°")

    print("\nPer-joint MAE (Test):")
    for name in JOINT_NAMES:
        print(f"  {name}: {test_metrics[f'mae_{name}']:.2f}°")

    with open(os.path.join(args.checkpoint_dir, 'metrics.json'), 'w') as f:
        json.dump({'val': val_metrics, 'test': test_metrics,
                   'best_epoch': best_epoch, 'config': vars(args)}, f, indent=2)

    print(f"\n✅ Done. best epoch: {best_epoch}")


if __name__ == "__main__":
    main()
