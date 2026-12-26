"""
Stage 1: train the 2D keypoint detector on Unitree Go2.

    python train/train_04_go2.py --data_root ./data/go2_syn \
        --split_file ./configs/go2_full_splits.json --batch_size 64 --epochs 100
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from quadpose.dataset_go2 import (KEYPOINT_NAMES, Go2SynDataset2DPred, load_splits,
                                  split_indices)
from quadpose.network_04 import QuadPoseNet


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Label Generation (Soft Gaussian)
# ============================================================================

def create_gaussian_label(keypoints: torch.Tensor, heatmap_size: int = 224,
                          sigma: float = 2.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """keypoints: (B, K, 2) in [0, heatmap_size) -> two (B, K, heatmap_size) distributions."""
    device = keypoints.device
    grid = torch.arange(heatmap_size, device=device, dtype=torch.float32)

    diff_x = grid.view(1, 1, -1) - keypoints[..., 0].unsqueeze(-1)
    target_x = torch.exp(-diff_x ** 2 / (2 * sigma ** 2))

    diff_y = grid.view(1, 1, -1) - keypoints[..., 1].unsqueeze(-1)
    target_y = torch.exp(-diff_y ** 2 / (2 * sigma ** 2))

    target_x = target_x / (target_x.sum(dim=-1, keepdim=True) + 1e-8)
    target_y = target_y / (target_y.sum(dim=-1, keepdim=True) + 1e-8)
    return target_x, target_y


class SimCCLoss(nn.Module):
    """KL divergence, as in the SimCC paper."""

    def __init__(self):
        super().__init__()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    def forward(self, pred_x, pred_y, target_x, target_y):
        loss_x = self.kl_loss(F.log_softmax(pred_x, dim=-1), target_x)
        loss_y = self.kl_loss(F.log_softmax(pred_y, dim=-1), target_y)
        return (loss_x + loss_y) / 2


# ============================================================================
# Metrics
# ============================================================================

def compute_pck(pred, gt, threshold) -> float:
    return (np.linalg.norm(pred - gt, axis=2) < threshold).mean()


def compute_auc(pred, gt, max_threshold=20.0, num_steps=100) -> float:
    thresholds = np.linspace(0, max_threshold, num_steps)
    pck_values = [compute_pck(pred, gt, t) for t in thresholds]
    return np.trapezoid(pck_values, thresholds) / max_threshold


def compute_median_error(pred, gt) -> float:
    return float(np.median(np.linalg.norm(pred - gt, axis=2)))


@torch.no_grad()
def evaluate_model(model, dataloader, device, heatmap_size) -> Dict[str, float]:
    model.eval()
    all_pred, all_gt, all_conf = [], [], []

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        images = batch['image_bbox'].to(device)
        gt_keypoints_bbox = batch['keypoints_2d_bbox']
        bbox_sizes = batch['bbox_size']

        pred_x, pred_y = model(images)
        pred_coords_224, confidence = model.get_coordinates(
            pred_x, pred_y, return_confidence=True)

        scale = bbox_sizes.unsqueeze(1) / float(heatmap_size)
        all_pred.append((pred_coords_224.cpu() * scale).numpy())
        all_gt.append(gt_keypoints_bbox.numpy())
        all_conf.append(confidence.cpu().numpy())

    all_pred = np.concatenate(all_pred, axis=0)
    all_gt = np.concatenate(all_gt, axis=0)
    all_conf = np.concatenate(all_conf, axis=0)

    per_kpt = np.linalg.norm(all_pred - all_gt, axis=2).mean(axis=0)

    return {
        'pck@2.5': compute_pck(all_pred, all_gt, 2.5),
        'pck@5': compute_pck(all_pred, all_gt, 5.0),
        'pck@10': compute_pck(all_pred, all_gt, 10.0),
        'auc': compute_auc(all_pred, all_gt, 20.0, 100),
        'median': compute_median_error(all_pred, all_gt),
        'mean_conf': float(all_conf.mean()),
        'min_conf': float(all_conf.min()),
        'max_conf': float(all_conf.max()),
        'per_keypoint_mean_px': {KEYPOINT_NAMES[i]: float(per_kpt[i])
                                 for i in range(len(per_kpt))},
    }


# ============================================================================
# Train / Validate
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    epoch, heatmap_size, sigma):
    model.train()
    total_loss = total_l1 = total_conf = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        images = batch['image_bbox'].to(device)
        gt_keypoints_bbox = batch['keypoints_2d_bbox'].to(device)
        bbox_sizes = batch['bbox_size'].to(device)

        scale = float(heatmap_size) / bbox_sizes.unsqueeze(1)
        gt_keypoints_224 = gt_keypoints_bbox * scale
        target_x, target_y = create_gaussian_label(gt_keypoints_224, heatmap_size, sigma)

        pred_x, pred_y = model(images)
        loss = criterion(pred_x, pred_y, target_x, target_y)

        with torch.no_grad():
            pred_coords, confidence = model.get_coordinates(
                pred_x, pred_y, return_confidence=True)
            l1 = F.l1_loss(pred_coords, gt_keypoints_224)
            mean_conf = confidence.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_l1 += l1.item()
        total_conf += mean_conf.item()

        pbar.set_postfix({'kl': f'{loss.item():.4f}',
                          'l1': f'{l1.item():.2f}',
                          'conf': f'{mean_conf.item():.3f}'})

    n = len(dataloader)
    return total_loss / n, total_l1 / n, total_conf / n


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, heatmap_size, sigma):
    model.eval()
    total_loss = total_l1 = total_conf = 0.0

    for batch in tqdm(dataloader, desc=f"Epoch {epoch} [Val]", leave=False):
        images = batch['image_bbox'].to(device)
        gt_keypoints_bbox = batch['keypoints_2d_bbox'].to(device)
        bbox_sizes = batch['bbox_size'].to(device)

        scale = float(heatmap_size) / bbox_sizes.unsqueeze(1)
        gt_keypoints_224 = gt_keypoints_bbox * scale
        target_x, target_y = create_gaussian_label(gt_keypoints_224, heatmap_size, sigma)

        pred_x, pred_y = model(images)
        loss = criterion(pred_x, pred_y, target_x, target_y)
        pred_coords, confidence = model.get_coordinates(
            pred_x, pred_y, return_confidence=True)

        total_loss += loss.item()
        total_l1 += F.l1_loss(pred_coords, gt_keypoints_224).item()
        total_conf += confidence.mean().item()

    n = len(dataloader)
    return total_loss / n, total_l1 / n, total_conf / n


# ============================================================================
# Main
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Go2 SimCC + GAT keypoint training')

    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--split_file', type=str, default='./configs/go2_full_splits.json')
    p.add_argument('--checkpoint_dir', type=str, default='./checkpoints/go2_keypoint')

    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=8)

    p.add_argument('--backbone', type=str, default='resnet50')
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--nhead', type=int, default=8)
    p.add_argument('--num_layers', type=int, default=6)
    p.add_argument('--heatmap_size', type=int, default=224)
    p.add_argument('--input_size', type=int, default=448)

    p.add_argument('--use_gat', action='store_true', default=True)
    p.add_argument('--no_gat', action='store_false', dest='use_gat')
    p.add_argument('--num_gat_layers', type=int, default=2)
    p.add_argument('--gat_heads', type=int, default=4)

    p.add_argument('--sigma', type=float, default=2.0)
    p.add_argument('--bbox_padding', type=float, default=0.15)
    p.add_argument('--eval_stride', type=int, default=5,
                   help='score every Nth frame in val/test (1 = all frames)')

    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 80)
    print("⚙️  Go2 Stage 1: 2D keypoints (SimCC + GAT)")
    print("=" * 80)
    print(f"📂 Data: {args.data_root}")
    print(f"🤖 Backbone: {args.backbone} | GAT: {'on' if args.use_gat else 'off'}"
          + (f" ({args.num_gat_layers}L / {args.gat_heads}H)" if args.use_gat else ""))
    print(f"🎓 Batch {args.batch_size}, Epochs {args.epochs}, LR {args.lr}, "
          f"sigma {args.sigma}, eval_stride {args.eval_stride}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}\n")

    set_seed(args.seed)

    splits = load_splits(args.split_file)

    transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = Go2SynDataset2DPred(
        data_root=args.data_root,
        transform=transform,
        load_bbox_crop=True,
        bbox_padding=args.bbox_padding,
    )

    train_idx, val_idx, test_idx = (split_indices(full_dataset, splits[k], k)
                                    for k in ('train', 'val', 'test'))

    val_eval_idx = val_idx[::args.eval_stride]
    test_eval_idx = test_idx[::args.eval_stride]
    print(f"   eval subsets: val {len(val_eval_idx):,}, test {len(test_eval_idx):,}")

    def make_loader(idx, shuffle):
        return DataLoader(Subset(full_dataset, idx), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=True)

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)            # per-epoch loss on all frames
    val_eval_loader = make_loader(val_eval_idx, False)  # metrics on the subset
    test_eval_loader = make_loader(test_eval_idx, False)

    print("\n" + "=" * 80)
    print("🤖 Model")
    print("=" * 80)

    model = QuadPoseNet(
        backbone=args.backbone,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_layers,
        num_keypoints=12,
        heatmap_size=args.heatmap_size,
        pretrained=True,
        use_gat=args.use_gat,
        num_gat_layers=args.num_gat_layers,
        gat_heads=args.gat_heads,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = SimCCLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("🚀 Training")
    print("=" * 80)

    best_val_loss = best_val_l1 = float('inf')
    best_epoch_kl = best_epoch_l1 = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 80}\nEpoch {epoch}/{args.epochs}\n{'=' * 80}")
        start = time.time()

        train_loss, train_l1, train_conf = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, args.heatmap_size, args.sigma)
        val_loss, val_l1, val_conf = validate(
            model, val_loader, criterion, device,
            epoch, args.heatmap_size, args.sigma)

        elapsed = time.time() - start
        scheduler.step(val_loss)

        print(f"\n📊 Train: KL={train_loss:.6f}, L1={train_l1:.2f}px, Conf={train_conf:.3f}")
        print(f"📊 Val:   KL={val_loss:.6f}, L1={val_l1:.2f}px, Conf={val_conf:.3f}")
        print(f"⏱️  {elapsed:.1f}s")

        history.append({'epoch': epoch,
                        'train_kl': train_loss, 'train_l1': train_l1,
                        'train_conf': train_conf,
                        'val_kl': val_loss, 'val_l1': val_l1,
                        'val_conf': val_conf, 'time': elapsed})

        def save(name, ep):
            torch.save({'epoch': ep, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': val_loss, 'val_l1': val_l1,
                        'args': vars(args)},
                       os.path.join(args.checkpoint_dir, name))

        if val_loss < best_val_loss:
            best_val_loss, best_epoch_kl = val_loss, epoch
            save('best_model_kl.pth', epoch)
            print(f"   💾 best KL (epoch {epoch}, {val_loss:.6f})")
        if val_l1 < best_val_l1:
            best_val_l1, best_epoch_l1 = val_l1, epoch
            save('best_model_l1.pth', epoch)
            print(f"   💾 best L1 (epoch {epoch}, {val_l1:.2f}px)")

    with open(os.path.join(args.checkpoint_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 80)
    print("📊 Final Evaluation")
    print("=" * 80)

    all_results = {}
    for label, ckpt_name, best_ep in [
        ('KL', 'best_model_kl.pth', best_epoch_kl),
        ('L1', 'best_model_l1.pth', best_epoch_l1),
    ]:
        ckpt = torch.load(os.path.join(args.checkpoint_dir, ckpt_name),
                          map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])

        print(f"\n{'─' * 60}\n🏆 best {label} (epoch {best_ep})\n{'─' * 60}")
        val_metrics = evaluate_model(model, val_eval_loader, device, args.heatmap_size)
        test_metrics = evaluate_model(model, test_eval_loader, device, args.heatmap_size)

        for split_name, m in [('Val', val_metrics), ('Test', test_metrics)]:
            print(f"\n  {split_name}:")
            for k, v in m.items():
                if k == 'per_keypoint_mean_px':
                    continue
                print(f"    {k}: {v:.4f}")

        print("\n  Per-keypoint mean error (Test, px):")
        for name, v in test_metrics['per_keypoint_mean_px'].items():
            print(f"    {name:24s}: {v:6.2f}")

        all_results[f'best_{label.lower()}'] = {
            'val': val_metrics, 'test': test_metrics, 'best_epoch': best_ep}

    with open(os.path.join(args.checkpoint_dir, 'metrics.json'), 'w') as f:
        json.dump({**all_results, 'config': vars(args)}, f, indent=2)

    print(f"\n✅ Done. best KL epoch {best_epoch_kl}, best L1 epoch {best_epoch_l1}")


if __name__ == "__main__":
    main()
