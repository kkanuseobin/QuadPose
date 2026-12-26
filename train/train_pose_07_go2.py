"""
Stage 3: train the temporal pose estimator on Unitree Go2.

    python train/train_pose_07_go2.py --data_root ./data/go2_syn \
        --split_file ./configs/go2_full_splits.json \
        --joint_checkpoint ./checkpoints/go2_joint/best_model.pth \
        --epochs 150 --output_dir ./outputs/go2_pose

JointNet stays frozen (--mode body_only). The 2D input is the ground truth.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from quadpose.dataset_go2 import (JOINT_NAMES, Go2SynDataset2DPred, load_splits,
                                  split_indices)
from quadpose.network_pose_07_go2 import Go2PoseLossV07, Go2PoseNetV07
from quadpose.temporal_go2 import TemporalSequenceDataset

RAD2DEG = 180.0 / np.pi


# ============================================================================
# Schedulers
# ============================================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
        for pg, blr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, blr * scale)


class CosineWithFinetuneScheduler:
    def __init__(self, optimizer, warmup_epochs, cosine_epochs, total_epochs,
                 finetune_lr=1e-5, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.cosine_epochs = cosine_epochs
        self.finetune_lr = finetune_lr
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.cosine_epochs:
            if epoch < self.warmup_epochs:
                scale = (epoch + 1) / self.warmup_epochs
            else:
                progress = (epoch - self.warmup_epochs) / max(1, self.cosine_epochs - self.warmup_epochs)
                scale = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
            for pg, blr in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = max(self.min_lr, blr * scale)
        else:
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.finetune_lr


# ============================================================================
# Helpers
# ============================================================================

def prepare_gt(batch, device):
    return {
        'joint_angles': batch['joint_angles'].to(device),
        'keypoints_3d': batch['keypoints_3d_cam'].to(device),
        'keypoints_2d': batch['keypoints_2d'].to(device),
        'translation': batch['translation_cam'].to(device),
        'rotation': batch['rotation_cam'].to(device),
    }


def unpack_batch(batch, device):
    return (batch['keypoints_2d_seq'].to(device),
            batch['keypoints_2d_bbox_seq'].to(device),
            batch['bbox_size_seq'].to(device),
            batch['intrinsic_matrix'].to(device))


# ============================================================================
# Train / Validate / Test
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, grad_clip=1.0):
    model.train()
    model.joint_predictor.eval()
    accum = {k: 0.0 for k in ['loss', 'mpjpe', 'reproj', 'joint_deg', 'trans_cm']}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        kpts_seq, kpts_bbox_seq, bbox_seq, K = unpack_batch(batch, device)
        gt = prepare_gt(batch, device)

        pred = model(kpts_seq, K, kpts_bbox_seq, bbox_seq)
        losses = criterion(pred, gt['joint_angles'], gt['keypoints_3d'],
                           gt['keypoints_2d'], gt['translation'], gt['rotation'])

        optimizer.zero_grad()
        losses['loss'].backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        accum['loss'] += losses['loss'].item()
        accum['mpjpe'] += losses['mpjpe'].item()
        accum['reproj'] += losses['reproj_error'].item()
        accum['joint_deg'] += losses['joint_mae_deg'].item()
        accum['trans_cm'] += losses['trans_error_cm'].item()

        pbar.set_postfix({'loss': f"{losses['loss'].item():.3f}",
                          'mpjpe': f"{losses['mpjpe'].item():.0f}mm",
                          'reproj': f"{losses['reproj_error'].item():.1f}px"})

    n = len(dataloader)
    return {k: v / n for k, v in accum.items()}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    accum = {k: 0.0 for k in ['loss', 'mpjpe', 'reproj', 'joint_deg', 'trans_cm']}
    key_map = {'loss': 'loss', 'mpjpe': 'mpjpe', 'reproj': 'reproj_error',
               'joint_deg': 'joint_mae_deg', 'trans_cm': 'trans_error_cm'}

    for batch in tqdm(dataloader, desc=f"Val {epoch}", leave=False):
        kpts_seq, kpts_bbox_seq, bbox_seq, K = unpack_batch(batch, device)
        gt = prepare_gt(batch, device)
        pred = model(kpts_seq, K, kpts_bbox_seq, bbox_seq)
        losses = criterion(pred, gt['joint_angles'], gt['keypoints_3d'],
                           gt['keypoints_2d'], gt['translation'], gt['rotation'])
        for k in accum:
            accum[k] += losses[key_map[k]].item()

    n = len(dataloader)
    return {k: v / n for k, v in accum.items()}


@torch.no_grad()
def test_model(model, dataloader, device):
    model.eval()
    P3, G3, PJ, GJ, PT, GT2, P2, G2 = [], [], [], [], [], [], [], []

    for batch in tqdm(dataloader, desc="Testing"):
        kpts_seq, kpts_bbox_seq, bbox_seq, K = unpack_batch(batch, device)
        gt = prepare_gt(batch, device)
        pred = model(kpts_seq, K, kpts_bbox_seq, bbox_seq)

        P3.append(pred['keypoints_3d_cam'].cpu().numpy())
        G3.append(gt['keypoints_3d'].cpu().numpy())
        PJ.append(pred['joint_angles'].cpu().numpy())
        GJ.append(gt['joint_angles'].cpu().numpy())
        PT.append(pred['body_translation'].cpu().numpy())
        GT2.append(gt['translation'].cpu().numpy())
        P2.append(pred['keypoints_2d_reproj'].cpu().numpy())
        G2.append(gt['keypoints_2d'].cpu().numpy())

    pred_3d, gt_3d = np.concatenate(P3), np.concatenate(G3)
    pred_joints, gt_joints = np.concatenate(PJ), np.concatenate(GJ)
    pred_trans, gt_trans = np.concatenate(PT), np.concatenate(GT2)
    pred_2d, gt_2d = np.concatenate(P2), np.concatenate(G2)

    per_joint_err = np.linalg.norm(pred_3d - gt_3d, axis=-1)
    mpjpe = per_joint_err.mean() * 1000

    add_errors = per_joint_err.mean(axis=-1) * 1000
    add_mean_cm = add_errors.mean() / 10.0
    add_median_cm = float(np.median(add_errors)) / 10.0
    thresholds = [5, 10, 15, 20, 25, 30]
    add_acc = {t: (add_errors < t * 10).mean() * 100 for t in thresholds}

    th_auc = np.linspace(0, 300, 301)
    auc = np.trapezoid([(add_errors < t).mean() for t in th_auc], th_auc / 300) * 100

    joint_mae = np.abs(pred_joints - gt_joints).mean() * RAD2DEG
    per_joint_mae = (np.abs(pred_joints - gt_joints) * RAD2DEG).mean(axis=0)
    trans_err = np.linalg.norm(pred_trans - gt_trans, axis=-1).mean() * 100
    reproj_err = np.linalg.norm(pred_2d - gt_2d, axis=-1).mean()

    print("\n🎯 Test Results:")
    print(f"  MPJPE:           {mpjpe:.2f} mm")
    print(f"  Joint Angle MAE: {joint_mae:.2f}°")
    print(f"  Trans Error:     {trans_err:.2f} cm")
    print(f"  Reproj Error:    {reproj_err:.2f} px")
    print(f"  ADD Mean:        {add_mean_cm:.2f} cm")
    print(f"  ADD Median:      {add_median_cm:.2f} cm")
    print("\n  Per-Joint Angle MAE:")
    for i, name in enumerate(JOINT_NAMES):
        print(f"    [{i:2d}] {name:8s}: {per_joint_mae[i]:.2f}°")
    print("\n  ADD Accuracy:")
    for t in thresholds:
        print(f"  - ADD @ {t:2d}cm: {add_acc[t]:.2f}%")
    print(f"  AUC (0-30cm): {auc:.2f}")

    return {
        'mpjpe': float(mpjpe), 'joint_mae_deg': float(joint_mae),
        'trans_error_cm': float(trans_err), 'reproj_error': float(reproj_err),
        'add_mean_cm': float(add_mean_cm), 'add_median_cm': float(add_median_cm),
        'add_acc': {str(k): float(v) for k, v in add_acc.items()},
        'auc': float(auc),
        'per_joint_mae_deg': {n: float(per_joint_mae[i])
                              for i, n in enumerate(JOINT_NAMES)},
    }


# ============================================================================
# Main
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Go2 temporal pose training')

    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--split_file', type=str, required=True)
    p.add_argument('--image_size', type=int, nargs=2, default=[720, 1280])

    p.add_argument('--hidden_dims', type=int, nargs='+', default=[256, 512, 512, 256])
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--joint_checkpoint', type=str, required=True)

    p.add_argument('--window_size', type=int, default=5)
    p.add_argument('--fusion_type', type=str, default='conv',
                   choices=['conv', 'transformer'])
    p.add_argument('--mode', type=str, default='body_only',
                   choices=['body_only', 'finetune'])

    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--grad_clip', type=float, default=1.0)

    p.add_argument('--w_joint', type=float, default=0.1)
    p.add_argument('--w_3d', type=float, default=100.0)
    p.add_argument('--w_reproj', type=float, default=0.1)
    p.add_argument('--w_trans', type=float, default=10.0)
    p.add_argument('--w_rot', type=float, default=1.0)
    p.add_argument('--hard_mining_ratio', type=float, default=0.3)
    p.add_argument('--hard_mining_weight', type=float, default=3.0)

    p.add_argument('--scheduler', type=str, default='cosine_finetune',
                   choices=['cosine', 'cosine_finetune', 'none'])
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--cosine_epochs', type=int, default=100)
    p.add_argument('--finetune_lr', type=float, default=1e-5)

    p.add_argument('--bbox_padding', type=float, default=0.15)
    p.add_argument('--eval_stride', type=int, default=5,
                   help='window stride for val/test (1 = fully overlapping)')

    p.add_argument('--output_dir', type=str, default='./outputs/go2_pose')
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--early_stopping', action='store_true')
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--test_during_training', action='store_true', default=True)
    p.add_argument('--test_freq', type=int, default=20)

    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 80)
    print("⚙️  Go2 Stage 3: temporal pose")
    print("=" * 80)
    print(f"📂 Data: {args.data_root}")
    print(f"🔧 Mode: {args.mode}")
    print(f"🕐 Window: {args.window_size}, Fusion: {args.fusion_type}")
    print(f"🎓 LR: {args.lr} | hard mining ratio={args.hard_mining_ratio}, "
          f"weight={args.hard_mining_weight}")
    print(f"🖥️  Device: {device}")

    splits = load_splits(args.split_file)

    base_dataset = Go2SynDataset2DPred(
        data_root=args.data_root,
        load_bbox_crop=False,      # Stage 3 needs coordinates only
        bbox_padding=args.bbox_padding,
    )

    train_idx, val_idx, test_idx = (split_indices(base_dataset, splits[k], k)
                                    for k in ('train', 'val', 'test'))

    train_dataset = TemporalSequenceDataset(base_dataset, train_idx, args.window_size)
    val_dataset = TemporalSequenceDataset(base_dataset, val_idx, args.window_size,
                                          stride=args.eval_stride)
    test_dataset = TemporalSequenceDataset(base_dataset, test_idx, args.window_size,
                                           stride=args.eval_stride)

    if len(train_dataset) == 0:
        raise SystemExit("❌ no training window, see the warning above")

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=True)

    train_loader = make_loader(train_dataset, True)
    val_loader = make_loader(val_dataset, False)
    test_loader = make_loader(test_dataset, False)
    print(f"✅ Dataloaders: train={len(train_loader)}, val={len(val_loader)}, "
          f"test={len(test_loader)}")

    model = Go2PoseNetV07(
        joint_predictor_config={'hidden_dims': args.hidden_dims, 'dropout': args.dropout},
        body_predictor_config={'hidden_dims': args.hidden_dims, 'dropout': args.dropout},
        image_size=tuple(args.image_size),
        window_size=args.window_size,
        fusion_type=args.fusion_type,
    ).to(device)

    model.load_joint_predictor(args.joint_checkpoint)
    if args.mode == 'body_only':
        model.freeze_joint_predictor()

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🤖 Parameters: {total_p:,} total, {train_p:,} trainable")

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
        print(f"📂 Resumed from {args.resume} (epoch {start_epoch})")

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    criterion = Go2PoseLossV07(
        w_joint=args.w_joint, w_3d=args.w_3d, w_reproj=args.w_reproj,
        w_trans=args.w_trans, w_rot=args.w_rot,
        hard_mining_ratio=args.hard_mining_ratio,
        hard_mining_weight=args.hard_mining_weight)

    scheduler = None
    if args.scheduler == 'cosine':
        scheduler = WarmupCosineScheduler(optimizer, args.warmup_epochs, args.epochs)
    elif args.scheduler == 'cosine_finetune':
        scheduler = CosineWithFinetuneScheduler(
            optimizer, args.warmup_epochs, args.cosine_epochs, args.epochs,
            finetune_lr=args.finetune_lr)
        print(f"📐 Scheduler: cosine({args.cosine_epochs}ep) + finetune(LR={args.finetune_lr})")

    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)

    print("\n" + "=" * 80 + "\n🚀 Training\n" + "=" * 80)

    best_mpjpe = float('inf')
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(start_epoch, args.epochs):
        print(f"\n📅 Epoch {epoch}/{args.epochs - 1}")
        if scheduler:
            scheduler.step(epoch)
            print(f"   LR: {[round(pg['lr'], 8) for pg in optimizer.param_groups]}")

        train_m = train_one_epoch(model, train_loader, criterion, optimizer,
                                  device, epoch, grad_clip=args.grad_clip)
        val_m = validate(model, val_loader, criterion, device, epoch)

        print(f"📈 Train: loss={train_m['loss']:.3f}, mpjpe={train_m['mpjpe']:.0f}mm, "
              f"reproj={train_m['reproj']:.1f}px, joint={train_m['joint_deg']:.1f}°, "
              f"trans={train_m['trans_cm']:.1f}cm")
        print(f"📉 Val:   loss={val_m['loss']:.3f}, mpjpe={val_m['mpjpe']:.0f}mm, "
              f"reproj={val_m['reproj']:.1f}px, joint={val_m['joint_deg']:.1f}°, "
              f"trans={val_m['trans_cm']:.1f}cm")

        if val_m['mpjpe'] < best_mpjpe:
            best_mpjpe, best_epoch, patience_counter = val_m['mpjpe'], epoch, 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_mpjpe': best_mpjpe, 'args': vars(args)},
                       os.path.join(args.output_dir, 'checkpoints', 'best.pth'))
            print(f"🏆 New best! MPJPE: {best_mpjpe:.2f} mm")
        else:
            patience_counter += 1

        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mpjpe': val_m['mpjpe'], 'args': vars(args)},
                   os.path.join(args.output_dir, 'checkpoints', 'last.pth'))

        history.append({'epoch': epoch, 'train': train_m, 'val': val_m})

        if args.test_during_training and (epoch + 1) % args.test_freq == 0:
            print("\n🧪 Test evaluation...")
            test_model(model, test_loader, device)

        if args.early_stopping and patience_counter >= args.patience:
            print(f"\n⏹️  Early stopping at epoch {epoch}")
            break

    all_test_results = {}
    for ckpt_name, label in [('best.pth', 'best'), ('last.pth', 'last')]:
        ckpt_path = os.path.join(args.output_dir, 'checkpoints', ckpt_name)
        if not os.path.exists(ckpt_path):
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"\n{'=' * 80}\n📊 Final Test: {label} (epoch {ckpt.get('epoch', '?')})\n{'=' * 80}")
        all_test_results[label] = {'epoch': ckpt.get('epoch', '?'),
                                   **test_model(model, test_loader, device)}

    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(args.output_dir, 'final_test_results.json'), 'w') as f:
        json.dump(all_test_results, f, indent=2, default=str)

    print(f"\n✅ Done. best epoch {best_epoch}, MPJPE {best_mpjpe:.2f} mm")


if __name__ == "__main__":
    main()
