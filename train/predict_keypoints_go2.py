"""
Optional: save the Stage 1 predictions of every frame, to train JointNet on them.

    python train/predict_keypoints_go2.py --data_root ./data/go2_syn \
        --checkpoint ./weights/go2/stage1_keypoint.pth --pred_root ./data/go2_syn_pred

Writes <pred_root>/<sample_name>_keypoint.json. The box crop comes from the
ground-truth box, as in training.
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from quadpose.dataset_go2 import KEYPOINT_NAMES, Go2SynDataset2DPred
from quadpose.network_04 import load_keypoint_detector


def parse_args():
    p = argparse.ArgumentParser(description='Save the Stage 1 predictions of Go2 frames')
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--pred_root', type=str, required=True)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_keypoint_detector(args.checkpoint, device)

    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = Go2SynDataset2DPred(args.data_root, transform=transform, pred_root=args.pred_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    for batch in tqdm(loader, desc='Stage 1'):
        coords, conf = model.get_coordinates(*model(batch['image_bbox'].to(device)),
                                             return_confidence=True)
        uv_bbox = coords.cpu() * batch['bbox_size'][:, None] / float(model.heatmap_size)
        uv = uv_bbox + batch['bbox'][:, None, :2]
        for b, name in enumerate(batch['sample_name']):
            path = dataset.pred_path(name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump({'keypoints': [{'name': KEYPOINT_NAMES[k],
                                          'uv': uv[b, k].tolist(),
                                          'uv_bbox': uv_bbox[b, k].tolist(),
                                          'confidence': conf[b, k].item()}
                                         for k in range(len(KEYPOINT_NAMES))]}, f)

    print(f"✅ {len(dataset):,} files in {args.pred_root}")


if __name__ == "__main__":
    main()
