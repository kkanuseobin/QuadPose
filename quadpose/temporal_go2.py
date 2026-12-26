"""Sliding windows of consecutive frames for the temporal pose estimator."""

from collections import defaultdict
from typing import List

import numpy as np
from torch.utils.data import Dataset


class TemporalSequenceDataset(Dataset):
    """
    Windows of `window_size` consecutive frames of one scene.

    Windows never cross a scene boundary. The ground truth is the one of the
    center frame.
    """

    def __init__(self, base_dataset, sample_indices: List[int],
                 window_size: int = 5, stride: int = 1):
        """
        Args:
            base_dataset: Go2SynDataset2DPred
            sample_indices: indices of base_dataset that belong to the split
            window_size: number of frames T
            stride: step between the starts of two windows
        """
        self.base_dataset = base_dataset
        self.window_size = window_size
        self.center_idx = window_size // 2
        self.stride = max(1, stride)
        self.windows = self._build_windows(sample_indices)
        print(f"✅ {len(self.windows):,} windows (T={window_size}, stride={self.stride}) "
              f"from {len(sample_indices):,} frames")

    def _build_windows(self, sample_indices):
        ds = self.base_dataset
        scenes = defaultdict(list)
        for idx in sample_indices:
            name = ds.samples[idx]
            scenes[ds.get_scene_key(name)].append((ds.get_frame_index(name), idx))

        windows = []
        for key in sorted(scenes):
            frames = [idx for _, idx in sorted(scenes[key], key=lambda x: x[0])]
            if len(frames) < self.window_size:
                print(f"   ⏭️  scene {key} has only {len(frames)} frames, skipped")
            for i in range(0, len(frames) - self.window_size + 1, self.stride):
                windows.append(frames[i:i + self.window_size])
        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        frames = [self.base_dataset[i] for i in self.windows[idx]]
        center = frames[self.center_idx]
        return {
            'keypoints_2d_seq': np.stack([f['keypoints_2d'] for f in frames]),            # (T, 12, 2)
            'keypoints_2d_bbox_seq': np.stack([f['keypoints_2d_bbox'] for f in frames]),  # (T, 12, 2)
            'bbox_size_seq': np.stack([f['bbox_size'] for f in frames]),                  # (T, 2)
            **{k: center[k] for k in ('intrinsic_matrix', 'joint_angles', 'keypoints_3d_cam',
                                      'keypoints_2d', 'translation_cam', 'rotation_cam',
                                      'sample_name', 'scene_key')},
        }


def centered_windows(base_dataset, sample_indices: List[int], window_size: int = 5):
    """
    One window per frame, for evaluation.

    At both ends of a scene the first or last frame is repeated, so every frame
    gets an estimate. Returns positions in `sample_indices`, (N, window_size).
    """
    scenes = defaultdict(list)
    for pos, idx in enumerate(sample_indices):
        name = base_dataset.samples[idx]
        scenes[base_dataset.get_scene_key(name)].append((base_dataset.get_frame_index(name), pos))

    windows = np.zeros((len(sample_indices), window_size), dtype=np.int64)
    offsets = np.arange(window_size) - window_size // 2
    for frames in scenes.values():
        pos = np.array([p for _, p in sorted(frames)])
        rows = np.clip(np.arange(len(pos))[:, None] + offsets, 0, len(pos) - 1)
        windows[pos] = pos[rows]
    return windows
