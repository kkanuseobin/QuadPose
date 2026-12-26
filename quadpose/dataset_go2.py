"""
Data loader for the Unitree Go2 sets (synthetic and real).

Every image `<name>.png` has an annotation `<name>.json` in the same folder.
`data_root` is searched recursively. A sample name is the path relative to
`data_root` without the extension, for example

    go2syn/bg_01/scene_01/go2_20260818_082435_001184

The folder of a sample is its scene, and the last number of the file name is its
frame index. The time stamp in the file name is not used for grouping.
"""

import json
import os
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Go2 conventions
# ---------------------------------------------------------------------------

# This order must match the skeleton edges and the forward kinematics.
LEG_ORDER = ['front_left', 'front_right', 'rear_left', 'rear_right']
KP_ORDER = ['shoulder', 'knee', 'foot']

KEYPOINT_NAMES = [f'{leg}_{kp}' for leg in LEG_ORDER for kp in KP_ORDER]

# hx: hip joint (roll), hy: thigh joint (pitch), kn: calf joint (pitch)
JOINT_NAMES = [f'{leg}_{joint}' for leg in ('fl', 'fr', 'rl', 'rr')
               for joint in ('hx', 'hy', 'kn')]

# Joint limits of the Go2 URDF in radians, (12, 2), in the order of JOINT_NAMES.
JOINT_LIMITS = np.array([(-1.0472, 1.0472),
                         (-1.5708, 3.4907),
                         (-2.7227, -0.83776)] * 4, dtype=np.float32)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def load_splits(split_file: str) -> Dict[str, List[str]]:
    """Read {'train': [...], 'val': [...], 'test': [...]} of sample names."""
    if not os.path.exists(split_file):
        raise SystemExit(f"❌ split file not found: {split_file}")
    with open(split_file, 'r') as f:
        splits = json.load(f)
    print("📂 Splits: " + ", ".join(f"{k} {len(v):,}" for k, v in splits.items()))
    return splits


def split_indices(dataset: 'Go2SynDataset2DPred', names: List[str], label: str) -> List[int]:
    """Dataset indices of the sample names of one split."""
    lookup = {n: i for i, n in enumerate(dataset.samples)}
    indices = [lookup[n] for n in names if n in lookup]
    if len(indices) < len(names):
        missing = next(n for n in names if n not in lookup)
        print(f"⚠️  {label}: {len(names) - len(indices):,} of {len(names):,} samples "
              f"are not under {dataset.data_root} (for example {missing})")
    if not indices:
        raise SystemExit(f"❌ no {label} sample found, check --data_root")
    return indices


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Go2SynDataset2DPred(Dataset):
    """
    Go2 frames with 2D/3D keypoints, joint angles, base pose, and camera.

    Main fields of a sample:
      keypoints_3d_cam   (12, 3)  camera frame, meters
      keypoints_2d       (12, 2)  image pixels
      keypoints_2d_bbox  (12, 2)  pixels relative to the box corner
      keypoints_visible  (12,)    True if the point is inside the image
      joint_angles       (12,)    radians, in the order of JOINT_NAMES
      translation_cam, rotation_cam   base pose in the camera frame
      bbox               (4,)     x1, y1, x2, y2
      bbox_size          (2,)     width, height
      intrinsic_matrix   (3, 3)
      image_bbox                  box crop (if load_bbox_crop)
      pred_keypoints_2d, pred_keypoints_2d_bbox, pred_confidence
                                  Stage 1 predictions (if pred_root is given)
    """

    def __init__(
        self,
        data_root: str,
        transform=None,
        load_bbox_crop: bool = True,
        bbox_padding: float = 0.15,
        bbox_pad_top: float = 0.30,
        bbox_pad_bottom: float = 0.08,
        bbox_min_size: int = 16,
        file_prefix: Optional[str] = 'go2_',
        pred_root: Optional[str] = None,
        require_predictions: bool = False,
    ):
        """
        Args:
            data_root: folder that contains the images and annotations.
            transform: torchvision transform of the box crop.
            load_bbox_crop: return 'image_bbox'. Turn it off when only the
                coordinates are needed, so that the images are not decoded.
            bbox_padding: left and right padding as a fraction of the box width.
            bbox_pad_top, bbox_pad_bottom: padding as a fraction of the height.
                The top is larger because the body reaches above the shoulder
                keypoints, while the feet are already the lowest points.
            bbox_min_size: minimum box width and height in pixels.
            file_prefix: only read images whose name starts with this prefix.
            pred_root: folder of the files written by predict_keypoints_go2.py.
            require_predictions: skip samples without a prediction file.
        """
        if require_predictions and not pred_root:
            raise ValueError("require_predictions needs pred_root")

        self.data_root = data_root
        self.transform = transform
        self.load_bbox_crop = load_bbox_crop
        self.bbox_padding = bbox_padding
        self.bbox_pad_top = bbox_pad_top
        self.bbox_pad_bottom = bbox_pad_bottom
        self.bbox_min_size = bbox_min_size
        self.file_prefix = file_prefix or ''
        self.pred_root = pred_root
        self.require_predictions = require_predictions

        self.samples = self._collect_samples()
        if not self.samples:
            raise SystemExit(f"❌ no '{self.file_prefix}*.png' with a .json file under {data_root}")
        n_scenes = len({self.get_scene_key(s) for s in self.samples})
        print(f"✅ {data_root}: {len(self.samples):,} samples, {n_scenes} scenes")

    # ------------------------------------------------------------------
    # Samples, scenes, frames
    # ------------------------------------------------------------------

    def _collect_samples(self) -> List[str]:
        samples: List[str] = []
        for dirpath, dirnames, filenames in os.walk(self.data_root, followlinks=True):
            dirnames[:] = [d for d in dirnames if not d.startswith('.')]
            rel_dir = os.path.relpath(dirpath, self.data_root).replace('\\', '/')
            files = set(filenames)
            for file in filenames:
                stem, ext = os.path.splitext(file)
                if ext != '.png' or not file.startswith(self.file_prefix):
                    continue
                if stem + '.json' not in files:
                    continue
                name = stem if rel_dir == '.' else f'{rel_dir}/{stem}'
                if self.require_predictions and not os.path.exists(self.pred_path(name)):
                    continue
                samples.append(name)
        samples.sort(key=lambda s: (self.get_scene_key(s), self.get_frame_index(s), s))
        return samples

    @staticmethod
    def get_scene_key(sample_name: str) -> str:
        return os.path.dirname(sample_name) or '_root'

    @staticmethod
    def get_frame_index(sample_name: str) -> int:
        """go2_20260818_082435_001184 -> 1184"""
        tail = os.path.basename(sample_name).rsplit('_', 1)[-1]
        return int(tail) if tail.isdigit() else 0

    def image_path(self, sample_name: str) -> str:
        return os.path.join(self.data_root, sample_name + '.png')

    def pred_path(self, sample_name: str) -> str:
        return os.path.join(self.pred_root, sample_name + '_keypoint.json')

    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------
    # Bounding box
    # ------------------------------------------------------------------

    def compute_bbox(self, keypoints_2d: np.ndarray, img_width: int,
                     img_height: int) -> np.ndarray:
        """Padded box around the keypoints, clipped to the image: (x1, y1, x2, y2)."""
        finite = keypoints_2d[np.isfinite(keypoints_2d).all(axis=1)]
        if finite.shape[0] == 0:
            return np.array([0, 0, img_width, img_height], dtype=np.float32)

        x_min, y_min = finite.min(axis=0)
        x_max, y_max = finite.max(axis=0)
        w, h = x_max - x_min, y_max - y_min

        x1 = x_min - w * self.bbox_padding
        x2 = x_max + w * self.bbox_padding
        y1 = y_min - h * self.bbox_pad_top
        y2 = y_max + h * self.bbox_pad_bottom

        # Apply the minimum size before clipping.
        half = self.bbox_min_size / 2
        if x2 - x1 < self.bbox_min_size:
            cx = 0.5 * (x1 + x2)
            x1, x2 = cx - half, cx + half
        if y2 - y1 < self.bbox_min_size:
            cy = 0.5 * (y1 + y2)
            y1, y2 = cy - half, cy + half

        x1 = int(max(0, np.floor(x1)))
        y1 = int(max(0, np.floor(y1)))
        x2 = int(min(img_width, np.ceil(x2)))
        y2 = int(min(img_height, np.ceil(y2)))
        return np.array([x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)], dtype=np.float32)

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _load_prediction(self, sample_name: str) -> Optional[Dict[str, np.ndarray]]:
        if not self.pred_root or not os.path.exists(self.pred_path(sample_name)):
            return None
        with open(self.pred_path(sample_name), 'r') as f:
            points = json.load(f)['keypoints']
        return {
            'pred_keypoints_2d': np.array([p['uv'] for p in points], dtype=np.float32),
            'pred_keypoints_2d_bbox': np.array([p['uv_bbox'] for p in points], dtype=np.float32),
            'pred_confidence': np.array([p['confidence'] for p in points], dtype=np.float32),
        }

    def __getitem__(self, idx: int) -> Dict:
        name = self.samples[idx]
        with open(os.path.join(self.data_root, name + '.json'), 'r') as f:
            anno = json.load(f)
        robot, camera = anno['robot'], anno['camera']

        image = Image.open(self.image_path(name))      # decoded only when cropped
        img_width, img_height = image.size

        # Camera: X_cam = R @ X_world + t
        K = np.array(camera['K'], dtype=np.float32)
        R_wc = np.array(camera['R'], dtype=np.float32)
        t_wc = np.array(camera['t'], dtype=np.float32)

        # Base pose
        translation = np.array(robot['base_pose']['translation_xyz'], dtype=np.float32)
        rotation = np.array(robot['base_pose']['rotation_matrix'], dtype=np.float32)

        # Keypoints
        keypoints_3d = np.array([robot['keypoints_3d'][leg][kp]
                                 for leg in LEG_ORDER for kp in KP_ORDER], dtype=np.float32)
        points_2d = [robot['keypoints_2d'][leg][kp] for leg in LEG_ORDER for kp in KP_ORDER]
        # uv is null when the point is behind the camera
        keypoints_2d = np.array([[np.nan if v is None else v for v in p['uv']]
                                 for p in points_2d], dtype=np.float32)
        visible = np.array([p.get('valid', True) and p.get('in_bounds', True)
                            for p in points_2d], dtype=bool)
        visible &= ((keypoints_2d >= 0) & (keypoints_2d < (img_width, img_height))).all(axis=1)

        joint_angles = np.array([robot['leg_joints'][leg][joint] for leg in LEG_ORDER
                                 for joint in ('hip_roll_rad', 'hip_pitch_rad', 'knee_pitch_rad')],
                                dtype=np.float32)

        bbox = self.compute_bbox(keypoints_2d, img_width, img_height)

        sample = {
            'sample_name': name,
            'scene_key': self.get_scene_key(name),
            'frame_index': self.get_frame_index(name),
            'image_size': np.array([img_width, img_height], dtype=np.int64),
            'intrinsic_matrix': K,
            'translation_cam': (R_wc @ translation + t_wc).astype(np.float32),
            'rotation_cam': (R_wc @ rotation).astype(np.float32),
            'keypoints_3d_cam': ((R_wc @ keypoints_3d.T).T + t_wc).astype(np.float32),
            'keypoints_2d': keypoints_2d,
            'keypoints_2d_bbox': keypoints_2d - bbox[:2],
            'keypoints_visible': visible,
            'joint_angles': joint_angles,
            'bbox': bbox,
            'bbox_size': bbox[2:] - bbox[:2],
        }

        if self.pred_root:
            pred = self._load_prediction(name)
            sample['has_prediction'] = pred is not None
            sample.update(pred or {
                'pred_keypoints_2d': np.zeros((12, 2), dtype=np.float32),
                'pred_keypoints_2d_bbox': np.zeros((12, 2), dtype=np.float32),
                'pred_confidence': np.zeros(12, dtype=np.float32),
            })

        if self.load_bbox_crop:
            crop = image.convert('RGB').crop(tuple(int(v) for v in bbox))
            sample['image_bbox'] = self.transform(crop) if self.transform else crop

        return sample
