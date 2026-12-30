<div align="center">

# 🐾 QuadPose 🤖

**Video-Based 18-DoF 3D Pose Estimation of Articulated Quadruped Robots from an External Monocular Camera**

Seobin Hwang, Ji-Seong Beom, and Yeong-Jun Cho

[![arXiv](https://img.shields.io/badge/arXiv-2610.36599-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.36599)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
[![License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/Data%20%26%20Weights-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/18VTSGyu8Ykhf9_8PlUSK5t7r-eoi0p6-)

<img src="assets/teaser.png" width="100%" alt="QuadPose results on real Go2 video">

</div>

*Selected frames from real Go2 video. 🟢 Ground truth, 🟠 QuadPose. Left: projected onto the image. Right: seen from the side. These are among the best frames. The median ADD over all 7,585 real frames is 19.1 cm (see [Results](#-results)).*

QuadPose estimates the full 3D state of a quadruped robot from the video of one external RGB camera: the 6-DoF base pose and the 12 leg joint angles, in metric scale and in the camera frame. The repository also covers **QuadSyn**, a synthetic video benchmark for Boston Dynamics Spot and Unitree Go2, and a real-world Go2 evaluation set with 3D ground truth.

## 💡 How it works

| Stage | Input | Output | Network |
|---|---|---|---|
| 1️⃣ 2D keypoint detector | Robot crop (448 x 448) | 12 keypoints | ResNet-50 + Transformer, skeleton-aware attention, SimCC head |
| 2️⃣ JointNet | 12 keypoints | 12 joint angles | MLP, frozen during Stage 3 |
| 3️⃣ Temporal pose estimator | Keypoints of 5 frames, joint angles, camera intrinsics `K` | Base pose and 12 3D keypoints | Temporal convolution, weighted pooling, forward kinematics |

For Go2, a final **position fitting** step moves the predicted robot so that its projection agrees with the predicted 2D keypoints. The rotation and the joint angles stay fixed, so only the three position values are solved, by linear least squares. It has no learned or tuned value.

The method needs the camera intrinsics `K`, the link lengths of the robot (from its URDF), and a 2D bounding box of the robot in each frame. The 5-frame window is centered on the target frame, so online use waits for two future frames.

## 🚦 Release status

| Item | Status |
|---|---|
| Go2 code (training, evaluation) | ✅ Available |
| Go2 weights | ✅ Available |
| Spot code and weights | 🚧 In preparation |
| Go2 data: synthetic (`go2_syn`) and real (`go2_real`) | ✅ Available |
| Spot data: synthetic (`spot_syn`) | 🚧 In preparation |

Weights and data are in this [Google Drive folder](https://drive.google.com/drive/folders/18VTSGyu8Ykhf9_8PlUSK5t7r-eoi0p6-).

## 📁 Repository structure

```
QuadPose/
├─ README.md
├─ assets/       Images of this README
├─ configs/      Data splits and training settings
├─ quadpose/     Networks, data loaders, forward kinematics
├─ train/        Training scripts for Stages 1, 2, and 3
├─ test/         Evaluation on synthetic and real data
└─ baselines/    Settings of the compared methods
```

## 🛠️ Installation

```bash
git clone https://github.com/kkanuseobin/QuadPose.git
cd QuadPose
conda create -n quadpose python=3.10 -y
conda activate quadpose
# Install PyTorch and torchvision for your CUDA version first: https://pytorch.org
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1), and torchvision 0.20.1.

## 📦 Weights and data

Download the files from the [Google Drive folder](https://drive.google.com/drive/folders/18VTSGyu8Ykhf9_8PlUSK5t7r-eoi0p6-) into the repository root, check them, and unzip them there:

```bash
sha256sum -c checksums.txt --ignore-missing
unzip weights_go2.zip
unzip go2_syn.zip     # synthetic Go2, for training and evaluation
unzip go2_real.zip    # real Go2, for evaluation only
```

The archives already contain the `weights/` and `data/` folders, so the files end up as follows:

```
QuadPose/
├─ weights/
│  ├─ checksums_go2.txt
│  └─ go2/
│     ├─ stage1_keypoint.pth    136.0 MB
│     ├─ stage2_joint.pth         2.2 MB
│     └─ stage3_pose.pth          6.3 MB
└─ data/
   ├─ spot_syn/                   (in preparation)
   ├─ go2_syn/
   │  ├─ go2syn/bg_01/scene_01/   go2_*.png, go2_*.json
   │  └─ quad/081_quad_go2+_01/   go2_*.png, go2_*.json
   └─ go2_real/
      └─ <scene>/                 go2_*.png, go2_*.json
```

### 🗂️ Datasets

| Set | Robot | Scenes | Train | Val | Test |
|---|---|---:|---:|---:|---:|
| `spot_syn` | Spot, synthetic | 52 | 35,700 | 9,996 | 6,000 |
| `go2_syn` | Go2, synthetic | 150 | 42,523 | 7,275 | 6,099 |
| `go2_real` | Go2, real | 10 | - | - | 7,585 |

Images are 1280 x 720 at 30 FPS. The synthetic data is rendered with NVIDIA Isaac Sim and split by scene. The real set covers ten scenes at six indoor and outdoor locations, in 26 continuous segments of 138 to 602 frames. It is used only for evaluation.

<img src="assets/real_scenes.jpg" width="100%" alt="Five of the ten real Go2 scenes">

*Five of the ten real scenes.*

### 🏷️ Annotation format

Each image has a JSON file with the same name. The Go2 files contain the following fields. Lengths are in meters and angles are in radians.

| Field | Content |
|---|---|
| `image.width`, `image.height`, `image.frame_number` | Image size and frame index |
| `camera.K` | 3 x 3 intrinsics |
| `camera.R`, `camera.t` | World to camera: `X_cam = R @ X_world + t` |
| `robot.base_pose` | `translation_xyz`, `rotation_matrix`, `quaternion_wxyz` (world frame) |
| `robot.leg_joints.<leg>` | `hip_roll_rad`, `hip_pitch_rad`, `knee_pitch_rad` |
| `robot.keypoints_3d.<leg>.<point>` | `[x, y, z]` (world frame) |
| `robot.keypoints_2d.<leg>.<point>` | `uv` (pixels), `depth`, `valid`, `in_bounds` |

- `<leg>`: `front_left`, `front_right`, `rear_left`, `rear_right`
- `<point>`: `shoulder`, `knee`, `foot`

Arrays follow this order: the four legs, and within each leg the three points or the three joints.

## 🏋️ Training (Go2)

These are the settings of the released Go2 model. One GPU is enough. Each platform is trained separately.

**Stage 1: 2D keypoint detector**

```bash
python train/train_04_go2.py \
  --data_root ./data/go2_syn --split_file ./configs/go2_full_splits.json \
  --checkpoint_dir ./checkpoints/go2_keypoint \
  --batch_size 64 --epochs 100 --lr 1e-4 --weight_decay 1e-4 \
  --num_workers 4 --eval_stride 1 --seed 42
```

The script saves two checkpoints. Use `best_model_l1.pth`, which has the lowest L1 error on the validation split.

**Stage 2: JointNet**

```bash
python train/train_joints_go2.py \
  --data_root ./data/go2_syn --split_file ./configs/go2_full_splits.json \
  --checkpoint_dir ./checkpoints/go2_joint \
  --batch_size 256 --epochs 100 --lr 1e-3 --weight_decay 1e-4 \
  --num_workers 4 --eval_stride 1 --seed 42
```

**Stage 3: temporal pose estimator** (JointNet stays frozen)

```bash
python train/train_pose_07_go2.py \
  --data_root ./data/go2_syn --split_file ./configs/go2_full_splits.json \
  --joint_checkpoint ./checkpoints/go2_joint/best_model.pth \
  --epochs 150 --batch_size 64 --lr 1e-3 --weight_decay 1e-4 \
  --scheduler cosine_finetune --warmup_epochs 5 --cosine_epochs 100 --finetune_lr 1e-5 \
  --num_workers 4 --eval_stride 1 --seed 42 \
  --output_dir ./outputs/go2_pose
```

For Go2, Stages 2 and 3 are trained on ground-truth 2D keypoints, so they do not have to wait for Stage 1. At test time they receive the keypoints predicted by Stage 1. To train JointNet on predicted keypoints instead, run `train/predict_keypoints_go2.py` and pass `--use_predicted_keypoints --pred_root <folder>` to Stage 2.

To evaluate your own model, copy the Stage 1 and Stage 3 checkpoints (`best_model_l1.pth` and `checkpoints/best.pth`) to one folder as `stage1_keypoint.pth` and `stage3_pose.pth`, and pass it as `--weights`.

## 🧪 Evaluation

```bash
# Synthetic Go2, test split
python test/eval_go2.py --data_root ./data/go2_syn --split_file ./configs/go2_full_splits.json --weights ./weights/go2

# Real Go2
python test/eval_go2.py --data_root ./data/go2_real --weights ./weights/go2 --map_intrinsics
```

The script prints the PCK, ADD, and AUC of the [Results](#-results) tables and saves the metrics, the scores of each scene, and the predictions to `./outputs/eval_go2`. The "QuadPose + GT joints" row needs OpenCV. Add `--no_position_fit` to turn the position fitting off.

### 📷 Using another camera

The Go2 model was trained with one camera (`fx = fy = 1108.5`, `cx = 640`, `cy = 360`, 1280 x 720). ⚠️ **For a camera with a different focal length, map the 2D keypoints to the training intrinsics before Stage 3.** Without this step the estimated distance is wrong: on the real Go2 set (`fx = 905.9`) the median ADD of Stage 3 is 118.6 cm without the mapping and 32.3 cm with it (19.1 cm after the position fitting).

```python
from quadpose.camera import K_TRAIN, map_to_training_camera

uv_mapped = map_to_training_camera(uv, K)   # uv: (..., 2) undistorted pixels, K: 3 x 3 intrinsics of your camera
```

Pass the mapped keypoints together with `K_TRAIN` to Stage 3, and compute the bounding box from the mapped keypoints. The output is still the metric pose in the frame of your camera. The position fitting (`quadpose/fitting.py`) then takes the original pixels and the intrinsics of your camera. Remove lens distortion first.

## 📊 Results

The numbers below follow the revised manuscript, so some of them differ from [arXiv v1](https://arxiv.org/abs/2610.36599).

PCK is the percentage of 2D keypoints within a pixel threshold. ADD is the mean 3D distance over the 12 keypoints. For the two Go2 tables, PCK AUC is computed over 0 to 30 px and ADD AUC over 0 to 30 cm, and missed keypoints and unsolved frames count as failures.

### 🌍 Real Go2 (7,585 frames, trained only on synthetic data)

| Method | PCK@2.5 | PCK@5 | PCK@10 | PCK AUC | ADD@10 cm | ADD AUC | ADD median (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Joint angles predicted* | | | | | | | |
| RoboPEPP | 44.4 | 63.7 | 75.8 | 74.2 | 7.4 | 11.4 | 56.9 |
| **QuadPose** | **65.0** | **86.8** | **94.8** | **89.6** | **27.2** | **37.1** | **19.1** |
| QuadPose, without position fitting | 65.0 | 86.8 | 94.8 | 89.6 | 9.6 | 19.5 | 32.3 |
| *Ground-truth joint angles given* | | | | | | | |
| SGTAPose | 0.9 | 2.1 | 3.6 | 4.3 | 1.6 | 1.8 | - |
| DREAM | 32.0 | 64.7 | 81.5 | 74.6 | 30.0 | 40.2 | 17.6 |
| RoboPEPP + GT joints | 44.4 | 63.7 | 75.8 | 74.2 | 40.7 | 45.0 | 13.8 |
| **QuadPose + GT joints** | **65.0** | **86.8** | **94.8** | **89.6** | **57.2** | **61.8** | **8.3** |

- QuadPose and RoboPEPP use ground-truth boxes. DREAM and SGTAPose use full images.
- "+ GT joints" solves PnP between the 2D keypoints of the method and the 3D keypoints given by the ground-truth joint angles, as DREAM does.
- QuadPose uses the intrinsics mapping and the position fitting described above.
- SGTAPose is run without its optional pose refinement. It solves fewer than half of the frames, so its median is undefined.

**2D keypoints (selected frames).** Green circles have a radius of 5 px. Orange dots are predictions within 5 px, and red crosses are larger errors.

<img src="assets/real_2d.png" width="100%" alt="2D keypoint comparison on real Go2 video">

<details>
<summary>🔍 <b>3D pose comparison (one selected frame per scene)</b></summary>

Green is the ground truth and orange is the estimate, projected onto the image (left) and seen from the side with depth on the horizontal axis (right). These frames were selected for the low error of QuadPose ("Ours"), so see the table for the average case. SGTAPose is not shown because it solves only 13.8% of the frames.

<img src="assets/real_3d.png" width="100%" alt="3D pose comparison on real Go2 video">

</details>

### 🐕 Synthetic Go2 (6,099 test frames)

| Method | PCK@2.5 | PCK@5 | PCK@10 | PCK AUC | ADD@10 cm | ADD AUC | ADD median (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGTAPose (GT joints) | 24.5 | 39.3 | 48.0 | 46.1 | 18.1 | 20.9 | 404 |
| DREAM (GT joints) | 54.0 | 78.4 | 85.4 | 79.5 | 42.1 | 47.4 | 13.5 |
| RoboPEPP | 72.0 | 87.8 | 95.3 | 90.9 | 42.5 | 50.4 | 12.3 |
| **QuadPose** | **94.9** | **98.0** | **99.4** | **97.5** | **58.7** | **63.7** | **7.8** |
| QuadPose, without position fitting | 94.9 | 98.0 | 99.4 | 97.5 | 55.8 | 58.4 | 8.4 |

The input conditions are the same as in the real Go2 table.

### 🐕‍🦺 Synthetic Spot (6,000 test frames)

| Method | PCK@2.5 | PCK@5 | PCK@10 | ADD@10 cm | ADD median (cm) |
|---|---:|---:|---:|---:|---:|
| DREAM | 24.5 | 75.6 | 98.5 | 19.1 | 31.9 |
| YOLOv8-pose | 70.4 | 92.5 | 99.0 | - | - |
| SGTAPose | 86.6 | 96.6 | 99.2 | 52.1 | 9.3 |
| RoboPEPP | 70.5 | 86.8 | 96.1 | 23.6 | 14.0 |
| **QuadPose** | **92.2** | **97.6** | **99.6** | **69.5** | **6.7** |

The mean joint-angle error of QuadPose on Spot is 3.65°. The Spot results do not use the position fitting.

### ⚡ Speed

Measured on one NVIDIA H200 GPU with batch size 1 and 1280 x 720 input, from the image in memory to the final pose. Box detection is not included unless stated.

| Method | Latency (ms) | FPS | Parameters |
|---|---:|---:|---:|
| **QuadPose** | **12.93** | **77.4** | 35.4M |
| QuadPose + RT-DETR-L box detector | 25.20 | 39.7 | 68.3M |
| RoboPEPP | 15.49 | 64.6 | 115.9M |
| SGTAPose | 31.61 | 31.6 | 59.9M |
| DREAM | 66.01 | 15.2 | 22.4M |

The position fitting is not included. It takes 0.03 ms per frame on a CPU. Waiting for two future frames adds about 67 ms at 30 FPS.

## 🥊 Baselines

We retrained the compared methods on the same synthetic data. [`baselines/`](baselines/README.md) lists our settings. Please get the code from the original repositories and follow their licenses.

- DREAM: https://github.com/NVlabs/DREAM
- SGTAPose: https://github.com/Nimolty/SGTAPose
- RoboPEPP: https://github.com/raktimgg/RoboPEPP

## 🚧 Limitations

- Each robot needs its own model. Transfer to an unseen robot has not been tested.
- On real video, most of the remaining 3D error is along the viewing direction. The 2D keypoints transfer better than the depth.
- The reported accuracy uses ground-truth boxes. In practice the boxes come from a detector.

## 📝 Citation

The paper is on [arXiv](https://arxiv.org/abs/2610.36599), and a revised version is under review. Please cite:

```bibtex
@misc{hwang2026quadpose,
  title         = {Camera-to-Quadruped Robot Pose Estimation from Sequential Images},
  author        = {Hwang, Seobin and Beom, Ji-Seong and Cho, Yeong-Jun},
  year          = {2026},
  eprint        = {2610.36599},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.36599}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE). The data has its own terms, given in `LICENSE.txt` in the Google Drive folder.
