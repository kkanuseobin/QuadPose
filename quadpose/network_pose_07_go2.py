"""
Stage 3: temporal pose estimator for Unitree Go2.

Per-frame features -> temporal convolution and weighted pooling over T frames
-> base pose of the center frame -> forward kinematics with the joint angles of JointNet.

Kinematic chain of each leg (offsets from the Go2 URDF):
  base -> hip joint (roll) -> thigh joint (pitch) -> calf joint (pitch) -> foot
The keypoints are the thigh joint ("shoulder"), the calf joint ("knee"), and the foot.
Leg order: front left, front right, rear left, rear right.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================================================================
# Differentiable Forward Kinematics, Unitree Go2
# ========================================================================

class DifferentiableFK(nn.Module):
    """Go2 forward kinematics from URDF."""

    def __init__(self):
        super().__init__()
        # base → hip_joint (4, 3)
        self.register_buffer('hip_x_offsets', torch.tensor([
            [0.1934,  0.0465, 0.0],   # FL
            [0.1934, -0.0465, 0.0],   # FR
            [-0.1934,  0.0465, 0.0],  # RL
            [-0.1934, -0.0465, 0.0],  # RR
        ], dtype=torch.float32))
        # hip_joint → thigh_joint (4, 3)
        self.register_buffer('hip_y_offsets', torch.tensor([
            [0.0,  0.0955, 0.0],   # FL
            [0.0, -0.0955, 0.0],   # FR
            [0.0,  0.0955, 0.0],   # RL
            [0.0, -0.0955, 0.0],   # RR
        ], dtype=torch.float32))
        # thigh_joint → calf_joint (thigh length 0.213), identical for all legs
        self.register_buffer('knee_offsets', torch.tensor([
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
        ], dtype=torch.float32))
        # calf_joint → foot (calf length 0.213), identical for all legs
        self.register_buffer('foot_offsets', torch.tensor([
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
            [0.0, 0.0, -0.213],
        ], dtype=torch.float32))

    def _rot_x(self, angle):
        c, s = torch.cos(angle), torch.sin(angle)
        if angle.dim() == 1:
            B = angle.shape[0]
            R = torch.zeros(B, 3, 3, device=angle.device, dtype=angle.dtype)
            R[:, 0, 0] = 1.0; R[:, 1, 1] = c; R[:, 1, 2] = -s
            R[:, 2, 1] = s; R[:, 2, 2] = c
        else:
            B, N = angle.shape
            R = torch.zeros(B, N, 3, 3, device=angle.device, dtype=angle.dtype)
            R[:, :, 0, 0] = 1.0; R[:, :, 1, 1] = c; R[:, :, 1, 2] = -s
            R[:, :, 2, 1] = s; R[:, :, 2, 2] = c
        return R

    def _rot_y(self, angle):
        c, s = torch.cos(angle), torch.sin(angle)
        B, N = angle.shape
        R = torch.zeros(B, N, 3, 3, device=angle.device, dtype=angle.dtype)
        R[:, :, 0, 0] = c; R[:, :, 0, 2] = s; R[:, :, 1, 1] = 1.0
        R[:, :, 2, 0] = -s; R[:, :, 2, 2] = c
        return R

    def forward(self, body_translation, body_rotation, joint_angles):
        B = body_translation.shape[0]
        angles = joint_angles.reshape(B, 4, 3)
        hx, hy, kn = angles[:, :, 0], angles[:, :, 1], angles[:, :, 2]

        # base → hip_joint
        offsets = self.hip_x_offsets.unsqueeze(0).expand(B, -1, -1)
        p_hx = body_translation.unsqueeze(1) + torch.einsum('blj,bij->bli', offsets, body_rotation)
        R_hx = self._rot_x(hx)
        R_be = body_rotation.unsqueeze(1).expand(B, 4, 3, 3)
        R_hip_x = torch.matmul(R_be, R_hx)

        # hip_joint → thigh_joint  (== "shoulder" keypoint)
        hy_off = self.hip_y_offsets.unsqueeze(0).expand(B, -1, -1)
        p_sh = p_hx + torch.einsum('blij,blj->bli', R_hip_x, hy_off)
        R_hy = self._rot_y(hy)
        R_hip_y = torch.matmul(R_hip_x, R_hy)

        # thigh_joint → calf_joint  (== "knee" keypoint)
        kn_off = self.knee_offsets.unsqueeze(0).expand(B, -1, -1)
        p_kn = p_sh + torch.einsum('blij,blj->bli', R_hip_y, kn_off)
        R_kn_mat = self._rot_y(kn)
        R_knee = torch.matmul(R_hip_y, R_kn_mat)

        # calf_joint → foot
        ft_off = self.foot_offsets.unsqueeze(0).expand(B, -1, -1)
        p_ft = p_kn + torch.einsum('blij,blj->bli', R_knee, ft_off)

        kpts_3d = torch.stack([p_sh, p_kn, p_ft], dim=2).reshape(B, 12, 3)
        return {
            'keypoints_3d': kpts_3d,
            'shoulder_positions': p_sh,
            'knee_positions': p_kn,
            'foot_positions': p_ft,
        }


# ========================================================================
# Utility Functions
# ========================================================================

def rotation_6d_to_matrix(rot_6d):
    a1, a2 = rot_6d[:, 0:3], rot_6d[:, 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rotation_6d(R):
    return R[:, :, :2].reshape(-1, 6)


def compute_bbox_features(keypoints_2d):
    mn = keypoints_2d.min(dim=-2)[0]; mx = keypoints_2d.max(dim=-2)[0]
    w = mx[..., 0] - mn[..., 0]; h = mx[..., 1] - mn[..., 1]
    return torch.stack([w, h, w * h, w / (h + 1e-6)], dim=-1)


def compute_bone_features(keypoints_2d):
    # (shoulder→knee) ×4 then (knee→foot) ×4, indices in FL,FR,RL,RR order
    pairs = [(0, 1), (3, 4), (6, 7), (9, 10),
             (1, 2), (4, 5), (7, 8), (10, 11)]
    return torch.stack([
        torch.norm(keypoints_2d[..., b, :] - keypoints_2d[..., a, :], dim=-1)
        for a, b in pairs
    ], dim=-1)


def normalize_features(features, image_size=(720, 1280)):
    H, W = image_size
    return features / np.sqrt(H ** 2 + W ** 2)


# ========================================================================
# Joint angle predictor (JointNet, same layers as network_joints_01.py)
# ========================================================================

class JointAnglePredictor(nn.Module):
    def __init__(self, input_dim=24, output_dim=12,
                 hidden_dims=[256, 512, 512, 256],
                 dropout=0.1, use_batchnorm=True, normalize_input=True):
        super().__init__()
        self.normalize_input = normalize_input
        layers = []
        prev_dim = input_dim
        for hd in hidden_dims:
            layers.append(nn.Linear(prev_dim, hd))
            if use_batchnorm: layers.append(nn.BatchNorm1d(hd))
            layers.append(nn.ReLU(True))
            if dropout > 0: layers.append(nn.Dropout(dropout))
            prev_dim = hd
        layers.append(nn.Linear(prev_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, keypoints_2d_bbox, bbox_size):
        B = keypoints_2d_bbox.shape[0]
        x = keypoints_2d_bbox.reshape(B, -1)
        if self.normalize_input and bbox_size is not None:
            bw, bh = bbox_size[:, 0:1], bbox_size[:, 1:2]
            xc, yc = x[:, 0::2] / bw, x[:, 1::2] / bh
            x = torch.stack([xc, yc], dim=2).reshape(B, -1) * 2 - 1
        return self.mlp(x)


# ========================================================================
# Per-Frame Feature Backbone
# ========================================================================

class PerFrameBackbone(nn.Module):
    """Input 60-dim (K^-1 2D 36 + joints 12 + bbox 4 + bone 8) → 256-dim."""

    def __init__(self, hidden_dims=[256, 512, 512, 256], dropout=0.1):
        super().__init__()
        input_dim = 36 + 12 + 4 + 8
        layers = []
        prev_dim = input_dim
        for hd in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hd),
                nn.LayerNorm(hd),
                nn.ReLU(True),
                nn.Dropout(dropout),
            ])
            prev_dim = hd
        self.backbone = nn.Sequential(*layers)
        self.feature_dim = prev_dim

    def forward(self, kpts_2d_norm, joint_angles, bbox_feat, bone_feat):
        B = kpts_2d_norm.shape[0]
        x = torch.cat([
            kpts_2d_norm.reshape(B, -1),
            joint_angles,
            bbox_feat,
            bone_feat,
        ], dim=-1)
        return self.backbone(x)


# ========================================================================
# Temporal Fusion
# ========================================================================

class TemporalConvFusion(nn.Module):
    """(B, T, C) → (B, C) via 1D conv over time + attention pooling."""

    def __init__(self, feature_dim=256, window_size=5):
        super().__init__()
        self.window_size = window_size
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.ReLU(True),
        )
        self.attn = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, features):
        x = features.transpose(1, 2)
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)
        x = x + features
        attn_weights = F.softmax(self.attn(x).squeeze(-1), dim=-1)
        return torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)


class TemporalTransformerFusion(nn.Module):
    """(B, T, C) → (B, C), center-frame output of a small Transformer."""

    def __init__(self, feature_dim=256, window_size=5,
                 nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.window_size = window_size
        self.pos_embed = nn.Parameter(torch.randn(1, window_size, feature_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=nhead,
            dim_feedforward=feature_dim * 2, dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.center_idx = window_size // 2

    def forward(self, features):
        x = features + self.pos_embed[:, :features.shape[1], :]
        x = self.transformer(x)
        return x[:, self.center_idx, :]


# ========================================================================
# Body Pose Predictor with Temporal Fusion
# ========================================================================

class TemporalBodyPosePredictor(nn.Module):
    def __init__(self, hidden_dims=[256, 512, 512, 256], dropout=0.1,
                 window_size=5, fusion_type='conv'):
        super().__init__()
        self.window_size = window_size
        self.center_idx = window_size // 2

        self.backbone = PerFrameBackbone(hidden_dims=hidden_dims, dropout=dropout)
        feat_dim = self.backbone.feature_dim

        if fusion_type == 'conv':
            self.temporal_fusion = TemporalConvFusion(feat_dim, window_size)
        elif fusion_type == 'transformer':
            self.temporal_fusion = TemporalTransformerFusion(feat_dim, window_size)
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        self.translation_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(True), nn.Linear(128, 3))
        # Start from a depth of 3 m
        nn.init.constant_(self.translation_head[-1].bias[2], 3.0)

        self.rotation_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(True), nn.Linear(128, 6))

    def forward(self, per_frame_inputs):
        frame_features = []
        for kpts, joints, bbox, bone in per_frame_inputs:
            frame_features.append(self.backbone(kpts, joints, bbox, bone))
        features = torch.stack(frame_features, dim=1)

        fused = self.temporal_fusion(features)

        translation = self.translation_head(fused)
        rotation_6d = self.rotation_head(fused)
        rotation = rotation_6d_to_matrix(rotation_6d)

        return {
            'translation': translation,
            'rotation': rotation,
            'rotation_6d': rotation_6d,
            'frame_features': features,
        }


# ========================================================================
# Full model
# ========================================================================

class Go2PoseNetV07(nn.Module):
    """Per-frame features, temporal fusion, and forward kinematics."""

    def __init__(self, joint_predictor_config=None, body_predictor_config=None,
                 image_size=(720, 1280), window_size=5, fusion_type='conv'):
        super().__init__()
        self.image_size = image_size
        self.window_size = window_size
        self.center_idx = window_size // 2

        jp = joint_predictor_config or {}
        self.joint_predictor = JointAnglePredictor(
            input_dim=jp.get('input_dim', 24),
            output_dim=jp.get('output_dim', 12),
            hidden_dims=jp.get('hidden_dims', [256, 512, 512, 256]),
            dropout=jp.get('dropout', 0.1),
            use_batchnorm=jp.get('use_batchnorm', True),
            normalize_input=jp.get('normalize_input', True),
        )

        bp = body_predictor_config or {}
        self.body_predictor = TemporalBodyPosePredictor(
            hidden_dims=bp.get('hidden_dims', [256, 512, 512, 256]),
            dropout=bp.get('dropout', 0.1),
            window_size=window_size,
            fusion_type=fusion_type,
        )

        self.fk = DifferentiableFK()

    def load_joint_predictor(self, checkpoint_path, strict=True):
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        state_dict = ckpt.get('model_state_dict', ckpt)
        self.joint_predictor.load_state_dict(state_dict, strict=strict)
        print(f"✅ Loaded joint predictor from {checkpoint_path}")

    def freeze_joint_predictor(self):
        for p in self.joint_predictor.parameters():
            p.requires_grad = False
        self.joint_predictor.eval()
        print("🔒 Joint predictor frozen")

    def unfreeze_joint_predictor(self):
        for p in self.joint_predictor.parameters():
            p.requires_grad = True
        self.joint_predictor.train()
        print("🔓 Joint predictor unfrozen")

    def normalize_keypoints_2d(self, keypoints_2d, K):
        B, N, _ = keypoints_2d.shape
        if K.dim() == 2:
            K = K.unsqueeze(0).expand(B, -1, -1)
        ones = torch.ones(B, N, 1, device=keypoints_2d.device, dtype=keypoints_2d.dtype)
        kpts_homo = torch.cat([keypoints_2d, ones], dim=-1)
        K_inv = torch.inverse(K)
        return torch.bmm(K_inv, kpts_homo.transpose(1, 2)).transpose(1, 2)

    def project_3d_to_2d(self, keypoints_3d, K):
        B, N, _ = keypoints_3d.shape
        if K.dim() == 2:
            K = K.unsqueeze(0).expand(B, -1, -1)
        proj = torch.bmm(K, keypoints_3d.transpose(1, 2)).transpose(1, 2)
        z = proj[:, :, 2:3].clamp(min=1e-6)
        return proj[:, :, :2] / z

    def _prepare_frame_input(self, kpts_2d, K, kpts_2d_bbox, bbox_size):
        joint_angles = self.joint_predictor(kpts_2d_bbox, bbox_size)
        kpts_2d_norm = self.normalize_keypoints_2d(kpts_2d, K)
        bbox_feat = normalize_features(compute_bbox_features(kpts_2d), self.image_size)
        bone_feat = normalize_features(compute_bone_features(kpts_2d), self.image_size)
        return kpts_2d_norm, joint_angles, bbox_feat, bone_feat

    def forward(self, keypoints_2d_seq, K_seq, keypoints_2d_bbox_seq, bbox_size_seq):
        """
        Args:
            keypoints_2d_seq: (B, T, 12, 2) image pixels
            K_seq: (B, 3, 3) or (B, T, 3, 3) intrinsics
            keypoints_2d_bbox_seq: (B, T, 12, 2) pixels relative to the box corner
            bbox_size_seq: (B, T, 2) box width and height
        Returns the pose of the center frame in the camera frame, in meters.
        """
        B, T = keypoints_2d_seq.shape[:2]
        assert T == self.window_size, f"Expected T={self.window_size}, got {T}"

        if K_seq.dim() == 3:
            K_seq = K_seq.unsqueeze(1).expand(B, T, 3, 3)

        per_frame_inputs = []
        all_joint_angles = []
        for t in range(T):
            kpts_norm, joints, bbox_f, bone_f = self._prepare_frame_input(
                keypoints_2d_seq[:, t], K_seq[:, t],
                keypoints_2d_bbox_seq[:, t], bbox_size_seq[:, t])
            per_frame_inputs.append((kpts_norm, joints, bbox_f, bone_f))
            all_joint_angles.append(joints)

        body_output = self.body_predictor(per_frame_inputs)

        center_joints = all_joint_angles[self.center_idx]
        center_K = K_seq[:, self.center_idx]
        center_kpts_2d = keypoints_2d_seq[:, self.center_idx]

        fk_output = self.fk(
            body_translation=body_output['translation'],
            body_rotation=body_output['rotation'],
            joint_angles=center_joints,
        )
        kpts_3d_cam = fk_output['keypoints_3d']
        kpts_2d_reproj = self.project_3d_to_2d(kpts_3d_cam, center_K)

        return {
            'joint_angles': center_joints,
            'joint_angles_for_fk': center_joints,
            'body_translation': body_output['translation'],
            'body_rotation': body_output['rotation'],
            'body_rotation_6d': body_output['rotation_6d'],
            'keypoints_3d_cam': kpts_3d_cam,
            'keypoints_2d_reproj': kpts_2d_reproj,
            'shoulder_positions': fk_output['shoulder_positions'],
            'knee_positions': fk_output['knee_positions'],
            'foot_positions': fk_output['foot_positions'],
            'keypoints_2d_normalized': self.normalize_keypoints_2d(center_kpts_2d, center_K),
            'bbox_features': normalize_features(
                compute_bbox_features(center_kpts_2d), self.image_size),
            'bone_features': normalize_features(
                compute_bone_features(center_kpts_2d), self.image_size),
        }


def load_pose_estimator(checkpoint_path, device='cpu'):
    """The released Stage 3 model with trained weights, in eval mode. It contains the frozen JointNet."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = Go2PoseNetV07()
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    return model.to(device).eval()


# ========================================================================
# Loss
# ========================================================================

class Go2PoseLossV07(nn.Module):
    def __init__(self, w_joint=0.1, w_3d=100.0, w_reproj=0.1,
                 w_trans=10.0, w_rot=1.0,
                 hard_mining_ratio=0.3, hard_mining_weight=3.0):
        super().__init__()
        self.w_joint = w_joint
        self.w_3d = w_3d
        self.w_reproj = w_reproj
        self.w_trans = w_trans
        self.w_rot = w_rot
        self.hard_mining_ratio = hard_mining_ratio
        self.hard_mining_weight = hard_mining_weight

    def geodesic_loss(self, R_pred, R_gt):
        R_diff = torch.bmm(R_pred.transpose(1, 2), R_gt)
        trace = R_diff[:, 0, 0] + R_diff[:, 1, 1] + R_diff[:, 2, 2]
        cos_angle = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        return torch.acos(cos_angle).mean()

    def forward(self, pred, gt_joint_angles, gt_keypoints_3d,
                gt_keypoints_2d, gt_translation, gt_rotation):
        B = gt_keypoints_3d.shape[0]

        diff_3d = pred['keypoints_3d_cam'] - gt_keypoints_3d
        per_sample_3d = torch.norm(diff_3d, dim=-1).mean(dim=-1)

        k = max(1, int(B * self.hard_mining_ratio))
        _, hard_idx = torch.topk(per_sample_3d, k)
        weights = torch.ones(B, device=per_sample_3d.device)
        weights[hard_idx] = self.hard_mining_weight
        weights = weights / weights.mean()

        loss_joint = F.l1_loss(pred['joint_angles'], gt_joint_angles)
        loss_3d = (per_sample_3d * weights).mean()

        diff_2d = pred['keypoints_2d_reproj'] - gt_keypoints_2d
        per_sample_reproj = torch.norm(diff_2d, dim=-1).mean(dim=-1)
        loss_reproj = (per_sample_reproj * weights).mean()

        loss_trans = F.l1_loss(pred['body_translation'], gt_translation)
        loss_rot = self.geodesic_loss(pred['body_rotation'], gt_rotation)

        total = (self.w_joint * loss_joint + self.w_3d * loss_3d +
                 self.w_reproj * loss_reproj + self.w_trans * loss_trans +
                 self.w_rot * loss_rot)

        mpjpe = per_sample_3d.mean() * 1000.0
        reproj_error = torch.norm(diff_2d, dim=-1).mean()
        joint_mae = torch.abs(pred['joint_angles'] - gt_joint_angles).mean() * (180.0 / np.pi)
        trans_cm = F.l1_loss(pred['body_translation'], gt_translation,
                             reduction='none').sum(dim=-1).mean() * 100.0

        return {
            'loss': total, 'loss_joint': loss_joint, 'loss_3d': loss_3d,
            'loss_reproj': loss_reproj, 'loss_trans': loss_trans, 'loss_rot': loss_rot,
            'mpjpe': mpjpe, 'reproj_error': reproj_error,
            'joint_mae_deg': joint_mae, 'trans_error_cm': trans_cm,
        }
