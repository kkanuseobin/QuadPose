"""
Stage 1: 2D keypoint detector.

ResNet features -> Transformer encoder -> one learnable query per keypoint
-> attention along the robot skeleton -> SimCC heads (one 1D distribution per axis).

Keypoint order: front left, front right, rear left, rear right leg, and within each
leg shoulder, knee, foot. The skeleton is the same for Spot and Go2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ============================================================================
# Skeleton
# ============================================================================

# Keypoint indices (12 keypoints total):
# 0, 3, 6, 9: shoulders (FL, FR, RL, RR)
# 1, 4, 7, 10: knees (FL, FR, RL, RR)
# 2, 5, 8, 11: feet (FL, FR, RL, RR)
#
# Structure (top view):
#    0(FL) -------- 3(FR)
#     |              |
#     1              4      (knees)
#     |              |
#     2              5      (feet)
#
#     6              9
#     |              |
#     7              10     (knees)
#     |              |
#     8              11     (feet)
#    6(RL) -------- 9(RR)

SKELETON = [
    # Each leg chain: shoulder → knee → foot
    (0, 1), (1, 2),   # Leg 1 (FL)
    (3, 4), (4, 5),   # Leg 2 (FR)
    (6, 7), (7, 8),   # Leg 3 (RL)
    (9, 10), (10, 11), # Leg 4 (RR)

    # Shoulders connected in square (body frame)
    (0, 3),   # FL - FR (front)
    (3, 9),   # FR - RR (right)
    (9, 6),   # RR - RL (rear)
    (6, 0),   # RL - FL (left)
]


def create_adjacency_matrix(skeleton, num_keypoints, bidirectional=True):
    """
    Create adjacency matrix from skeleton definition

    Args:
        skeleton: List of (parent, child) tuples
        num_keypoints: Total number of keypoints
        bidirectional: If True, add reverse edges (undirected graph)

    Returns:
        adj_matrix: (num_keypoints, num_keypoints) boolean tensor
                    True for connected, False for disconnected
    """
    adj_matrix = torch.zeros(num_keypoints, num_keypoints, dtype=torch.bool)

    for parent, child in skeleton:
        adj_matrix[parent, child] = True
        if bidirectional:
            adj_matrix[child, parent] = True

    # Self-connections (each keypoint connects to itself)
    adj_matrix.fill_diagonal_(True)

    return adj_matrix


def adjacency_to_attention_mask(adj_matrix):
    """
    Convert adjacency matrix to attention mask

    Args:
        adj_matrix: (num_kpts, num_kpts) boolean tensor

    Returns:
        attn_mask: (num_kpts, num_kpts) float tensor
                   0.0 for connected, -inf for disconnected
    """
    # PyTorch MultiheadAttention uses additive mask
    # 0.0 = allow attention, -inf = block attention
    attn_mask = torch.zeros_like(adj_matrix, dtype=torch.float32)
    attn_mask[~adj_matrix] = float('-inf')
    return attn_mask


# ============================================================================
# Graph Attention Layer
# ============================================================================

class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer with predefined skeleton structure

    Uses multi-head attention with adjacency mask to model
    keypoint relationships according to robot skeleton
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        skeleton=SKELETON,
        num_keypoints: int = 12
    ):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Create adjacency matrix and attention mask
        adj_matrix = create_adjacency_matrix(skeleton, num_keypoints, bidirectional=True)
        attn_mask = adjacency_to_attention_mask(adj_matrix)

        # Register as buffer (not a learnable parameter, but part of model state)
        self.register_buffer('attn_mask', attn_mask)

    def forward(self, x):
        """
        Args:
            x: (B, num_keypoints, d_model) - keypoint features

        Returns:
            x: (B, num_keypoints, d_model) - updated features
        """
        # Self-attention with skeleton structure
        attn_out, attn_weights = self.attn(
            query=x,
            key=x,
            value=x,
            attn_mask=self.attn_mask,  # Skeleton-based mask
            need_weights=True
        )

        # Residual + LayerNorm
        x = self.norm1(x + attn_out)

        # Feed-forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


# ============================================================================
# Main Network
# ============================================================================

class QuadPoseNet(nn.Module):
    """SimCC-based keypoint network with learnable queries and skeleton attention"""

    def __init__(
        self,
        backbone: str = 'resnet50',
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_keypoints: int = 12,
        heatmap_size: int = 224,
        pretrained: bool = True,
        # GAT params
        use_gat: bool = True,
        num_gat_layers: int = 2,
        gat_heads: int = 4
    ):
        super().__init__()

        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size
        self.use_gat = use_gat

        # Backbone (ResNet)
        weights = 'IMAGENET1K_V1' if pretrained else None
        if backbone == 'resnet18':
            resnet = models.resnet18(weights=weights)
            feature_dim = 512
        elif backbone == 'resnet34':
            resnet = models.resnet34(weights=weights)
            feature_dim = 512
        elif backbone == 'resnet50':
            resnet = models.resnet50(weights=weights)
            feature_dim = 2048
        elif backbone == 'resnet101':
            resnet = models.resnet101(weights=weights)
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove FC layer and avgpool
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        # Feature projection
        self.feature_proj = nn.Conv2d(feature_dim, d_model, kernel_size=1)

        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_encoder_layers)

        # Token Selector: Learnable keypoint queries
        self.keypoint_queries = nn.Parameter(torch.randn(num_keypoints, d_model))
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

        # Graph Attention Network
        if use_gat:
            self.gat_layers = nn.ModuleList([
                GraphAttentionLayer(
                    d_model=d_model,
                    num_heads=gat_heads,
                    dropout=dropout,
                    skeleton=SKELETON,
                    num_keypoints=num_keypoints
                )
                for _ in range(num_gat_layers)
            ])

        # SimCC prediction heads
        self.fc_x = nn.Linear(d_model, heatmap_size)
        self.fc_y = nn.Linear(d_model, heatmap_size)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input images
        Returns:
            pred_x: (B, num_keypoints, heatmap_size) - x-axis 1D heatmaps
            pred_y: (B, num_keypoints, heatmap_size) - y-axis 1D heatmaps
        """
        B = x.size(0)

        # Backbone
        features = self.backbone(x)  # (B, feature_dim, H', W')

        # Feature projection
        features = self.feature_proj(features)  # (B, d_model, H', W')

        # Add positional encoding
        features = self.pos_encoding(features)  # (B, d_model, H', W')

        # Flatten spatial dimensions
        B, C, H, W = features.shape
        features = features.flatten(2).permute(0, 2, 1)  # (B, H'*W', d_model)

        # Transformer encoder
        features = self.transformer(features)  # (B, 784, d_model)

        # Token Selector: Cross-attention with learnable queries
        queries = self.keypoint_queries.unsqueeze(0).expand(B, -1, -1)  # (B, 12, d_model)
        kpt_features, _ = self.cross_attn(
            query=queries,      # (B, 12, d_model)
            key=features,       # (B, 784, d_model)
            value=features      # (B, 784, d_model)
        )  # -> (B, 12, d_model)

        # Graph Attention Network
        if self.use_gat:
            for gat_layer in self.gat_layers:
                kpt_features = gat_layer(kpt_features)  # (B, 12, d_model)

        # SimCC heads: per-keypoint prediction
        pred_x = self.fc_x(kpt_features)  # (B, 12, heatmap_size)
        pred_y = self.fc_y(kpt_features)  # (B, 12, heatmap_size)

        return pred_x, pred_y

    def get_coordinates(self, pred_x, pred_y, return_confidence=False):
        """
        Convert 1D heatmaps to coordinates using softmax weighted average

        Args:
            pred_x: (B, num_keypoints, heatmap_size)
            pred_y: (B, num_keypoints, heatmap_size)
            return_confidence: bool, whether to return confidence scores
        Returns:
            coords: (B, num_keypoints, 2) - [x, y] coordinates
            confidence: (B, num_keypoints) - confidence scores (if return_confidence=True)
        """
        device = pred_x.device
        coord_grid = torch.arange(self.heatmap_size, device=device, dtype=torch.float32)

        # Softmax weighted average
        pred_x_prob = F.softmax(pred_x, dim=-1)
        pred_y_prob = F.softmax(pred_y, dim=-1)

        x_coord = torch.sum(pred_x_prob * coord_grid.view(1, 1, -1), dim=-1)
        y_coord = torch.sum(pred_y_prob * coord_grid.view(1, 1, -1), dim=-1)

        coords = torch.stack([x_coord, y_coord], dim=-1)  # (B, num_keypoints, 2)

        if return_confidence:
            # Confidence: max probability (average of x and y)
            conf_x = pred_x_prob.max(dim=-1)[0]  # (B, num_keypoints)
            conf_y = pred_y_prob.max(dim=-1)[0]  # (B, num_keypoints)
            confidence = (conf_x + conf_y) / 2    # (B, num_keypoints)
            return coords, confidence

        return coords


# ============================================================================
# Positional Encoding
# ============================================================================

class PositionalEncoding2D(nn.Module):
    """2D Positional Encoding for feature maps"""

    def __init__(self, d_model: int, max_h: int = 100, max_w: int = 100):
        super().__init__()

        # Create position encodings
        pe_h = torch.zeros(max_h, d_model // 2)
        pe_w = torch.zeros(max_w, d_model // 2)

        position_h = torch.arange(0, max_h, dtype=torch.float).unsqueeze(1)
        position_w = torch.arange(0, max_w, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, d_model // 2, 2).float() *
                            (-torch.log(torch.tensor(10000.0)) / (d_model // 2)))

        pe_h[:, 0::2] = torch.sin(position_h * div_term)
        pe_h[:, 1::2] = torch.cos(position_h * div_term)

        pe_w[:, 0::2] = torch.sin(position_w * div_term)
        pe_w[:, 1::2] = torch.cos(position_w * div_term)

        self.register_buffer('pe_h', pe_h)
        self.register_buffer('pe_w', pe_w)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            x: (B, C, H, W) with positional encoding added
        """
        B, C, H, W = x.shape

        # Get positional encodings
        pe_h = self.pe_h[:H, :].unsqueeze(1).expand(-1, W, -1)  # (H, W, C/2)
        pe_w = self.pe_w[:W, :].unsqueeze(0).expand(H, -1, -1)  # (H, W, C/2)

        pe = torch.cat([pe_h, pe_w], dim=-1)  # (H, W, C)
        pe = pe.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

        return x + pe.to(x.device)


# ============================================================================
# Loading
# ============================================================================

def load_keypoint_detector(checkpoint_path, device='cpu'):
    """The released detector (ResNet-50, default settings) with trained weights, in eval mode."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state = ckpt.get('model_state_dict', ckpt)
    # The number of skeleton attention layers is a training option, so read it from the weights.
    num_gat_layers = len({k.split('.')[1] for k in state if k.startswith('gat_layers.')})
    model = QuadPoseNet(pretrained=False, use_gat=num_gat_layers > 0,
                        num_gat_layers=num_gat_layers)
    model.load_state_dict(state)
    return model.to(device).eval()
