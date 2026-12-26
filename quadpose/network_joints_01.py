"""
Stage 2: JointNet, an MLP from the 12 2D keypoints of one frame to the 12 joint angles.
"""

from typing import Optional

import torch
import torch.nn as nn


class JointEstimationMLP(nn.Module):
    """
    MLP for joint angle estimation from 2D keypoints

    Architecture:
    - Input: (B, 24) - flattened 2D keypoints [x0,y0,x1,y1,...,x11,y11]
    - Hidden layers with ReLU activation
    - Output: (B, 12) - joint angles
    """

    def __init__(
        self,
        input_dim: int = 24,      # 12 keypoints × 2 coords
        output_dim: int = 12,     # 12 joint angles
        hidden_dims: list = [256, 512, 512, 256],
        dropout: float = 0.1,
        use_batchnorm: bool = True,
        normalize_input: bool = True
    ):
        """
        Args:
            input_dim: Input dimension (default: 24 for 12 keypoints × 2)
            output_dim: Output dimension (default: 12 for 12 joints)
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
            use_batchnorm: Whether to use batch normalization
            normalize_input: Whether to normalize input coordinates to [-1, 1]
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.normalize_input = normalize_input

        # Build MLP layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # Batch normalization
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # Activation
            layers.append(nn.ReLU(inplace=True))

            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(
        self,
        keypoints_2d: torch.Tensor,
        bbox_size: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            keypoints_2d: (B, 12, 2) - 2D keypoint coordinates
            bbox_size: (B, 2) - [width, height] of bbox (optional, for normalization)

        Returns:
            joint_angles: (B, 12) - predicted joint angles
        """
        B = keypoints_2d.size(0)

        # Flatten keypoints: (B, 12, 2) -> (B, 24)
        x = keypoints_2d.reshape(B, -1)

        # Normalize input to [-1, 1] range
        if self.normalize_input and bbox_size is not None:
            # Normalize by bbox size
            # x coords: keypoints_2d[:, :, 0] / bbox_width
            # y coords: keypoints_2d[:, :, 1] / bbox_height
            bbox_width = bbox_size[:, 0:1]   # (B, 1)
            bbox_height = bbox_size[:, 1:2]  # (B, 1)

            # Separate x and y coordinates
            x_coords = x[:, 0::2]  # (B, 12) - even indices
            y_coords = x[:, 1::2]  # (B, 12) - odd indices

            # Normalize
            x_coords = x_coords / bbox_width
            y_coords = y_coords / bbox_height

            # Interleave back: [x0, y0, x1, y1, ...]
            x = torch.stack([x_coords, y_coords], dim=2).reshape(B, -1)

            # Scale to [-1, 1]
            x = x * 2 - 1

        # MLP forward
        joint_angles = self.mlp(x)

        return joint_angles
