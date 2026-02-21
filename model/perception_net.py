"""
Perception Network for extracting state from RGB-D observations.

The perception network processes RGB-D images and outputs either:
- Explicit state: ball position + cloth keypoint positions
- Latent state: compact latent representation for downstream models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union


class ConvBlock(nn.Module):
    """Standard convolutional block: Conv2D -> BatchNorm -> ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, 
                 stride: int = 1, padding: int = 1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                             stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block for deeper networks"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        return out


class DepthProcessor(nn.Module):
    """Process depth channel separately then concatenate"""
    
    def __init__(self, depth_channels: int = 1):
        super(DepthProcessor, self).__init__()
        self.conv1 = ConvBlock(depth_channels, 16, kernel_size=3, stride=1)
        self.conv2 = ConvBlock(16, 32, kernel_size=3, stride=2)
    
    def forward(self, depth):
        """
        Args:
            depth: [B, 1, H, W]
        Returns:
            [B, 32, H//2, W//2]
        """
        x = self.conv1(depth)
        x = self.conv2(x)
        return x


class RGBProcessor(nn.Module):
    """Process RGB channels with multiple residual blocks"""
    
    def __init__(self, rgb_channels: int = 3, depth: int = 2):
        super(RGBProcessor, self).__init__()
        self.conv1 = ConvBlock(rgb_channels, 32, kernel_size=7, stride=2, padding=3)
        
        # Residual blocks
        layers = []
        in_ch = 32
        for i in range(depth):
            if i > 0:
                layers.append(ResidualBlock(in_ch, 64, stride=2))
                in_ch = 64
            else:
                layers.append(ResidualBlock(in_ch, 32, stride=1))
        
        self.residual_blocks = nn.Sequential(*layers)
    
    def forward(self, rgb):
        """
        Args:
            rgb: [B, 3, H, W]
        Returns:
            [B, 64, H//4, W//4] or [B, 32, H//2, W//2]
        """
        x = self.conv1(rgb)
        x = self.residual_blocks(x)
        return x


class PerceptionNet(nn.Module):
    """
    Perception network that extracts state from RGB-D images.
    
    Supports two output modes:
    1. Explicit state: [ball_pos (3), cloth_keypoints (N*3)]
    2. Latent state: compact latent representation [latent_dim]
    """
    
    def __init__(self, 
                 image_height: int = 224,
                 image_width: int = 224,
                 output_mode: str = 'latent',  # 'latent' or 'explicit'
                 latent_dim: int = 64,
                 num_cloth_keypoints: int = 16,
                 rgb_depth: int = 2,
                 use_depth: bool = True):
        """
        Args:
            image_height: Input image height
            image_width: Input image width
            output_mode: 'latent' or 'explicit'
            latent_dim: Dimension of latent representation
            num_cloth_keypoints: Number of cloth keypoints to extract (if explicit mode)
            rgb_depth: Number of residual blocks in RGB processor
            use_depth: Whether to use depth channel
        """
        super(PerceptionNet, self).__init__()
        
        self.image_height = image_height
        self.image_width = image_width
        self.output_mode = output_mode
        self.latent_dim = latent_dim
        self.num_cloth_keypoints = num_cloth_keypoints
        self.use_depth = use_depth
        
        # ============== Feature Extraction ==============
        self.rgb_processor = RGBProcessor(rgb_channels=3, depth=rgb_depth)
        
        if use_depth:
            self.depth_processor = DepthProcessor(depth_channels=1)
            # RGB output: 64 channels at H//4, W//4
            # Depth output: 32 channels at H//2, W//2
            # After adaptive pooling, both go to spatial size 8x8
            self.rgb_pool_size = (8, 8)
            self.depth_pool_size = (8, 8)
            rgb_feature_size = 64 * 8 * 8
            depth_feature_size = 32 * 8 * 8
            fused_feature_size = rgb_feature_size + depth_feature_size
        else:
            self.rgb_pool_size = (8, 8)
            rgb_feature_size = 64 * 8 * 8
            fused_feature_size = rgb_feature_size
        
        # ============== Feature Pooling ==============
        self.rgb_adaptive_pool = nn.AdaptiveAvgPool2d(self.rgb_pool_size)
        if use_depth:
            self.depth_adaptive_pool = nn.AdaptiveAvgPool2d(self.depth_pool_size)
        
        # ============== FC Layers ==============
        self.fc1 = nn.Linear(fused_feature_size, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.2)
        
        # ============== Output Layers ==============
        if output_mode == 'latent':
            # Output latent representation
            self.fc_latent = nn.Linear(128, latent_dim)
        
        elif output_mode == 'explicit':
            # Output explicit positions
            # Ball position: 3D
            self.fc_ball = nn.Linear(128, 3)
            
            # Cloth keypoints: num_cloth_keypoints * 3D
            self.fc_cloth = nn.Linear(128, num_cloth_keypoints * 3)
            
            # Confidence scores for each keypoint
            self.fc_confidence = nn.Linear(128, num_cloth_keypoints)
        
        else:
            raise ValueError(f"Unknown output_mode: {output_mode}")
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, rgb_d: torch.Tensor) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass of perception network.
        
        Args:
            rgb_d: Input tensor of shape [B, 4, H, W]
                  - rgb_d[:, :3] are RGB channels (0-1 or 0-255)
                  - rgb_d[:, 3:4] is depth channel
        
        Returns:
            If output_mode='latent': 
                latent: [B, latent_dim]
            If output_mode='explicit':
                dict with keys:
                - 'ball_pos': [B, 3] - ball center position
                - 'cloth_keypoints': [B, num_cloth_keypoints, 3]
                - 'confidence': [B, num_cloth_keypoints] - confidence scores
        """
        batch_size = rgb_d.shape[0]
        
        # Separate RGB and depth
        rgb = rgb_d[:, :3, :, :]  # [B, 3, H, W]
        depth = rgb_d[:, 3:4, :, :]  # [B, 1, H, W]
        
        # Normalize if needed (assuming input is in 0-255)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        if depth.max() > 10.0:  # Likely in mm
            depth = depth / 1000.0
        
        # ============== Process RGB ==============
        rgb_features = self.rgb_processor(rgb)  # [B, 64, H//4, W//4]
        rgb_features = self.rgb_adaptive_pool(rgb_features)  # [B, 64, 8, 8]
        rgb_features = rgb_features.view(batch_size, -1)  # [B, 64*8*8]
        
        # ============== Process Depth ==============
        if self.use_depth:
            depth_features = self.depth_processor(depth)  # [B, 32, H//2, W//2]
            depth_features = self.depth_adaptive_pool(depth_features)  # [B, 32, 8, 8]
            depth_features = depth_features.view(batch_size, -1)  # [B, 32*8*8]
            
            # Fuse RGB and depth features
            fused = torch.cat([rgb_features, depth_features], dim=1)
        else:
            fused = rgb_features
        
        # ============== FC Layers ==============
        x = self.fc1(fused)
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        # ============== Output ==============
        if self.output_mode == 'latent':
            latent = self.fc_latent(x)
            return latent
        
        else:  # explicit mode
            ball_pos = self.fc_ball(x)  # [B, 3]
            
            cloth_logits = self.fc_cloth(x)  # [B, num_cloth_keypoints*3]
            cloth_keypoints = cloth_logits.view(batch_size, self.num_cloth_keypoints, 3)
            
            confidence = torch.sigmoid(self.fc_confidence(x))  # [B, num_cloth_keypoints]
            
            return {
                'ball_pos': ball_pos,
                'cloth_keypoints': cloth_keypoints,
                'confidence': confidence,
            }
    
    def encode(self, rgb_d: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent representation"""
        return self.forward(rgb_d)


class HeatmapPerceptionNet(nn.Module):
    """
    Alternative perception network that outputs heatmaps for ball and cloth keypoints.
    
    This is useful for weakly-supervised training with heatmap supervision.
    """
    
    def __init__(self, 
                 image_height: int = 224,
                 image_width: int = 224,
                 heatmap_size: int = 28,
                 num_cloth_keypoints: int = 16):
        """
        Args:
            image_height: Input image height
            image_width: Input image width
            heatmap_size: Output heatmap size
            num_cloth_keypoints: Number of cloth keypoints
        """
        super(HeatmapPerceptionNet, self).__init__()
        
        self.image_height = image_height
        self.image_width = image_width
        self.heatmap_size = heatmap_size
        self.num_cloth_keypoints = num_cloth_keypoints
        
        # Encoder: extract features from RGB-D
        self.rgb_processor = RGBProcessor(rgb_channels=3, depth=2)
        self.depth_processor = DepthProcessor(depth_channels=1)
        
        # Decoder: generate heatmaps
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(96, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        # Output heads
        # Ball heatmap: 1 channel
        self.ball_head = nn.Conv2d(32, 1, kernel_size=1)
        
        # Cloth keypoints heatmap: num_cloth_keypoints channels
        self.cloth_head = nn.Conv2d(32, num_cloth_keypoints, kernel_size=1)
    
    def forward(self, rgb_d: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            rgb_d: [B, 4, H, W]
        
        Returns:
            dict with:
            - 'ball_heatmap': [B, 1, heatmap_size, heatmap_size]
            - 'cloth_heatmap': [B, num_cloth_keypoints, heatmap_size, heatmap_size]
        """
        batch_size = rgb_d.shape[0]
        
        rgb = rgb_d[:, :3, :, :]
        depth = rgb_d[:, 3:4, :, :]
        
        # Normalize
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        if depth.max() > 10.0:
            depth = depth / 1000.0
        
        # Encode
        rgb_feat = self.rgb_processor(rgb)
        depth_feat = self.depth_processor(depth)
        
        # Resize depth features to match rgb features
        depth_feat = F.interpolate(depth_feat, size=rgb_feat.shape[-2:], 
                                   mode='bilinear', align_corners=False)
        
        # Fuse
        fused = torch.cat([rgb_feat, depth_feat], dim=1)  # [B, 96, ...]
        
        # Decode
        x = self.decoder(fused)
        
        # Upsample to target heatmap size if needed
        if x.shape[-1] != self.heatmap_size:
            x = F.interpolate(x, size=(self.heatmap_size, self.heatmap_size),
                            mode='bilinear', align_corners=False)
        
        # Generate heatmaps
        ball_heatmap = torch.sigmoid(self.ball_head(x))
        cloth_heatmap = torch.sigmoid(self.cloth_head(x))
        
        return {
            'ball_heatmap': ball_heatmap,
            'cloth_heatmap': cloth_heatmap,
        }


# ============== Helper Functions ==============

def heatmap_to_positions(heatmap: torch.Tensor, 
                        image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Convert heatmap to keypoint positions using soft-argmax.
    
    Args:
        heatmap: [B, K, H, W] - heatmap for K keypoints
        image_size: (image_height, image_width)
    
    Returns:
        positions: [B, K, 2] - (x, y) positions in image coordinates
    """
    batch_size, num_keypoints, h, w = heatmap.shape
    device = heatmap.device
    
    # Create coordinate grids
    y_coords = torch.linspace(-1, 1, h, device=device)
    x_coords = torch.linspace(-1, 1, w, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # Reshape heatmap for soft-argmax
    heatmap_flat = heatmap.view(batch_size, num_keypoints, -1)
    
    # Apply softmax to get attention weights
    weights = F.softmax(heatmap_flat, dim=2)
    
    # Compute soft-argmax
    xx_flat = xx.flatten()
    yy_flat = yy.flatten()
    
    x_pos = (weights * xx_flat).sum(dim=2)  # [B, K]
    y_pos = (weights * yy_flat).sum(dim=2)  # [B, K]
    
    # Scale to image coordinates
    x_pos = (x_pos + 1) * image_size[1] / 2
    y_pos = (y_pos + 1) * image_size[0] / 2
    
    positions = torch.stack([x_pos, y_pos], dim=2)  # [B, K, 2]
    
    return positions


if __name__ == '__main__':
    # Test perception net
    print("Testing PerceptionNet...")
    
    # Create model
    model = PerceptionNet(
        image_height=224,
        image_width=224,
        output_mode='explicit',
        latent_dim=64,
        num_cloth_keypoints=16,
    )
    
    # Test input
    batch_size = 4
    rgb_d = torch.randn(batch_size, 4, 224, 224)
    
    # Forward pass
    output = model(rgb_d)
    print(f"Output type: {type(output)}")
    if isinstance(output, dict):
        for key, val in output.items():
            print(f"  {key}: {val.shape}")
    else:
        print(f"Output shape: {output.shape}")
    
    # Test heatmap version
    print("\nTesting HeatmapPerceptionNet...")
    heatmap_model = HeatmapPerceptionNet(
        image_height=224,
        image_width=224,
        heatmap_size=28,
        num_cloth_keypoints=16,
    )
    
    output_heatmap = heatmap_model(rgb_d)
    print(f"Output type: {type(output_heatmap)}")
    for key, val in output_heatmap.items():
        print(f"  {key}: {val.shape}")
    
    # Test heatmap to positions
    ball_positions = heatmap_to_positions(output_heatmap['ball_heatmap'], 
                                         (224, 224))
    print(f"Ball positions: {ball_positions.shape}")
    
    print("\nAll tests passed!")
