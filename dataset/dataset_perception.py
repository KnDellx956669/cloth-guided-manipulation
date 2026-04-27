"""
Dataset class for Perception Network training.

Loads (RGB-D image, ball position, cloth keypoints) triplets.
"""

import os
import pickle
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional


class PerceptionDataset(Dataset):
    """
    Dataset for perception network training.
    
    Loads (RGB-D image, ball position, cloth keypoints) triplets.
    """
    
    def __init__(self,
                 data_dir: str,
                 image_size: Tuple[int, int] = (224, 224),
                 normalize: bool = True):
        """
        Args:
            data_dir: Path to data directory containing episode folders
            image_size: Size to resize images to (H, W)
            normalize: Whether to normalize images and depths
        """
        self.data_dir = data_dir
        self.image_size = image_size
        self.normalize = normalize
        
        # Collect all (image, annotation) pairs
        self.data_pairs = []
        self._collect_data_pairs()
    
    def _collect_data_pairs(self):
        """Scan data directory and collect all (image, annotation) pairs"""
        if not os.path.exists(self.data_dir):
            raise ValueError(f"Data directory not found: {self.data_dir}")
        
        # List all episode directories
        for episode_name in sorted(os.listdir(self.data_dir)):
            episode_dir = os.path.join(self.data_dir, episode_name)
            if not os.path.isdir(episode_dir):
                continue
            
            # Find all frames in this episode
            frame_indices = set()
            for filename in os.listdir(episode_dir):
                if filename.endswith('_color.png'):
                    # Extract frame index
                    frame_idx = int(filename.split('_')[0])
                    frame_indices.add(frame_idx)
            
            # Add pairs
            for frame_idx in sorted(frame_indices):
                color_path = os.path.join(episode_dir, f'{frame_idx:02d}_color.png')
                depth_path = os.path.join(episode_dir, f'{frame_idx:02d}_depth.png')
                anno_path = os.path.join(episode_dir, f'{frame_idx:02d}_annotations.pkl')
                
                # Check all files exist
                if os.path.exists(color_path) and os.path.exists(depth_path) and os.path.exists(anno_path):
                    self.data_pairs.append({
                        'color': color_path,
                        'depth': depth_path,
                        'annotation': anno_path,
                    })
        
        print(f"Loaded {len(self.data_pairs)} perception data pairs from {self.data_dir}")
    
    def __len__(self) -> int:
        return len(self.data_pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            dict with keys:
            - 'rgb_d': [4, H, W] RGB-D image
            - 'ball_pos': [3] ball position
            - 'cloth_keypoints': [K, 3] cloth keypoints
        """
        pair = self.data_pairs[idx]
        
        # Load RGB image
        rgb = cv2.imread(pair['color'])  # [H, W, 3] BGR
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # Convert to RGB
        rgb = cv2.resize(rgb, self.image_size)
        
        # Load depth image
        depth = cv2.imread(pair['depth'], cv2.IMREAD_UNCHANGED)  # [H, W] uint16
        depth = cv2.resize(depth, self.image_size).astype(np.float32)
        depth = depth / 1000.0  # Convert mm to meters
        
        # Combine to RGB-D
        rgb_d = np.concatenate([rgb, depth[..., None]], axis=-1)  # [H, W, 4]
        rgb_d = np.transpose(rgb_d, (2, 0, 1))  # [4, H, W]
        
        # Normalize
        if self.normalize:
            # Normalize RGB to [0, 1]
            rgb_d[:3] = rgb_d[:3].astype(np.float32) / 255.0
            # Depth already in meters
        
        # Load annotations
        with open(pair['annotation'], 'rb') as f:
            annotations = pickle.load(f)
        
        ball_pos = annotations['ball_position']  # [3]
        cloth_keypoints = annotations['cloth_keypoints']  # [K, 3]
        
        return {
            'rgb_d': torch.from_numpy(rgb_d).float(),
            'ball_pos': torch.from_numpy(ball_pos).float(),
            'cloth_keypoints': torch.from_numpy(cloth_keypoints).float(),
        }


# ============== DataLoader Utilities ==============

def create_perception_dataloader(data_dir: str,
                                batch_size: int = 32,
                                shuffle: bool = True,
                                num_workers: int = 4,
                                image_size: Tuple[int, int] = (224, 224)) -> DataLoader:
    """
    Create a PyTorch DataLoader for perception data.
    
    Args:
        data_dir: Path to perception data directory
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        image_size: Image size (H, W)
    
    Returns:
        DataLoader instance
    """
    dataset = PerceptionDataset(data_dir, image_size=image_size)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return dataloader


if __name__ == '__main__':
    print("Testing PerceptionDataset...")
    
    # Test perception dataset
    try:
        perception_dataset = PerceptionDataset("data/perception_data")
        print(f"Perception dataset size: {len(perception_dataset)}")
        if len(perception_dataset) > 0:
            sample = perception_dataset[0]
            print(f"RGB-D shape: {sample['rgb_d'].shape}")
            print(f"Ball pos shape: {sample['ball_pos'].shape}")
            print(f"Cloth keypoints shape: {sample['cloth_keypoints'].shape}")
    except Exception as e:
        print(f"Could not load perception data: {e}")
    
    print("Test completed!")
