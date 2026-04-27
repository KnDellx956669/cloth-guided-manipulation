"""
Reward functions for IsaacSim-based cloth manipulation tasks.

Supports various reward shaping strategies for training policies with
perceived states (RGB-D images) or explicit state representations.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Union, Optional


# ============== Basic Reward Functions ==============

def reach_ball_reward(ball_pos: torch.Tensor,
                     goal_pos: torch.Tensor,
                     reduction: str = 'mean') -> torch.Tensor:
    """
    Reward for moving the ball close to a goal position.
    
    Args:
        ball_pos: [B, 3] or [3] ball position in world coordinates
        goal_pos: [B, 3] or [3] goal position
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        reward: [B] or scalar negative distance
    """
    if ball_pos.dim() == 1:
        ball_pos = ball_pos.unsqueeze(0)
    if goal_pos.dim() == 1:
        goal_pos = goal_pos.unsqueeze(0)
    
    # Compute Euclidean distance
    distance = torch.norm(ball_pos - goal_pos, dim=-1)  # [B]
    reward = -distance
    
    if reduction == 'mean':
        return reward.mean()
    elif reduction == 'sum':
        return reward.sum()
    else:  # 'none'
        return reward


def cloth_coverage_reward(cloth_keypoints: torch.Tensor,
                         target_keypoints: torch.Tensor,
                         reduction: str = 'mean') -> torch.Tensor:
    """
    Reward for matching cloth configuration to target.
    
    Args:
        cloth_keypoints: [B, K, 3] cloth keypoint positions
        target_keypoints: [B, K, 3] or [K, 3] target keypoint positions
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        reward: [B] or scalar negative distance
    """
    if target_keypoints.dim() == 2:
        target_keypoints = target_keypoints.unsqueeze(0)
    
    # Compute distance between corresponding keypoints
    distances = torch.norm(cloth_keypoints - target_keypoints, dim=-1)  # [B, K]
    reward = -distances.mean(dim=-1)  # [B]
    
    if reduction == 'mean':
        return reward.mean()
    elif reduction == 'sum':
        return reward.sum()
    else:  # 'none'
        return reward


def image_matching_reward(depth_pred: torch.Tensor,
                         depth_target: torch.Tensor,
                         reduction: str = 'mean') -> torch.Tensor:
    """
    Reward for matching predicted depth image to target.
    
    Uses MSE loss on depth images as negative reward.
    
    Args:
        depth_pred: [B, H, W] or [H, W] predicted depth
        depth_target: [B, H, W] or [H, W] target depth
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        reward: [B] or scalar
    """
    if depth_pred.dim() == 2:
        depth_pred = depth_pred.unsqueeze(0)
    if depth_target.dim() == 2:
        depth_target = depth_target.unsqueeze(0)
    
    # MSE loss on depth
    mse = F.mse_loss(depth_pred, depth_target, reduction='none')  # [B, H, W]
    loss = mse.mean(dim=(1, 2))  # [B]
    reward = -loss
    
    if reduction == 'mean':
        return reward.mean()
    elif reduction == 'sum':
        return reward.sum()
    else:  # 'none'
        return reward


def rgb_matching_reward(rgb_pred: torch.Tensor,
                       rgb_target: torch.Tensor,
                       reduction: str = 'mean') -> torch.Tensor:
    """
    Reward for matching RGB image to target.
    
    Args:
        rgb_pred: [B, 3, H, W] or [3, H, W] predicted RGB
        rgb_target: [B, 3, H, W] or [3, H, W] target RGB
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        reward: [B] or scalar
    """
    if rgb_pred.dim() == 3:
        rgb_pred = rgb_pred.unsqueeze(0)
    if rgb_target.dim() == 3:
        rgb_target = rgb_target.unsqueeze(0)
    
    # L1 loss on RGB
    l1 = F.l1_loss(rgb_pred, rgb_target, reduction='none')  # [B, 3, H, W]
    loss = l1.mean(dim=(1, 2, 3))  # [B]
    reward = -loss
    
    if reduction == 'mean':
        return reward.mean()
    elif reduction == 'sum':
        return reward.sum()
    else:  # 'none'
        return reward


# ============== Structured Reward Shaping ==============

def height_penalty(cloth_keypoints: torch.Tensor,
                  penalty_scale: float = 1.0) -> torch.Tensor:
    """
    Penalize cloth keypoints that are too low.
    
    Args:
        cloth_keypoints: [B, K, 3] cloth keypoint positions
        penalty_scale: scaling factor for penalty
    
    Returns:
        penalty: [B] negative reward (penalty)
    """
    # Extract z-coordinates (height)
    heights = cloth_keypoints[..., 2]  # [B, K]
    
    # Penalize low points
    low_threshold = 0.1  # Minimum acceptable height
    penalty = torch.clamp(low_threshold - heights, min=0.0)  # [B, K]
    
    return -(penalty * penalty_scale).mean(dim=-1)  # [B]


def collision_penalty(ball_pos: torch.Tensor,
                     cloth_pos: torch.Tensor,
                     min_distance: float = 0.05) -> torch.Tensor:
    """
    Penalize if ball penetrates cloth.
    
    Args:
        ball_pos: [B, 3] ball position
        cloth_pos: [B, N, 3] cloth particle positions
        min_distance: minimum allowed distance
    
    Returns:
        penalty: [B] negative reward
    """
    # Compute distance from ball to all cloth particles
    distances = torch.norm(ball_pos.unsqueeze(1) - cloth_pos, dim=-1)  # [B, N]
    min_dist = distances.min(dim=-1)[0]  # [B]
    
    # Penalize if too close
    penalty = torch.clamp(min_distance - min_dist, min=0.0)
    
    return -penalty


def action_smoothness_penalty(actions: torch.Tensor,
                             penalty_scale: float = 0.01) -> torch.Tensor:
    """
    Penalize non-smooth action sequences (encourage smooth motion).
    
    Args:
        actions: [B, T, 4] action sequence
        penalty_scale: scaling factor
    
    Returns:
        penalty: [B] negative reward
    """
    if actions.dim() == 2:
        actions = actions.unsqueeze(0)
    
    # Compute action differences (jerk penalty)
    action_diff = torch.diff(actions, dim=1)  # [B, T-1, 4]
    jerk = torch.norm(action_diff, dim=-1).mean(dim=-1)  # [B]
    
    return -jerk * penalty_scale


def action_magnitude_penalty(actions: torch.Tensor,
                            max_action: float = 0.5,
                            penalty_scale: float = 0.001) -> torch.Tensor:
    """
    Penalize large actions to encourage energy efficiency.
    
    Args:
        actions: [B, ...] action tensor
        max_action: threshold for action magnitude
        penalty_scale: scaling factor
    
    Returns:
        penalty: [B] or scalar negative reward
    """
    magnitude = torch.norm(actions.reshape(actions.shape[0], -1), dim=-1)  # [B]
    penalty = torch.clamp(magnitude - max_action, min=0.0)
    
    return -penalty * penalty_scale


# ============== Composite Reward Functions ==============

class IsaacRewardFunction:
    """
    Flexible reward function combining multiple terms.
    
    Supports weighted combination of different reward signals.
    """
    
    def __init__(self, reward_weights: Optional[dict] = None):
        """
        Args:
            reward_weights: dict mapping reward component names to weights
                           e.g., {'reach': 1.0, 'coverage': 0.5, 'smooth': -0.1}
        """
        self.weights = reward_weights or {}
    
    def compute(self, 
                ball_pos: Optional[torch.Tensor] = None,
                cloth_keypoints: Optional[torch.Tensor] = None,
                goal_ball_pos: Optional[torch.Tensor] = None,
                target_cloth: Optional[torch.Tensor] = None,
                depth_obs: Optional[torch.Tensor] = None,
                depth_target: Optional[torch.Tensor] = None,
                rgb_obs: Optional[torch.Tensor] = None,
                rgb_target: Optional[torch.Tensor] = None,
                actions: Optional[torch.Tensor] = None,
                **kwargs) -> dict:
        """
        Compute weighted combination of rewards.
        
        Returns:
            dict with keys:
            - 'reward': [B] total reward
            - 'components': dict of individual reward components
        """
        rewards_dict = {}
        total_reward = None
        
        # Goal reaching reward
        if (ball_pos is not None and goal_ball_pos is not None and 
            'reach' in self.weights):
            reach = reach_ball_reward(ball_pos, goal_ball_pos, reduction='none')
            rewards_dict['reach'] = reach
            weighted = reach * self.weights['reach']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        # Cloth coverage reward
        if (cloth_keypoints is not None and target_cloth is not None and
            'coverage' in self.weights):
            coverage = cloth_coverage_reward(cloth_keypoints, target_cloth, reduction='none')
            rewards_dict['coverage'] = coverage
            weighted = coverage * self.weights['coverage']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        # Image matching rewards
        if (depth_obs is not None and depth_target is not None and
            'depth' in self.weights):
            depth_reward = image_matching_reward(depth_obs, depth_target, reduction='none')
            rewards_dict['depth'] = depth_reward
            weighted = depth_reward * self.weights['depth']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        if (rgb_obs is not None and rgb_target is not None and
            'rgb' in self.weights):
            rgb_reward = rgb_matching_reward(rgb_obs, rgb_target, reduction='none')
            rewards_dict['rgb'] = rgb_reward
            weighted = rgb_reward * self.weights['rgb']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        # Regularization penalties
        if (cloth_keypoints is not None and 'height_penalty' in self.weights):
            height = height_penalty(cloth_keypoints)
            rewards_dict['height_penalty'] = height
            weighted = height * self.weights['height_penalty']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        if (ball_pos is not None and cloth_keypoints is not None and
            'collision_penalty' in self.weights):
            collision = collision_penalty(ball_pos, cloth_keypoints)
            rewards_dict['collision_penalty'] = collision
            weighted = collision * self.weights['collision_penalty']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        if (actions is not None and 'smooth_penalty' in self.weights):
            smooth = action_smoothness_penalty(actions)
            rewards_dict['smooth_penalty'] = smooth
            weighted = smooth * self.weights['smooth_penalty']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        if (actions is not None and 'action_penalty' in self.weights):
            action = action_magnitude_penalty(actions)
            rewards_dict['action_penalty'] = action
            weighted = action * self.weights['action_penalty']
            total_reward = weighted if total_reward is None else total_reward + weighted
        
        # Return total and components
        if total_reward is None:
            # Handle batch dimension
            batch_size = 1
            if ball_pos is not None:
                batch_size = ball_pos.shape[0]
            elif cloth_keypoints is not None:
                batch_size = cloth_keypoints.shape[0]
            total_reward = torch.zeros(batch_size, device=ball_pos.device if ball_pos is not None else cloth_keypoints.device)
        
        return {
            'reward': total_reward,
            'components': rewards_dict,
        }


# ============== Preset Reward Configurations ==============

def get_reach_reward_config() -> dict:
    """Reward focused on reaching goal position"""
    return {
        'reach': 1.0,
        'smooth_penalty': -0.05,
        'action_penalty': -0.01,
    }


def get_coverage_reward_config() -> dict:
    """Reward focused on cloth configuration matching"""
    return {
        'coverage': 1.0,
        'height_penalty': -0.1,
        'collision_penalty': -0.5,
        'smooth_penalty': -0.05,
    }


def get_image_matching_reward_config() -> dict:
    """Reward focused on visual matching"""
    return {
        'depth': 1.0,
        'rgb': 0.5,
        'smooth_penalty': -0.05,
        'action_penalty': -0.01,
    }


def get_balanced_reward_config() -> dict:
    """Balanced reward combining multiple objectives"""
    return {
        'reach': 0.7,
        'coverage': 0.3,
        'height_penalty': -0.05,
        'collision_penalty': -0.2,
        'smooth_penalty': -0.02,
        'action_penalty': -0.005,
    }


# ============== Utility Functions ==============

def create_reward_function(config_name: str = 'balanced') -> IsaacRewardFunction:
    """
    Create a reward function with preset configuration.
    
    Args:
        config_name: 'reach', 'coverage', 'image_matching', or 'balanced'
    
    Returns:
        IsaacRewardFunction instance
    """
    configs = {
        'reach': get_reach_reward_config(),
        'coverage': get_coverage_reward_config(),
        'image_matching': get_image_matching_reward_config(),
        'balanced': get_balanced_reward_config(),
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config: {config_name}. Choose from {list(configs.keys())}")
    
    return IsaacRewardFunction(configs[config_name])
