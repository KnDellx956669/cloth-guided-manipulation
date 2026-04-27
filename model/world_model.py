"""
World Model combining Perception and Dynamics networks.

The world model integrates a perception network and a dynamics network
to enable end-to-end learning and prediction:
    1. Perception: RGB-D observation -> state representation
    2. Dynamics: state + action -> next state
    3. Optional: next state -> next observation (reconstruction)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union


class WorldModel(nn.Module):
    """
    Combines perception and dynamics networks into an end-to-end world model.
    
    Pipeline:
        RGB-D observation → Perception Network → State representation
        State + Action → Dynamics Network → Next state prediction
    
    Supports different state representations:
    - Explicit: Ball position + cloth keypoints
    - Latent: Compressed latent vector
    """
    
    def __init__(self,
                 perception_net: nn.Module,
                 dynamics_net: nn.Module,
                 perception_output_mode: str = 'explicit',
                 use_reconstruction: bool = False):
        """
        Args:
            perception_net: Trained perception network (from perception_net.py)
            dynamics_net: Trained dynamics network (from dynamics_net.py)
            perception_output_mode: 'latent' or 'explicit'
            use_reconstruction: If True, reconstruct next observation from next state
        """
        super(WorldModel, self).__init__()
        
        self.perception_net = perception_net
        self.dynamics_net = dynamics_net
        self.perception_output_mode = perception_output_mode
        self.use_reconstruction = use_reconstruction
        
        # Infer state dimension
        if hasattr(dynamics_net, 'state_dim'):
            self.state_dim = dynamics_net.state_dim
        elif hasattr(dynamics_net, 'particle_state_dim'):
            # For GNN: infer from particle_state_dim and num_particles
            self.state_dim = dynamics_net.particle_state_dim * dynamics_net.num_particles
        else:
            self.state_dim = None
    
    def encode(self, rgb_d: torch.Tensor) -> torch.Tensor:
        """
        Perception encoding: RGB-D → state
        
        Args:
            rgb_d: [B, 4, H, W] - RGB-D observation
        
        Returns:
            state: [B, state_dim] or [B, latent_dim]
        """
        if self.perception_output_mode == 'latent':
            # Latent mode: direct encoding
            state = self.perception_net.encode(rgb_d)  # [B, latent_dim]
        else:
            # Explicit mode: encode output
            output = self.perception_net(rgb_d)
            # Flatten explicit outputs
            ball_pos = output['ball_pos']  # [B, 3]
            cloth_points = output['cloth_keypoints']  # [B, K, 3]
            state = torch.cat([
                ball_pos,
                cloth_points.reshape(ball_pos.shape[0], -1)
            ], dim=1)
        
        return state
    
    def predict(self, state: torch.Tensor, 
                action: torch.Tensor) -> torch.Tensor:
        """
        Dynamics prediction: state + action → next_state
        
        Args:
            state: [B, state_dim] - current state
            action: [B, action_dim] - control action
        
        Returns:
            next_state: [B, state_dim]
        """
        # Handle different dynamics network types
        from .dynamics_net import GNNDynamics
        
        if isinstance(self.dynamics_net, GNNDynamics):
            # GNN expects particle states [B, N, 3]
            batch_size = state.shape[0]
            particle_states = state.reshape(
                batch_size, 
                self.dynamics_net.num_particles,
                self.dynamics_net.particle_state_dim
            )
            next_states = self.dynamics_net(particle_states, action)
            next_state = next_states.reshape(batch_size, -1)
        else:
            # MLP or Transformer
            next_state = self.dynamics_net(state, action)
        
        return next_state
    
    def forward(self, rgb_d: torch.Tensor, 
                action: torch.Tensor,
                return_intermediate: bool = False) -> Union[torch.Tensor, Dict]:
        """
        Forward pass: RGB-D + action → next state
        
        Args:
            rgb_d: [B, 4, H, W] - RGB-D observation
            action: [B, action_dim] - action
            return_intermediate: If True, return intermediate states for analysis
        
        Returns:
            next_state: [B, state_dim]
            or dict with intermediate values if return_intermediate=True
        """
        # Step 1: Perception - extract state from observation
        state = self.encode(rgb_d)
        
        # Step 2: Dynamics - predict next state
        next_state = self.predict(state, action)
        
        if return_intermediate:
            return {
                'state': state,
                'next_state': next_state,
                'action': action,
            }
        
        return next_state
    
    def rollout(self, rgb_d: torch.Tensor,
                action_sequence: torch.Tensor,
                return_trajectory: bool = True) -> Union[List[torch.Tensor], Tuple]:
        """
        Perform multi-step rollout of the world model.
        
        Args:
            rgb_d: [B, 4, H, W] - Initial RGB-D observation
            action_sequence: [B, T, action_dim] - Action sequence (T timesteps)
            return_trajectory: If True, return state trajectory; else only final state
        
        Returns:
            If return_trajectory:
                trajectory: List of [B, state_dim] - state at each timestep
            Else:
                final_state: [B, state_dim]
        """
        batch_size, horizon, action_dim = action_sequence.shape
        
        # Extract initial state from observation
        state = self.encode(rgb_d)
        
        if return_trajectory:
            trajectory = [state]
        
        # Rollout through time
        for t in range(horizon):
            action = action_sequence[:, t, :]  # [B, action_dim]
            state = self.predict(state, action)  # [B, state_dim]
            
            if return_trajectory:
                trajectory.append(state)
        
        if return_trajectory:
            return trajectory
        else:
            return state
    
    def get_state_dict(self) -> Dict:
        """Get state dictionaries of both networks"""
        return {
            'perception': self.perception_net.state_dict(),
            'dynamics': self.dynamics_net.state_dict(),
        }
    
    def load_state_dict(self, state_dict: Dict, strict: bool = True):
        """Load state dictionaries for both networks"""
        if isinstance(state_dict, dict) and 'perception' in state_dict:
            self.perception_net.load_state_dict(state_dict['perception'], strict=strict)
            self.dynamics_net.load_state_dict(state_dict['dynamics'], strict=strict)
        else:
            # Assume old format
            super().load_state_dict(state_dict, strict=strict)


class LatentWorldModel(nn.Module):
    """
    Specialized world model for latent space training.
    
    Better supports joint training of perception and dynamics networks
    in a shared latent space.
    """
    
    def __init__(self,
                 perception_net: nn.Module,
                 dynamics_net: nn.Module,
                 latent_dim: int = 64,
                 use_vae: bool = False):
        """
        Args:
            perception_net: Perception network (should output latent_dim)
            dynamics_net: Dynamics network (should accept/output latent_dim)
            latent_dim: Dimension of latent space
            use_vae: If True, apply VAE loss for perception
        """
        super(LatentWorldModel, self).__init__()
        
        self.perception_net = perception_net
        self.dynamics_net = dynamics_net
        self.latent_dim = latent_dim
        self.use_vae = use_vae
    
    def encode(self, rgb_d: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent state"""
        latent = self.perception_net.encode(rgb_d)  # [B, latent_dim]
        return latent
    
    def predict(self, latent: torch.Tensor, 
                action: torch.Tensor) -> torch.Tensor:
        """Predict next latent state from latent state + action"""
        next_latent = self.dynamics_net(latent, action)
        return next_latent
    
    def forward(self, rgb_d: torch.Tensor, 
                action: torch.Tensor) -> torch.Tensor:
        """Forward: RGB-D + action → next latent state"""
        latent = self.encode(rgb_d)
        next_latent = self.predict(latent, action)
        return next_latent


class ContrastiveWorldModel(nn.Module):
    """
    World model with contrastive learning objective.
    
    Uses contrastive loss to learn a good state representation
    where similar states (from different rollouts) are close
    in latent space.
    """
    
    def __init__(self,
                 perception_net: nn.Module,
                 dynamics_net: nn.Module,
                 projection_dim: int = 128):
        """
        Args:
            perception_net: Perception network
            dynamics_net: Dynamics network
            projection_dim: Dimension for contrastive projection head
        """
        super(ContrastiveWorldModel, self).__init__()
        
        self.perception_net = perception_net
        self.dynamics_net = dynamics_net
        
        # Projection head for contrastive learning
        state_dim = getattr(dynamics_net, 'state_dim', None)
        if state_dim is not None:
            self.projection_head = nn.Sequential(
                nn.Linear(state_dim, state_dim),
                nn.ReLU(inplace=True),
                nn.Linear(state_dim, projection_dim),
            )
        else:
            self.projection_head = None
    
    def encode(self, rgb_d: torch.Tensor) -> torch.Tensor:
        """Encode observation to state"""
        if hasattr(self.perception_net, 'encode'):
            state = self.perception_net.encode(rgb_d)
        else:
            state = self.perception_net(rgb_d)
        return state
    
    def project(self, state: torch.Tensor) -> torch.Tensor:
        """Project state for contrastive learning"""
        if self.projection_head is not None:
            return self.projection_head(state)
        return state
    
    def forward(self, rgb_d: torch.Tensor,
                action: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning states and projections.
        
        Returns:
            dict with:
            - 'state': current state
            - 'next_state': predicted next state
            - 'projection': projection of current state
            - 'next_projection': projection of next state
        """
        state = self.encode(rgb_d)
        
        # Predict next state
        from .dynamics_net import GNNDynamics
        if isinstance(self.dynamics_net, GNNDynamics):
            batch_size = state.shape[0]
            particle_states = state.reshape(
                batch_size,
                self.dynamics_net.num_particles,
                self.dynamics_net.particle_state_dim
            )
            next_state = self.dynamics_net(particle_states, action)
            next_state = next_state.reshape(batch_size, -1)
        else:
            next_state = self.dynamics_net(state, action)
        
        return {
            'state': state,
            'next_state': next_state,
            'projection': self.project(state),
            'next_projection': self.project(next_state),
        }


# ============== Loss Functions ==============

class WorldModelLoss(nn.Module):
    """Combined loss for world model training"""
    
    def __init__(self,
                 dynamics_loss_type: str = 'mse',
                 perception_loss_type: str = 'mse',
                 dynamics_weight: float = 1.0,
                 perception_weight: float = 0.1):
        """
        Args:
            dynamics_loss_type: 'mse' or 'l1'
            perception_loss_type: 'mse' or 'l1'
            dynamics_weight: Weight for dynamics prediction loss
            perception_weight: Weight for perception loss
        """
        super(WorldModelLoss, self).__init__()
        
        if dynamics_loss_type == 'mse':
            self.dynamics_loss_fn = nn.MSELoss()
        elif dynamics_loss_type == 'l1':
            self.dynamics_loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown dynamics_loss_type: {dynamics_loss_type}")
        
        if perception_loss_type == 'mse':
            self.perception_loss_fn = nn.MSELoss()
        elif perception_loss_type == 'l1':
            self.perception_loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown perception_loss_type: {perception_loss_type}")
        
        self.dynamics_weight = dynamics_weight
        self.perception_weight = perception_weight
    
    def forward(self, 
                pred_next_state: torch.Tensor,
                target_next_state: torch.Tensor,
                pred_state: Optional[torch.Tensor] = None,
                target_state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute loss.
        
        Args:
            pred_next_state: Predicted next state
            target_next_state: Ground truth next state
            pred_state: (Optional) Predicted current state
            target_state: (Optional) Ground truth current state
        
        Returns:
            dict with individual and total losses
        """
        # Dynamics loss
        dynamics_loss = self.dynamics_loss_fn(pred_next_state, target_next_state)
        
        # Perception loss (optional)
        perception_loss = torch.tensor(0.0, device=pred_next_state.device)
        if pred_state is not None and target_state is not None:
            perception_loss = self.perception_loss_fn(pred_state, target_state)
        
        # Total loss
        total_loss = (self.dynamics_weight * dynamics_loss + 
                     self.perception_weight * perception_loss)
        
        return {
            'total': total_loss,
            'dynamics': dynamics_loss,
            'perception': perception_loss,
        }


class ContrastiveLoss(nn.Module):
    """Contrastive loss for world model training"""
    
    def __init__(self, temperature: float = 0.1):
        """
        Args:
            temperature: Temperature for softmax scaling
        """
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, projection_1: torch.Tensor,
                projection_2: torch.Tensor) -> torch.Tensor:
        """
        Compute NT-Xent loss (Normalized Temperature-scaled Cross Entropy).
        
        Args:
            projection_1: [B, D] - projections of state 1
            projection_2: [B, D] - projections of state 2
        
        Returns:
            loss: Contrastive loss
        """
        # Normalize projections
        projection_1 = F.normalize(projection_1, dim=-1)
        projection_2 = F.normalize(projection_2, dim=-1)
        
        batch_size = projection_1.shape[0]
        
        # Compute similarity matrix
        similarity = torch.mm(projection_1, projection_2.T) / self.temperature
        
        # Create labels (diagonal elements are positives)
        labels = torch.arange(batch_size, device=projection_1.device)
        
        # Compute cross-entropy loss
        loss_1 = F.cross_entropy(similarity, labels)
        loss_2 = F.cross_entropy(similarity.T, labels)
        
        loss = (loss_1 + loss_2) / 2
        
        return loss


if __name__ == '__main__':
    print("Testing WorldModel...")
    
    # Mock networks for testing
    from perception_net import PerceptionNet
    from dynamics_net import MLPDynamics
    
    # Create networks
    perception = PerceptionNet(
        output_mode='explicit',
        num_cloth_keypoints=16,
    )
    
    state_dim = 3 + 16 * 3  # ball + cloth keypoints
    dynamics = MLPDynamics(
        state_dim=state_dim,
        action_dim=4,
    )
    
    # Create world model
    world_model = WorldModel(perception, dynamics, perception_output_mode='explicit')
    
    # Test data
    rgb_d = torch.randn(4, 4, 224, 224)
    action = torch.randn(4, 4)
    
    # Forward pass
    next_state = world_model(rgb_d, action)
    print(f"Next state shape: {next_state.shape}")
    
    # Rollout
    action_sequence = torch.randn(4, 5, 4)  # 5 timesteps
    trajectory = world_model.rollout(rgb_d, action_sequence)
    print(f"Trajectory length: {len(trajectory)}")
    print(f"First state shape: {trajectory[0].shape}")
    
    print("\nWorldModel tests passed!")
