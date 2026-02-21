"""
Dynamics Network for predicting state transitions.

The dynamics network predicts the next state given current state and action:
    s_{t+1} = f(s_t, a_t)

Supports multiple architectures:
1. MLP: For vector state representations
2. GNN: For point cloud / particle state representations
3. Transformer: For sequence modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union


# ============== MLP-based Dynamics ==============

class MLPDynamics(nn.Module):
    """
    Multi-layer perceptron for dynamics prediction.
    
    Input: state vector (concatenated ball position + cloth keypoints)
           + action vector (4D rod movements)
    Output: next state vector or state delta
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int = 4,
                 hidden_dims: List[int] = None,
                 output_delta: bool = True,
                 dropout_rate: float = 0.1):
        """
        Args:
            state_dim: Dimension of state vector
            action_dim: Dimension of action vector
            hidden_dims: List of hidden layer dimensions
            output_delta: If True, predict delta; else predict next state
            dropout_rate: Dropout probability
        """
        super(MLPDynamics, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.output_delta = output_delta
        
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        
        # Input layer: concatenate state and action
        input_dim = state_dim + action_dim
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.trunk = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Linear(prev_dim, state_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: [B, state_dim] - current state
            action: [B, action_dim] - control action
        
        Returns:
            next_state or delta: [B, state_dim]
        """
        # Concatenate state and action
        x = torch.cat([state, action], dim=-1)
        
        # Pass through network
        x = self.trunk(x)
        output = self.output_layer(x)
        
        # If predicting delta, add to current state
        if self.output_delta:
            output = state + output
        
        return output


# ============== GNN-based Dynamics ==============

class EdgeConvBlock(nn.Module):
    """Edge convolution block for graph neural networks"""
    
    def __init__(self, in_channels: int, out_channels: int, k: int = 20):
        """
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            k: Number of nearest neighbors
        """
        super(EdgeConvBlock, self).__init__()
        self.k = k
        
        # MLPs for edge features
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_channels),
        )
        
        self.bn = nn.BatchNorm1d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] - node features (B: batch, N: num_nodes, C: channels)
        
        Returns:
            x_out: [B, N, out_channels]
        """
        batch_size, num_nodes, in_channels = x.shape
        
        # Compute pairwise distances for KNN
        # [B, N, N]
        distances = torch.cdist(x, x)
        
        # Get k nearest neighbors (including self)
        _, knn_indices = torch.topk(distances, self.k, dim=2, largest=False)
        
        # Gather neighbor features
        batch_indices = torch.arange(batch_size, device=x.device)[:, None, None]
        neighbors = x[batch_indices, knn_indices]  # [B, N, k, C]
        
        # Expand center nodes
        x_expanded = x.unsqueeze(2).expand(-1, -1, self.k, -1)  # [B, N, k, C]
        
        # Concatenate center and neighbor features
        edge_features = torch.cat([x_expanded, neighbors], dim=-1)  # [B, N, k, 2C]
        
        # Reshape for MLP
        edge_features = edge_features.reshape(batch_size * num_nodes * self.k, 
                                             in_channels * 2)
        
        # Pass through MLP
        out = self.mlp(edge_features)  # [B*N*k, out_channels]
        
        # Reshape and aggregate
        out = out.reshape(batch_size, num_nodes, self.k, -1)
        out = out.max(dim=2)[0]  # Max pooling over neighbors
        
        out = self.bn(out.reshape(-1, out.shape[-1]))
        out = out.reshape(batch_size, num_nodes, -1)
        
        return out


class GNNDynamics(nn.Module):
    """
    Graph Neural Network for particle/cloth dynamics prediction.
    
    Models cloth as a particle graph where:
    - Nodes are cloth particles
    - Edges connect nearby particles
    """
    
    def __init__(self,
                 particle_state_dim: int = 3,  # x, y, z per particle
                 action_dim: int = 4,
                 num_particles: int = 400,  # For cloth_resolution=20: 20*20=400
                 num_gnn_layers: int = 3,
                 hidden_dim: int = 64,
                 k: int = 16,  # Number of nearest neighbors
                 output_delta: bool = True):
        """
        Args:
            particle_state_dim: Dimension per particle (typically 3 for x,y,z)
            action_dim: Dimension of action (4 for 4 rods)
            num_particles: Number of particles/nodes
            num_gnn_layers: Number of graph convolution layers
            hidden_dim: Hidden dimension in MLPs
            k: Number of nearest neighbors for edge convolution
            output_delta: If True, predict delta; else predict next state
        """
        super(GNNDynamics, self).__init__()
        
        self.particle_state_dim = particle_state_dim
        self.action_dim = action_dim
        self.num_particles = num_particles
        self.output_delta = output_delta
        
        # Encode actions to node features (broadcast to all particles)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Node encoder
        self.node_encoder = nn.Linear(particle_state_dim, hidden_dim)
        
        # GNN layers
        self.gnn_layers = nn.ModuleList([
            EdgeConvBlock(hidden_dim, hidden_dim, k=k)
            for _ in range(num_gnn_layers)
        ])
        
        # State predictor
        self.state_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, particle_state_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, particle_states: torch.Tensor, 
                action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            particle_states: [B, N, particle_state_dim] - positions of N particles
            action: [B, action_dim] - robot actions
        
        Returns:
            next_particle_states: [B, N, particle_state_dim]
        """
        batch_size, num_particles, state_dim = particle_states.shape
        
        # Encode actions
        action_features = self.action_encoder(action)  # [B, hidden_dim]
        action_features = action_features.unsqueeze(1)  # [B, 1, hidden_dim]
        action_features = action_features.expand(-1, num_particles, -1)  # [B, N, hidden_dim]
        
        # Encode particle states
        node_features = self.node_encoder(particle_states)  # [B, N, hidden_dim]
        
        # Combine with action
        x = node_features + action_features  # [B, N, hidden_dim]
        
        # Apply GNN layers
        for gnn_layer in self.gnn_layers:
            x = gnn_layer(x)
            x = x + node_features  # Skip connection
        
        # Predict state delta/next state
        delta = self.state_predictor(x)  # [B, N, state_dim]
        
        if self.output_delta:
            next_states = particle_states + delta
        else:
            next_states = delta
        
        return next_states


# ============== Transformer-based Dynamics ==============

class TransformerDynamics(nn.Module):
    """
    Transformer-based dynamics network for sequential prediction.
    
    Can predict multiple timesteps ahead or model temporal correlations.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int = 4,
                 hidden_dim: int = 128,
                 num_heads: int = 4,
                 num_layers: int = 2,
                 forecast_horizon: int = 1,
                 dropout_rate: float = 0.1):
        """
        Args:
            state_dim: Dimension of state vector
            action_dim: Dimension of action
            hidden_dim: Transformer hidden dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            forecast_horizon: Number of timesteps to predict ahead
            dropout_rate: Dropout probability
        """
        super(TransformerDynamics, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.forecast_horizon = forecast_horizon
        
        # Input embedding
        self.state_encoder = nn.Linear(state_dim, hidden_dim)
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.temporal_encoder = nn.Embedding(forecast_horizon + 1, hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout_rate,
            batch_first=True,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim * forecast_horizon),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0, 0.02)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: [B, state_dim] - current state
            action: [B, action_dim] - action
        
        Returns:
            predictions: [B, forecast_horizon, state_dim]
        """
        batch_size = state.shape[0]
        
        # Encode inputs
        state_emb = self.state_encoder(state)  # [B, hidden_dim]
        action_emb = self.action_encoder(action)  # [B, hidden_dim]
        
        # Create sequence: [state, action, padding, ...]
        sequence = state_emb.unsqueeze(1) + action_emb.unsqueeze(1)  # [B, 1, hidden_dim]
        
        # Add temporal embeddings
        time_ids = torch.arange(self.forecast_horizon, device=state.device)
        time_emb = self.temporal_encoder(time_ids)  # [forecast_horizon, hidden_dim]
        time_emb = time_emb.unsqueeze(0).expand(batch_size, -1, -1)  # [B, horizon, hidden_dim]
        
        # Concatenate state/action with time embeddings
        x = torch.cat([sequence, time_emb], dim=1)  # [B, 1+horizon, hidden_dim]
        
        # Transformer
        x = self.transformer(x)  # [B, 1+horizon, hidden_dim]
        
        # Take only the forecast part (skip the input state)
        x = x[:, 1:, :]  # [B, forecast_horizon, hidden_dim]
        
        # Project to predictions
        # Flatten for projection
        x = x.reshape(batch_size * self.forecast_horizon, -1)
        predictions = self.output_projection(x)  # [B*horizon, state_dim]
        predictions = predictions.reshape(batch_size, self.forecast_horizon, self.state_dim)
        
        return predictions


# ============== Loss Functions ==============

class DynamicsLoss(nn.Module):
    """Loss function for dynamics prediction"""
    
    def __init__(self, loss_type: str = 'mse', reduction: str = 'mean'):
        """
        Args:
            loss_type: 'mse' or 'l1'
            reduction: 'mean' or 'sum'
        """
        super(DynamicsLoss, self).__init__()
        self.loss_type = loss_type
        self.reduction = reduction
        
        if loss_type == 'mse':
            self.loss_fn = nn.MSELoss(reduction=reduction)
        elif loss_type == 'l1':
            self.loss_fn = nn.L1Loss(reduction=reduction)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
    
    def forward(self, predictions: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss.
        
        Args:
            predictions: Model predictions
            targets: Ground truth
        
        Returns:
            loss: Scalar loss value
        """
        return self.loss_fn(predictions, targets)


if __name__ == '__main__':
    print("Testing Dynamics Networks...")
    
    # Test MLP Dynamics
    print("\n1. Testing MLPDynamics...")
    state_dim = 51  # 3 (ball) + 16*3 (cloth keypoints)
    action_dim = 4
    
    mlp_dyn = MLPDynamics(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=[256, 256, 256],
    )
    
    state = torch.randn(8, state_dim)
    action = torch.randn(8, action_dim)
    next_state = mlp_dyn(state, action)
    print(f"Input state: {state.shape}")
    print(f"Output next_state: {next_state.shape}")
    
    # Test GNN Dynamics
    print("\n2. Testing GNNDynamics...")
    gnn_dyn = GNNDynamics(
        particle_state_dim=3,
        action_dim=4,
        num_particles=400,
        num_gnn_layers=3,
    )
    
    particle_states = torch.randn(8, 400, 3)
    action = torch.randn(8, 4)
    next_states = gnn_dyn(particle_states, action)
    print(f"Input particle states: {particle_states.shape}")
    print(f"Output next states: {next_states.shape}")
    
    # Test Transformer Dynamics
    print("\n3. Testing TransformerDynamics...")
    transformer_dyn = TransformerDynamics(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        forecast_horizon=5,
    )
    
    state = torch.randn(8, state_dim)
    action = torch.randn(8, action_dim)
    predictions = transformer_dyn(state, action)
    print(f"Input state: {state.shape}")
    print(f"Output predictions (5 steps): {predictions.shape}")
    
    print("\nAll dynamics tests passed!")
