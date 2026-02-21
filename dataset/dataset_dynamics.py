"""
Dataset classes for Dynamics Network training.

Loads (state_t, action_t, state_{t+1}) triplets.
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Optional


class DynamicsDataset(Dataset):
    """
    Dataset for dynamics network training.
    
    Loads (state_t, action_t, state_{t+1}) triplets.
    """
    
    def __init__(self,
                 data_dir: str,
                 state_representation: str = 'explicit'):
        """
        Args:
            data_dir: Path to data directory containing episode folders
            state_representation: 'explicit' or 'particle'
        """
        self.data_dir = data_dir
        self.state_representation = state_representation
        
        # Collect all transitions
        self.transitions = []
        self._collect_transitions()
    
    def _collect_transitions(self):
        """Scan data directory and collect all state-action-nextstate triplets"""
        if not os.path.exists(self.data_dir):
            raise ValueError(f"Data directory not found: {self.data_dir}")
        
        # List all episode directories
        for episode_name in sorted(os.listdir(self.data_dir)):
            episode_dir = os.path.join(self.data_dir, episode_name)
            if not os.path.isdir(episode_dir):
                continue
            
            # Try loading from transitions.pkl first
            transitions_path = os.path.join(episode_dir, 'transitions.pkl')
            if os.path.exists(transitions_path):
                with open(transitions_path, 'rb') as f:
                    transitions_data = pickle.load(f)
                
                states = transitions_data['states']
                actions = transitions_data['actions']
                
                # Create triplets
                for i in range(len(actions)):
                    self.transitions.append({
                        'state': states[i],
                        'action': actions[i],
                        'next_state': states[i + 1],
                    })
            else:
                # Fall back to individual files
                state_files = []
                for filename in sorted(os.listdir(episode_dir)):
                    if filename.endswith('_state.npy'):
                        frame_idx = int(filename.split('_')[0])
                        state_files.append(frame_idx)
                
                # Create triplets from consecutive states
                for i in range(len(state_files) - 1):
                    state_path = os.path.join(episode_dir, f'{state_files[i]:02d}_state.npy')
                    action_path = os.path.join(episode_dir, f'{state_files[i]:02d}_action.npy')
                    next_state_path = os.path.join(episode_dir, f'{state_files[i + 1]:02d}_state.npy')
                    
                    if os.path.exists(state_path) and os.path.exists(action_path) and os.path.exists(next_state_path):
                        self.transitions.append({
                            'state': state_path,
                            'action': action_path,
                            'next_state': next_state_path,
                        })
        
        print(f"Loaded {len(self.transitions)} dynamics transitions from {self.data_dir}")
    
    def __len__(self) -> int:
        return len(self.transitions)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            dict with keys:
            - 'state': state representation
            - 'action': [4] action vector
            - 'next_state': next state representation
        """
        transition = self.transitions[idx]
        
        # Load state and next state
        if isinstance(transition['state'], str):
            state = np.load(transition['state']).astype(np.float32)
            next_state = np.load(transition['next_state']).astype(np.float32)
            action = np.load(transition['action']).astype(np.float32)
        else:
            state = transition['state'].astype(np.float32)
            next_state = transition['next_state'].astype(np.float32)
            action = transition['action'].astype(np.float32)
        
        return {
            'state': torch.from_numpy(state).float(),
            'action': torch.from_numpy(action).float(),
            'next_state': torch.from_numpy(next_state).float(),
        }


class DynamicsDatasetWithParticles(DynamicsDataset):
    """
    Specialized dynamics dataset for particle-based state representation.
    
    Handles variable-size particle clouds with proper batching.
    """
    
    def __init__(self,
                 data_dir: str,
                 normalize_particles: bool = True):
        """
        Args:
            data_dir: Path to data directory
            normalize_particles: Whether to normalize particle positions
        """
        super().__init__(data_dir, state_representation='particle')
        self.normalize_particles = normalize_particles
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get training sample with particle normalization"""
        sample = super().__getitem__(idx)
        
        if self.normalize_particles:
            # Normalize particles to [-1, 1] range
            state = sample['state']
            next_state = sample['next_state']
            
            # Compute mean and std for normalization
            all_particles = np.vstack([state, next_state])
            mean = all_particles.mean(axis=0)
            std = all_particles.std(axis=0) + 1e-8
            
            state = (state - mean) / std
            next_state = (next_state - mean) / std
            
            sample['state'] = torch.from_numpy(state).float()
            sample['next_state'] = torch.from_numpy(next_state).float()
        
        return sample


# ============== DataLoader Utilities ==============

def create_dynamics_dataloader(data_dir: str,
                              batch_size: int = 32,
                              shuffle: bool = True,
                              num_workers: int = 4,
                              use_particles: bool = False) -> DataLoader:
    """
    Create a PyTorch DataLoader for dynamics data.
    
    Args:
        data_dir: Path to dynamics data directory
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        use_particles: Whether to use particle-based representation
    
    Returns:
        DataLoader instance
    """
    if use_particles:
        dataset = DynamicsDatasetWithParticles(data_dir)
    else:
        dataset = DynamicsDataset(data_dir)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return dataloader


if __name__ == '__main__':
    print("Testing Dynamics Dataset classes...")
    
    # Test dynamics dataset
    print("\n1. Testing DynamicsDataset...")
    try:
        dynamics_dataset = DynamicsDataset("data/dynamics_data")
        print(f"Dynamics dataset size: {len(dynamics_dataset)}")
        if len(dynamics_dataset) > 0:
            sample = dynamics_dataset[0]
            print(f"State shape: {sample['state'].shape}")
            print(f"Action shape: {sample['action'].shape}")
            print(f"Next state shape: {sample['next_state'].shape}")
    except Exception as e:
        print(f"Could not load dynamics data: {e}")
    
    # Test particle-based dataset
    print("\n2. Testing DynamicsDatasetWithParticles...")
    try:
        particle_dataset = DynamicsDatasetWithParticles("data/dynamics_data")
        print(f"Particle dataset size: {len(particle_dataset)}")
        if len(particle_dataset) > 0:
            sample = particle_dataset[0]
            print(f"State shape: {sample['state'].shape}")
            print(f"Action shape: {sample['action'].shape}")
            print(f"Next state shape: {sample['next_state'].shape}")
    except Exception as e:
        print(f"Could not load particle data: {e}")
    
    print("\nDataset tests completed!")
