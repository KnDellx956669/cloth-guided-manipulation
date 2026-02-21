"""
Dynamics Network Training Data Generator

Generates (state_t, action_t, state_{t+1}) triplets for training
the dynamics network.

The dynamics network learns to predict state transitions:
    s_{t+1} = f(s_t, a_t)

Data structure:
    episode_dir/
        ├── 0_state.npy           # State representation at t=0
        ├── 1_action.npy          # Action from t=0 to t=1
        ├── 1_state.npy           # State at t=1
        ├── 2_action.npy
        ├── 2_state.npy
        └── ...
"""

import os
import pickle
import numpy as np
import torch
from env.isaac_env import IsaacEnv
import multiprocessing as mp
import time

from utils import load_yaml, get_current_YYYY_MM_DD_hh_mm_ss_ms, set_seed


def save_dynamics_data(info):
    """
    Generate dynamics training data for one worker.
    
    Args:
        info: dict containing:
            - base_epi: starting episode index
            - n_epi_per_worker: number of episodes per worker
            - thread_idx: thread index for random seed
            - state_encoder: function to encode observation to state
    """
    base_epi = info["base_epi"]
    n_epi_per_worker = info["n_epi_per_worker"]
    thread_idx = info["thread_idx"]
    
    # Load config
    config = load_yaml("config/data_gen/dynamics.yaml")
    
    # Extract config parameters
    data_dir = config['dataset']['folder']
    n_timestep = config['dataset']['n_timestep']
    num_cloth_keypoints = config['dataset']['num_cloth_keypoints']
    state_representation = config['dataset']['state_representation']  # 'explicit' or 'particle'
    action_dim = 4
    
    # Create environment
    env = IsaacEnv(config)
    
    # Set random seed
    np.random.seed(round(time.time() * 1000 + thread_idx) % 2 ** 32)
    
    # Create data directory
    os.makedirs(data_dir, exist_ok=True)
    
    idx_episode = base_epi
    while idx_episode < base_epi + n_epi_per_worker:
        print(f"[Worker {thread_idx}] Generating episode {idx_episode}")
        
        # Reset environment
        obs = env.reset()
        
        # Create episode directory
        epi_dir = os.path.join(data_dir, f'{idx_episode:06d}')
        os.makedirs(epi_dir, exist_ok=True)
        
        # Get initial state
        state = extract_state(env, state_representation, num_cloth_keypoints)
        
        # Save initial state
        save_state(state, epi_dir, 0, state_representation)
        
        # Generate trajectory
        valid = True
        states_trajectory = [state]
        actions_trajectory = []
        
        for idx_timestep in range(n_timestep):
            # Sample random action
            action = env.sample_action(1)[0][0]  # [4]
            
            # Step environment
            obs, reward, done, info = env.step(action)
            
            if obs is None:
                print(f"[Worker {thread_idx}] Episode {idx_episode} failed at step {idx_timestep}")
                valid = False
                break
            
            # Extract next state
            next_state = extract_state(env, state_representation, num_cloth_keypoints)
            
            # Save transition data
            save_action(action, epi_dir, idx_timestep)
            save_state(next_state, epi_dir, idx_timestep + 1, state_representation)
            
            # Track for triplet saving
            states_trajectory.append(next_state)
            actions_trajectory.append(action)
        
        # Save transition triplets
        if valid and len(states_trajectory) > 1:
            save_transitions(
                states_trajectory,
                actions_trajectory,
                epi_dir,
                state_representation
            )
            idx_episode += 1
    
    # Close environment
    env.close()
    print(f"[Worker {thread_idx}] Finished. Generated {n_epi_per_worker} episodes.")


def extract_state(env: IsaacEnv, 
                  state_representation: str,
                  num_cloth_keypoints: int) -> np.ndarray:
    """
    Extract state representation from environment.
    
    Args:
        env: IsaacEnv instance
        state_representation: 'explicit' or 'particle'
        num_cloth_keypoints: number of cloth keypoints (for explicit mode)
    
    Returns:
        state: state vector or particle positions
    """
    if state_representation == 'explicit':
        # Explicit state: [ball_pos (3), cloth_keypoints (K*3)]
        ball_pos = env.get_ball_position()  # [3]
        cloth_pos = env.get_cloth_positions()  # [N, 3]
        
        # Extract cloth keypoints using FPS
        cloth_keypoints = extract_cloth_keypoints(cloth_pos, num_cloth_keypoints)  # [K, 3]
        
        # Concatenate
        state = np.concatenate([ball_pos, cloth_keypoints.flatten()])
        return state.astype(np.float32)
    
    elif state_representation == 'particle':
        # Particle state: [ball_pos (1, 3), cloth_particles (N, 3)]
        ball_pos = env.get_ball_position()  # [3]
        cloth_pos = env.get_cloth_positions()  # [N, 3]
        
        # Concatenate all particles
        all_particles = np.vstack([ball_pos.reshape(1, 3), cloth_pos])  # [N+1, 3]
        return all_particles.astype(np.float32)
    
    else:
        raise ValueError(f"Unknown state_representation: {state_representation}")


def extract_cloth_keypoints(cloth_particles: np.ndarray,
                            num_keypoints: int = 16) -> np.ndarray:
    """
    Extract keypoint positions using farthest point sampling.
    
    Args:
        cloth_particles: [N, 3] cloth particle positions
        num_keypoints: number of keypoints to extract
    
    Returns:
        keypoints: [K, 3] keypoint positions
    """
    n_particles = cloth_particles.shape[0]
    
    if n_particles <= num_keypoints:
        # Pad with zeros if fewer particles than keypoints
        keypoints = np.zeros((num_keypoints, 3))
        keypoints[:n_particles] = cloth_particles
        return keypoints
    
    # Farthest point sampling
    sampled_indices = farthest_point_sampling(cloth_particles, num_keypoints)
    keypoints = cloth_particles[sampled_indices]
    
    return keypoints


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Farthest point sampling algorithm.
    
    Args:
        points: [N, 3] or [N, D] point cloud
        n_samples: number of samples to draw
    
    Returns:
        indices: [n_samples] indices of sampled points
    """
    n_points = points.shape[0]
    
    # Initialize: choose random point
    indices = np.zeros(n_samples, dtype=np.int32)
    indices[0] = np.random.randint(0, n_points)
    
    # Compute distance from first point to all others
    distances = np.full(n_points, np.inf)
    
    for i in range(1, n_samples):
        # Update distances
        last_point = points[indices[i - 1]]
        dist_to_last = np.linalg.norm(points - last_point, axis=1)
        distances = np.minimum(distances, dist_to_last)
        
        # Choose point with maximum minimum distance
        indices[i] = np.argmax(distances)
    
    return indices


def save_state(state: np.ndarray, save_dir: str, idx: int, 
               state_representation: str):
    """
    Save state representation.
    
    Args:
        state: state vector or particle positions
        save_dir: directory to save files
        idx: frame index
        state_representation: 'explicit' or 'particle'
    """
    state_path = os.path.join(save_dir, f'{idx:02d}_state.npy')
    with open(state_path, 'wb') as f:
        np.save(f, state)


def save_action(action: np.ndarray, save_dir: str, idx: int):
    """
    Save action.
    
    Args:
        action: [4] action vector (4 rod heights)
        save_dir: directory to save files
        idx: action index (action from t to t+1)
    """
    action_path = os.path.join(save_dir, f'{idx:02d}_action.npy')
    with open(action_path, 'wb') as f:
        np.save(f, action.astype(np.float32))


def save_transitions(states: list,
                    actions: list,
                    save_dir: str,
                    state_representation: str):
    """
    Save all state-action-nextstate triplets as a single file for efficient loading.
    
    Args:
        states: list of state arrays
        actions: list of action arrays
        save_dir: directory to save files
        state_representation: 'explicit' or 'particle'
    """
    # Create transition data structure
    transitions = {
        'states': states,           # List of [state_dim] arrays
        'actions': actions,         # List of [4] arrays
        'state_representation': state_representation,
    }
    
    # Save as pickle
    transitions_path = os.path.join(save_dir, 'transitions.pkl')
    with open(transitions_path, 'wb') as f:
        pickle.dump(transitions, f)


def main():
    """Generate dynamics training data"""
    # Load config
    config = load_yaml("config/data_gen/dynamics.yaml")
    
    # Extract parameters
    data_dir = config['dataset']['folder']
    n_episode = config['dataset']['n_episode']
    num_worker = config['dataset']['num_worker']
    
    # Create data directory
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"Generating {n_episode} episodes with {num_worker} workers...")
    print(f"Data will be saved to: {data_dir}")
    
    # Generate data with multiprocessing
    if num_worker > 1:
        infos = []
        for i in range(num_worker):
            info = {
                "base_epi": i * n_episode // num_worker,
                "n_epi_per_worker": n_episode // num_worker,
                "thread_idx": i,
            }
            infos.append(info)
        
        pool = mp.Pool(processes=num_worker)
        pool.map(save_dynamics_data, infos)
    else:
        # Single worker
        info = {
            "base_epi": 0,
            "n_epi_per_worker": n_episode,
            "thread_idx": 0,
        }
        save_dynamics_data(info)
    
    print("Data generation completed!")


if __name__ == '__main__':
    main()
