"""
Perception Network Training Data Generator

Generates (RGB-D image, ball position, cloth keypoints) triplets for training
the perception network.

Data structure:
    episode_dir/
        ├── 0_color.png           # RGB image at t=0
        ├── 0_depth.png           # Depth map at t=0
        ├── 0_particles.npy       # Particle positions at t=0
        ├── 1_color.png           # RGB image at t=1
        ├── 1_depth.png
        ├── 1_particles.npy
        └── ... (more timesteps)
"""

import os
import cv2
import pickle
import numpy as np
from env.isaac_env import IsaacEnv
import multiprocessing as mp
import time

from utils import load_yaml, get_current_YYYY_MM_DD_hh_mm_ss_ms, set_seed


def save_perception_data(info):
    """
    Generate perception training data for one worker.
    
    Args:
        info: dict containing:
            - base_epi: starting episode index
            - n_epi_per_worker: number of episodes per worker
            - thread_idx: thread index for random seed
    """
    base_epi = info["base_epi"]
    n_epi_per_worker = info["n_epi_per_worker"]
    thread_idx = info["thread_idx"]
    
    # Load config
    config = load_yaml("config/data_gen/perception.yaml")
    
    # Extract config parameters
    data_dir = config['dataset']['folder']
    n_timestep = config['dataset']['n_timestep']
    cloth_resolution = config['dataset']['cloth_resolution']
    num_cloth_keypoints = config['dataset']['num_cloth_keypoints']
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
        
        # Get initial ground truth
        cloth_pos = env.get_cloth_positions()  # [N, 3]
        ball_pos = env.get_ball_position()     # [3]
        
        # Extract cloth keypoints using farthest point sampling
        cloth_keypoints = extract_cloth_keypoints(
            cloth_pos, 
            num_keypoints=num_cloth_keypoints
        )  # [K, 3]
        
        # Save initial observation
        if obs is not None:
            save_observation(obs, epi_dir, 0)
            save_ground_truth(
                ball_pos, 
                cloth_keypoints, 
                epi_dir, 
                0
            )
            save_particles(cloth_pos, epi_dir, 0)
        
        # Generate trajectory
        valid = True
        for idx_timestep in range(n_timestep):
            # Sample random action
            action = env.sample_action(1)[0][0]  # [4]
            
            # Step environment
            obs, reward, done, info = env.step(action)
            
            if obs is None:
                print(f"[Worker {thread_idx}] Episode {idx_episode} failed at step {idx_timestep}")
                valid = False
                break
            
            # Get ground truth
            cloth_pos = env.get_cloth_positions()
            ball_pos = env.get_ball_position()
            cloth_keypoints = extract_cloth_keypoints(
                cloth_pos, 
                num_keypoints=num_cloth_keypoints
            )
            
            # Save data
            save_observation(obs, epi_dir, idx_timestep + 1)
            save_ground_truth(
                ball_pos, 
                cloth_keypoints, 
                epi_dir, 
                idx_timestep + 1
            )
            save_particles(cloth_pos, epi_dir, idx_timestep + 1)
            
            # Save action
            with open(os.path.join(epi_dir, f'{idx_timestep:02d}_action.npy'), 'wb') as f:
                np.save(f, action)
        
        if valid:
            idx_episode += 1
    
    # Close environment
    env.close()
    print(f"[Worker {thread_idx}] Finished. Generated {n_epi_per_worker} episodes.")


def extract_cloth_keypoints(cloth_particles: np.ndarray, 
                            num_keypoints: int = 16) -> np.ndarray:
    """
    Extract keypoint positions from cloth particles using farthest point sampling.
    
    Args:
        cloth_particles: [N, 3] cloth particle positions
        num_keypoints: number of keypoints to extract
    
    Returns:
        keypoints: [K, 3] keypoint positions
    """
    n_particles = cloth_particles.shape[0]
    
    if n_particles <= num_keypoints:
        # If fewer particles than keypoints, pad with zeros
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


def save_observation(obs: np.ndarray, save_dir: str, idx: int):
    """
    Save RGB-D observation as separate PNG files.
    
    Args:
        obs: [H, W, 5] RGB-D observation (RGBA + Depth)
        save_dir: directory to save files
        idx: frame index
    """
    # Extract RGB and depth
    rgb = obs[:, :, :3].astype(np.uint8)
    depth = obs[:, :, 4:5]  # [H, W, 1]
    
    # Save RGB (convert BGR for OpenCV)
    rgb_path = os.path.join(save_dir, f'{idx:02d}_color.png')
    cv2.imwrite(rgb_path, rgb[..., ::-1])
    
    # Save depth (convert to uint16 in mm)
    depth_path = os.path.join(save_dir, f'{idx:02d}_depth.png')
    depth_uint16 = (depth * 1000).astype(np.uint16).squeeze()
    cv2.imwrite(depth_path, depth_uint16)


def save_ground_truth(ball_pos: np.ndarray,
                      cloth_keypoints: np.ndarray,
                      save_dir: str,
                      idx: int):
    """
    Save ground truth annotations (ball position and cloth keypoints).
    
    Args:
        ball_pos: [3] ball position
        cloth_keypoints: [K, 3] cloth keypoint positions
        save_dir: directory to save files
        idx: frame index
    """
    # Create annotation dict
    annotations = {
        'ball_position': ball_pos.astype(np.float32),
        'cloth_keypoints': cloth_keypoints.astype(np.float32),
    }
    
    # Save as pickle file
    anno_path = os.path.join(save_dir, f'{idx:02d}_annotations.pkl')
    with open(anno_path, 'wb') as f:
        pickle.dump(annotations, f)


def save_particles(particles: np.ndarray, save_dir: str, idx: int):
    """
    Save particle positions for reference.
    
    Args:
        particles: [N, 3] particle positions
        save_dir: directory to save files
        idx: frame index
    """
    particle_path = os.path.join(save_dir, f'{idx:02d}_particles.npy')
    with open(particle_path, 'wb') as f:
        np.save(f, particles)


def main():
    """Generate perception training data"""
    # Load config
    config = load_yaml("config/data_gen/perception.yaml")
    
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
                "thread_idx": i
            }
            infos.append(info)
        
        pool = mp.Pool(processes=num_worker)
        pool.map(save_perception_data, infos)
    else:
        # Single worker
        info = {
            "base_epi": 0,
            "n_epi_per_worker": n_episode,
            "thread_idx": 0
        }
        save_perception_data(info)
    
    print("Data generation completed!")


if __name__ == '__main__':
    main()
