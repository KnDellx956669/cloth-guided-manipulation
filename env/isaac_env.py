"""
IsaacSim Environment for Cloth-Ball Manipulation with 4 Vertical Rods

Scene Setup:
- A deformable cloth fixed at 4 corners to 4 vertical rods
- A sphere (ball) placed on top of the cloth
- 4 rods can move up/down independently to manipulate the ball

Action Space: 4D - [dz1, dz2, dz3, dz4] height change for each rod
Observation Space: RGB-D image (H, W, 5) + particle positions
"""

import sys
sys.path.append('.')

import os
import cv2
import gym
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional

from utils import load_yaml


class IsaacEnv(gym.Env):
    """
    IsaacSim-based environment for cloth-ball manipulation using 4 vertical rods.
    
    The cloth is attached to 4 rods at its corners. By moving the rods up and down,
    the cloth deforms and moves the ball on top of it.
    """
    
    def __init__(self, config: Optional[Dict] = None) -> None:
        super().__init__()
        
        self.is_real = False
        self.config = config if config is not None else {}
        self.env_cfg = self.config.get('environment', {})
        self.data_cfg = self.config.get('dataset', {})

        def cfg_get(key: str, default):
            if key in self.env_cfg:
                return self.env_cfg.get(key, default)
            if key in self.data_cfg:
                return self.data_cfg.get(key, default)
            return self.config.get(key, default)
        
        # ============== Configuration ==============
        # Screen/rendering settings
        img_size = cfg_get('image_size', None)
        if img_size is not None and isinstance(img_size, (list, tuple)) and len(img_size) == 2:
            self.screenWidth = int(img_size[0])
            self.screenHeight = int(img_size[1])
        else:
            self.screenWidth = int(cfg_get('screen_width', 720))
            self.screenHeight = int(cfg_get('screen_height', 720))
        self.headless = bool(cfg_get('headless', True))
        
        # Physics settings
        self.dt = float(cfg_get('dt', 1.0 / 60.0))  # Physics timestep
        self.substeps = int(cfg_get('substeps', 4))  # Substeps per step
        
        # Scene settings
        self.global_scale = float(cfg_get('global_scale', 1.0))
        self.cloth_size = float(cfg_get('cloth_size', 1.0))  # Cloth side length
        self.cloth_resolution = int(cfg_get('cloth_resolution', 20))  # Particles per side
        self.ball_radius = float(cfg_get('ball_radius', 0.1))
        self.ball_mass = float(cfg_get('ball_mass', 0.1))
        
        # Rod settings
        self.num_rods = 4
        self.rod_radius = float(cfg_get('rod_radius', 0.02))
        self.rod_height_min = float(cfg_get('rod_height_min', cfg_get('rod_height_range', [0.0, 1.0])[0] if isinstance(cfg_get('rod_height_range', None), (list, tuple)) else 0.0))
        self.rod_height_max = float(cfg_get('rod_height_max', cfg_get('rod_height_range', [0.0, 1.0])[1] if isinstance(cfg_get('rod_height_range', None), (list, tuple)) else 1.0))
        self.rod_speed = float(cfg_get('rod_speed', 0.1))  # Max speed per step
        
        # Initial rod positions (corners of the cloth)
        half_size = self.cloth_size / 2.0
        self.rod_xy_positions = np.array([
            [-half_size, -half_size],  # Rod 0: bottom-left
            [half_size, -half_size],   # Rod 1: bottom-right
            [half_size, half_size],    # Rod 2: top-right
            [-half_size, half_size],   # Rod 3: top-left
        ])
        
        # Current rod heights
        self.rod_heights = np.ones(self.num_rods) * float(cfg_get('rod_height_init', 0.5))
        
        # Action and observation spaces
        self.act_dim = 4  # 4 rod height changes
        self.action_space = gym.spaces.Box(
            low=-self.rod_speed,
            high=self.rod_speed,
            shape=(self.act_dim,),
            dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(self.screenHeight, self.screenWidth, 5),  # RGBA + Depth
            dtype=np.float32
        )
        
        # Image channel
        self.img_channel = 1
        
        # ============== Camera Settings ==============
        cam_idx = int(cfg_get('cam_idx', 0))
        rad = np.deg2rad(cam_idx * 20.0)
        cam_dis = float(cfg_get('cam_distance', 2.0))
        cam_height = float(cfg_get('cam_height', 2.0))
        self.camPos = np.array([
            np.sin(rad) * cam_dis,
            cam_height,
            np.cos(rad) * cam_dis
        ])
        self.camAngle = np.array([rad, -np.deg2rad(60.0), 0.0])
        self.cam_target = np.array([0.0, 0.5, 0.0])  # Look at center of scene
        
        # ============== IsaacSim Initialization ==============
        self._simulation = None
        self._world = None
        self._cloth_prim = None
        self._ball_prim = None
        self._rod_prims = []
        self._camera = None
        
        # Particle data
        self._cloth_particles = None
        self._ball_position = None
        
        # Initialize the simulation
        self._init_isaac_sim()
        
    def _init_isaac_sim(self) -> None:
        """Initialize IsaacSim and create the scene."""
        try:
            # Import IsaacSim modules
            from isaacsim import SimulationApp
            
            # Launch simulation app
            self._simulation = SimulationApp({
                "headless": self.headless,
                "width": self.screenWidth,
                "height": self.screenHeight,
            })
            
            # Import additional modules after SimulationApp is created
            import omni
            from omni.isaac.core import World
            from omni.isaac.core.utils.stage import add_reference_to_stage
            from omni.isaac.core.prims import XFormPrim
            from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
            
            # Create world
            self._world = World(
                stage_units_in_meters=1.0,
                physics_dt=self.dt,
                rendering_dt=self.dt,
            )
            
            # Setup the scene
            self._setup_scene()
            
            # Reset world
            self._world.reset()
            
            print("[IsaacEnv] Simulation initialized successfully.")
            
        except ImportError as e:
            print(f"[IsaacEnv] Warning: IsaacSim not available. Running in mock mode.")
            print(f"[IsaacEnv] Import error: {e}")
            self._init_mock_mode()
    
    def _init_mock_mode(self) -> None:
        """Initialize mock mode when IsaacSim is not available."""
        print("[IsaacEnv] Running in MOCK mode - no actual physics simulation.")
        
        # Initialize mock particle positions for cloth
        n = self.cloth_resolution
        self._cloth_particles = np.zeros((n * n, 3))
        
        half_size = self.cloth_size / 2.0
        for i in range(n):
            for j in range(n):
                x = -half_size + (i / (n - 1)) * self.cloth_size
                y = -half_size + (j / (n - 1)) * self.cloth_size
                z = 0.5  # Initial height
                self._cloth_particles[i * n + j] = [x, y, z]
        
        # Initialize ball position (center of cloth, slightly above)
        self._ball_position = np.array([0.0, 0.0, 0.6])
    
    def _setup_scene(self) -> None:
        """Set up the simulation scene with cloth, ball, and rods."""
        try:
            from omni.isaac.core.objects import DynamicSphere
            from omni.isaac.core.prims import XFormPrim, RigidPrim
            from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
            import omni.physx.scripts.utils as physx_utils
            
            stage = self._world.stage
            
            # ============== Create Ground Plane ==============
            self._world.scene.add_default_ground_plane()
            
            # ============== Create 4 Rods ==============
            for i in range(self.num_rods):
                rod_path = f"/World/Rod_{i}"
                rod_prim = UsdGeom.Cylinder.Define(stage, rod_path)
                rod_prim.GetRadiusAttr().Set(self.rod_radius)
                rod_prim.GetHeightAttr().Set(self.rod_height_max)
                rod_prim.GetAxisAttr().Set("Z")
                
                # Set position
                xform = UsdGeom.Xformable(rod_prim.GetPrim())
                xform.AddTranslateOp().Set(Gf.Vec3d(
                    self.rod_xy_positions[i, 0],
                    self.rod_xy_positions[i, 1],
                    self.rod_heights[i]
                ))
                
                # Make it kinematic (controlled, not simulated)
                rigid_api = UsdPhysics.RigidBodyAPI.Apply(rod_prim.GetPrim())
                rigid_api.GetKinematicEnabledAttr().Set(True)
                
                self._rod_prims.append(rod_prim)
            
            # ============== Create Deformable Cloth ==============
            cloth_path = "/World/Cloth"
            self._create_cloth(stage, cloth_path)
            
            # ============== Create Ball ==============
            ball_path = "/World/Ball"
            ball = DynamicSphere(
                prim_path=ball_path,
                name="ball",
                position=np.array([0.0, 0.0, 0.6]),
                radius=self.ball_radius,
                mass=self.ball_mass,
            )
            self._ball_prim = ball
            self._world.scene.add(ball)
            
            # ============== Setup Camera ==============
            self._setup_camera()
            
        except Exception as e:
            print(f"[IsaacEnv] Error setting up scene: {e}")
            raise
    
    def _create_cloth(self, stage, cloth_path: str) -> None:
        """Create a deformable cloth mesh attached to the rods."""
        try:
            from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, Vt
            
            # Create cloth mesh geometry
            n = self.cloth_resolution
            half_size = self.cloth_size / 2.0
            
            # Generate vertices
            vertices = []
            for i in range(n):
                for j in range(n):
                    x = -half_size + (i / (n - 1)) * self.cloth_size
                    y = -half_size + (j / (n - 1)) * self.cloth_size
                    z = 0.5  # Initial height
                    vertices.append(Gf.Vec3f(x, y, z))
            
            # Generate face indices (quads -> triangles)
            face_vertex_counts = []
            face_vertex_indices = []
            for i in range(n - 1):
                for j in range(n - 1):
                    v0 = i * n + j
                    v1 = i * n + (j + 1)
                    v2 = (i + 1) * n + (j + 1)
                    v3 = (i + 1) * n + j
                    
                    # Triangle 1
                    face_vertex_counts.append(3)
                    face_vertex_indices.extend([v0, v1, v2])
                    
                    # Triangle 2
                    face_vertex_counts.append(3)
                    face_vertex_indices.extend([v0, v2, v3])
            
            # Create mesh
            mesh = UsdGeom.Mesh.Define(stage, cloth_path)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray(vertices))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_vertex_counts))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_vertex_indices))
            
            # Apply deformable body physics
            deformable_api = PhysxSchema.PhysxDeformableBodyAPI.Apply(mesh.GetPrim())
            deformable_api.GetSolverPositionIterationCountAttr().Set(16)
            deformable_api.GetSelfCollisionAttr().Set(True)
            
            # Set cloth material properties
            material_path = f"{cloth_path}/Material"
            material = PhysxSchema.PhysxDeformableBodyMaterialAPI.Apply(
                stage.DefinePrim(material_path)
            )
            material.GetDensityAttr().Set(100.0)  # kg/m^3
            material.GetDynamicFrictionAttr().Set(0.5)
            material.GetYoungsModulusAttr().Set(10000.0)  # Stiffness
            material.GetPoissonsRatioAttr().Set(0.3)
            
            # Attach corners to rods (constraint indices)
            # Corner indices in the mesh
            corner_indices = [
                0,                          # bottom-left (rod 0)
                n - 1,                      # bottom-right (rod 1)
                n * n - 1,                  # top-right (rod 2)
                n * (n - 1),                # top-left (rod 3)
            ]
            
            # Create attachment constraints
            for i, corner_idx in enumerate(corner_indices):
                attachment_api = PhysxSchema.PhysxDeformableAttachmentAPI.Apply(
                    mesh.GetPrim(),
                    f"attachment_{i}"
                )
                attachment_api.GetAttachmentIndicesAttr().Set(Vt.IntArray([corner_idx]))
                attachment_api.GetAttachmentPointsAttr().Set(Vt.Vec3fArray([
                    Gf.Vec3f(
                        self.rod_xy_positions[i, 0],
                        self.rod_xy_positions[i, 1],
                        self.rod_heights[i]
                    )
                ]))
            
            self._cloth_prim = mesh
            self._corner_indices = corner_indices
            
        except Exception as e:
            print(f"[IsaacEnv] Error creating cloth: {e}")
            # Fallback: store mock cloth data
            self._cloth_prim = None
    
    def _setup_camera(self) -> None:
        """Set up the render camera."""
        try:
            from omni.isaac.core.utils.stage import get_current_stage
            from pxr import UsdGeom, Gf
            
            stage = get_current_stage()
            camera_path = "/World/Camera"
            
            camera = UsdGeom.Camera.Define(stage, camera_path)
            
            # Set camera transform
            xform = UsdGeom.Xformable(camera.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*self.camPos))
            
            # Look at target
            look_at_dir = self.cam_target - self.camPos
            look_at_dir = look_at_dir / np.linalg.norm(look_at_dir)
            
            camera.GetFocalLengthAttr().Set(24.0)
            camera.GetFocusDistanceAttr().Set(np.linalg.norm(self.cam_target - self.camPos))
            
            self._camera = camera
            
        except Exception as e:
            print(f"[IsaacEnv] Error setting up camera: {e}")
    
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state."""
        # Reset rod heights to middle
        self.rod_heights = np.ones(self.num_rods) * 0.5
        
        if self._world is not None:
            # Reset IsaacSim world
            self._world.reset()
            
            # Reset rod positions
            self._update_rod_positions()
            
            # Reset ball to center of cloth
            if self._ball_prim is not None:
                self._ball_prim.set_world_pose(
                    position=np.array([0.0, 0.0, 0.6])
                )
            
            # Step simulation to settle
            for _ in range(10):
                self._world.step(render=False)
        else:
            # Mock mode reset
            self._init_mock_mode()
        
        # Return initial observation
        return self.render()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one environment step.
        
        Args:
            action: 4D array [dz1, dz2, dz3, dz4] - height change for each rod
            
        Returns:
            observation: RGB-D image
            reward: Current reward (0 for now, define based on task)
            done: Whether episode is finished
            info: Additional information
        """
        action = np.array(action).flatten()
        assert len(action) == self.act_dim, f"Expected action dim {self.act_dim}, got {len(action)}"
        
        # Clip action to valid range
        action = np.clip(action, -self.rod_speed, self.rod_speed)
        
        # Update rod heights
        self.rod_heights = np.clip(
            self.rod_heights + action,
            self.rod_height_min,
            self.rod_height_max
        )
        
        # Update simulation
        if self._world is not None:
            self._update_rod_positions()
            
            # Step physics simulation
            for _ in range(self.substeps):
                self._world.step(render=False)
        else:
            # Mock mode: simple cloth deformation model
            self._mock_physics_step(action)
        
        # Get observation
        obs = self.render()
        
        # Compute reward (placeholder - implement based on task)
        reward = self._compute_reward()
        
        # Check if done (placeholder)
        done = False
        
        # Additional info
        info = {
            'rod_heights': self.rod_heights.copy(),
            'ball_position': self.get_ball_position(),
        }
        
        return obs, reward, done, info
    
    def _update_rod_positions(self) -> None:
        """Update rod positions in IsaacSim based on current heights."""
        if self._world is None:
            return
            
        try:
            from pxr import UsdGeom, Gf
            
            for i, rod_prim in enumerate(self._rod_prims):
                xform = UsdGeom.Xformable(rod_prim.GetPrim())
                
                # Clear existing transforms and set new position
                xform.ClearXformOpOrder()
                xform.AddTranslateOp().Set(Gf.Vec3d(
                    self.rod_xy_positions[i, 0],
                    self.rod_xy_positions[i, 1],
                    self.rod_heights[i]
                ))
                
        except Exception as e:
            print(f"[IsaacEnv] Error updating rod positions: {e}")
    
    def _mock_physics_step(self, action: np.ndarray) -> None:
        """Simple mock physics for when IsaacSim is not available."""
        # Update cloth corner heights based on rod heights
        n = self.cloth_resolution
        corner_indices = [
            0,                  # bottom-left
            n - 1,              # bottom-right
            n * n - 1,          # top-right
            n * (n - 1),        # top-left
        ]
        
        # Set corner positions to rod heights
        for i, idx in enumerate(corner_indices):
            self._cloth_particles[idx, 2] = self.rod_heights[i]
        
        # Simple interpolation for other particles (very simplified)
        for i in range(n):
            for j in range(n):
                if i * n + j not in corner_indices:
                    # Bilinear interpolation from corners
                    u = i / (n - 1)
                    v = j / (n - 1)
                    
                    z = (1 - u) * (1 - v) * self.rod_heights[0] + \
                        u * (1 - v) * self.rod_heights[1] + \
                        u * v * self.rod_heights[2] + \
                        (1 - u) * v * self.rod_heights[3]
                    
                    self._cloth_particles[i * n + j, 2] = z
        
        # Update ball position (simple gravity + cloth collision)
        cloth_center_z = np.mean(self._cloth_particles[:, 2])
        self._ball_position[2] = cloth_center_z + self.ball_radius + 0.01
        
        # Simple ball movement based on cloth tilt
        tilt_x = (self.rod_heights[1] + self.rod_heights[2]) / 2 - \
                 (self.rod_heights[0] + self.rod_heights[3]) / 2
        tilt_y = (self.rod_heights[2] + self.rod_heights[3]) / 2 - \
                 (self.rod_heights[0] + self.rod_heights[1]) / 2
        
        # Ball rolls in direction of tilt
        roll_speed = 0.1
        self._ball_position[0] += tilt_x * roll_speed
        self._ball_position[1] += tilt_y * roll_speed
        
        # Keep ball on cloth
        half_size = self.cloth_size / 2.0 - self.ball_radius
        self._ball_position[0] = np.clip(self._ball_position[0], -half_size, half_size)
        self._ball_position[1] = np.clip(self._ball_position[1], -half_size, half_size)
    
    def _compute_reward(self) -> float:
        """Compute reward based on task objective."""
        # Placeholder: define based on your specific task
        # Example: negative distance from ball to target position
        return 0.0
    
    def render(self, mode: str = 'rgb_array') -> np.ndarray:
        """
        Render the current scene.
        
        Returns:
            Image array of shape (H, W, 5) containing RGBA + Depth
        """
        if self._world is not None:
            try:
                from omni.isaac.core.utils.render_product import get_render_product_path
                from omni.isaac.synthetic_utils import SyntheticDataHelper
                
                # Render frame
                self._world.render()
                
                # Get RGB and depth
                # Note: Actual implementation depends on IsaacSim version
                # This is a placeholder for the general approach
                
                rgb = np.zeros((self.screenHeight, self.screenWidth, 4), dtype=np.float32)
                depth = np.zeros((self.screenHeight, self.screenWidth, 1), dtype=np.float32)
                
                # Combine into observation
                obs = np.concatenate([rgb, depth], axis=-1)
                return obs
                
            except Exception as e:
                print(f"[IsaacEnv] Render error: {e}")
                return self._render_mock()
        else:
            return self._render_mock()
    
    def _render_mock(self) -> np.ndarray:
        """Generate a mock render for visualization/debugging."""
        # Create a simple top-down visualization
        img = np.ones((self.screenHeight, self.screenWidth, 4), dtype=np.float32) * 255
        
        # Draw cloth as a grid
        if self._cloth_particles is not None:
            n = self.cloth_resolution
            scale = self.screenWidth / (self.cloth_size * 2)
            offset = self.screenWidth // 2
            
            for i in range(n):
                for j in range(n):
                    idx = i * n + j
                    x = int(self._cloth_particles[idx, 0] * scale + offset)
                    y = int(self._cloth_particles[idx, 1] * scale + offset)
                    z = self._cloth_particles[idx, 2]
                    
                    # Color based on height
                    color = int(np.clip(z * 255, 0, 255))
                    if 0 <= x < self.screenWidth and 0 <= y < self.screenHeight:
                        cv2.circle(img, (x, y), 3, (color, color, 200, 255), -1)
        
        # Draw ball
        if self._ball_position is not None:
            scale = self.screenWidth / (self.cloth_size * 2)
            offset = self.screenWidth // 2
            
            bx = int(self._ball_position[0] * scale + offset)
            by = int(self._ball_position[1] * scale + offset)
            br = int(self.ball_radius * scale)
            
            cv2.circle(img, (bx, by), br, (255, 0, 0, 255), -1)
        
        # Draw rods (as squares at corners)
        for i in range(self.num_rods):
            scale = self.screenWidth / (self.cloth_size * 2)
            offset = self.screenWidth // 2
            
            rx = int(self.rod_xy_positions[i, 0] * scale + offset)
            ry = int(self.rod_xy_positions[i, 1] * scale + offset)
            
            height_color = int(np.clip(self.rod_heights[i] * 255, 0, 255))
            cv2.rectangle(img, (rx - 10, ry - 10), (rx + 10, ry + 10), 
                         (0, height_color, 0, 255), -1)
        
        # Create depth channel (simplified)
        depth = np.ones((self.screenHeight, self.screenWidth, 1), dtype=np.float32) * 0.8
        
        # Combine
        obs = np.concatenate([img, depth], axis=-1)
        return obs
    
    def get_positions(self) -> np.ndarray:
        """Get all particle positions (cloth + ball)."""
        if self._world is not None:
            try:
                # Get cloth particle positions from deformable body
                if self._cloth_prim is not None:
                    points = self._cloth_prim.GetPointsAttr().Get()
                    cloth_pos = np.array([[p[0], p[1], p[2]] for p in points])
                else:
                    cloth_pos = np.zeros((self.cloth_resolution ** 2, 3))
                
                # Get ball position
                ball_pos = self.get_ball_position()
                
                # Combine (add w=1 column for compatibility with original format)
                all_pos = np.vstack([cloth_pos, ball_pos.reshape(1, 3)])
                all_pos = np.hstack([all_pos, np.ones((all_pos.shape[0], 1))])
                
                return all_pos.flatten()
                
            except Exception as e:
                print(f"[IsaacEnv] Error getting positions: {e}")
        
        # Mock mode
        if self._cloth_particles is not None:
            cloth_pos = self._cloth_particles.copy()
            ball_pos = self._ball_position.reshape(1, 3)
            all_pos = np.vstack([cloth_pos, ball_pos])
            all_pos = np.hstack([all_pos, np.ones((all_pos.shape[0], 1))])
            return all_pos.flatten()
        
        return np.array([])
    
    def get_cloth_positions(self) -> np.ndarray:
        """Get cloth particle positions only."""
        if self._world is not None and self._cloth_prim is not None:
            try:
                points = self._cloth_prim.GetPointsAttr().Get()
                return np.array([[p[0], p[1], p[2]] for p in points])
            except:
                pass
        
        if self._cloth_particles is not None:
            return self._cloth_particles.copy()
        
        return np.zeros((self.cloth_resolution ** 2, 3))
    
    def get_ball_position(self) -> np.ndarray:
        """Get ball position."""
        if self._world is not None and self._ball_prim is not None:
            try:
                pos, _ = self._ball_prim.get_world_pose()
                return np.array(pos)
            except:
                pass
        
        if self._ball_position is not None:
            return self._ball_position.copy()
        
        return np.array([0.0, 0.0, 0.5])
    
    def get_rod_heights(self) -> np.ndarray:
        """Get current rod heights."""
        return self.rod_heights.copy()
    
    def set_rod_heights(self, heights: np.ndarray) -> None:
        """Set rod heights directly."""
        self.rod_heights = np.clip(heights, self.rod_height_min, self.rod_height_max)
        self._update_rod_positions()
    
    def get_cam_params(self) -> List[float]:
        """Get camera intrinsic parameters [fx, fy, cx, cy]."""
        # Approximate camera parameters
        fov = 60.0  # degrees
        fx = self.screenWidth / (2.0 * np.tan(np.deg2rad(fov / 2.0)))
        fy = fx
        cx = self.screenWidth / 2.0
        cy = self.screenHeight / 2.0
        return [fx, fy, cx, cy]
    
    def get_cam_extrinsics(self) -> np.ndarray:
        """Get camera extrinsic matrix (4x4)."""
        # Simple look-at matrix
        forward = self.cam_target - self.camPos
        forward = forward / np.linalg.norm(forward)
        
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        
        up = np.cross(right, forward)
        
        extrinsic = np.eye(4)
        extrinsic[:3, 0] = right
        extrinsic[:3, 1] = up
        extrinsic[:3, 2] = -forward
        extrinsic[:3, 3] = self.camPos
        
        return extrinsic
    
    def sample_action(self, n: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Sample random actions."""
        actions = np.random.uniform(
            -self.rod_speed,
            self.rod_speed,
            size=(n, 1, self.act_dim)
        )
        labels = np.zeros(n)
        return actions, labels
    
    def close(self) -> None:
        """Clean up resources."""
        if self._simulation is not None:
            self._simulation.close()
        print("[IsaacEnv] Environment closed.")


# ============== Utility Functions ==============

def create_isaac_env(config_path: str = None) -> IsaacEnv:
    """
    Factory function to create IsaacEnv with config file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        IsaacEnv instance
    """
    if config_path is not None:
        config = load_yaml(config_path)
    else:
        config = {}
    
    return IsaacEnv(config)


# ============== Test Code ==============

if __name__ == "__main__":
    # Simple test
    config = {
        'headless': False,
        'screen_width': 720,
        'screen_height': 720,
        'cloth_size': 1.0,
        'cloth_resolution': 10,
        'ball_radius': 0.1,
    }
    
    print("Creating IsaacEnv...")
    env = IsaacEnv(config)
    
    print("Resetting environment...")
    obs = env.reset()
    print(f"Observation shape: {obs.shape}")
    
    print("Running random actions...")
    for i in range(10):
        action = np.random.uniform(-0.1, 0.1, size=4)
        obs, reward, done, info = env.step(action)
        print(f"Step {i+1}: Rod heights = {info['rod_heights']}, Ball pos = {info['ball_position']}")
    
    print("Closing environment...")
    env.close()
    print("Done!")
