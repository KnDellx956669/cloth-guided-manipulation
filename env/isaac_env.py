"""
IsaacSim environment for cloth-ball manipulation with 4 fixed rods.

The environment is intentionally IsaacSim-only. There is no mock physics path.
"""

from __future__ import annotations

import glob
import ctypes
import os
import site
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gym
import numpy as np

from utils import load_yaml


def _section(config: Dict, *names: str) -> Dict:
    for name in names:
        value = config.get(name)
        if isinstance(value, dict):
            return value
    return {}


def _lookup(config: Dict, paths: List[Tuple[str, ...]], default=None):
    for path in paths:
        current = config
        found = True
        for key in path:
            if not isinstance(current, dict) or key not in current:
                found = False
                break
            current = current[key]
        if found:
            return current
    return default


def _ensure_isaacsim_library_path() -> None:
    lib_dirs = []
    search_roots = set(site.getsitepackages())
    search_roots.update(path for path in os.sys.path if isinstance(path, str) and "site-packages" in path)

    for root in search_roots:
        for lib_path in glob.glob(os.path.join(root, "isaacsim", "**", "libhdx.so"), recursive=True):
            lib_dir = os.path.dirname(lib_path)
            if lib_dir not in lib_dirs:
                lib_dirs.append(lib_dir)

    if not lib_dirs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [part for part in current.split(":") if part]
    for lib_dir in reversed(lib_dirs):
        if lib_dir in current_parts:
            current_parts.remove(lib_dir)
        current_parts.insert(0, lib_dir)
    os.environ["LD_LIBRARY_PATH"] = ":".join(current_parts)

    for lib_dir in lib_dirs:
        lib_path = os.path.join(lib_dir, "libhdx.so")
        if os.path.isfile(lib_path):
            try:
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _cleanup_omniverse_extension_cache() -> None:
    search_roots = set(site.getsitepackages())
    search_roots.update(path for path in os.sys.path if isinstance(path, str) and "site-packages" in path)

    for pattern in (
        os.path.expanduser("~/.local/share/ov/data/exts/v2/omni.kit.ui_test-*"),
        os.path.expanduser("~/.local/share/ov/data/exts/v2/isaacsim.asset.importer.urdf-*"),
    ):
        for path in glob.glob(pattern):
            if os.path.isdir(path):
                try:
                    for root, dirs, files in os.walk(path, topdown=False):
                        for name in files:
                            os.remove(os.path.join(root, name))
                        for name in dirs:
                            os.rmdir(os.path.join(root, name))
                    os.rmdir(path)
                except Exception:
                    pass

    for root in search_roots:
        for pattern in (
            os.path.join(root, "omni", "data", "Kit", "**", "exts", "3", "omni.kit.ui_test-*"),
            os.path.join(root, "omni", "data", "Kit", "**", "exts", "3", "isaacsim.asset.importer.urdf-*"),
        ):
            for path in glob.glob(pattern, recursive=True):
                try:
                    if os.path.islink(path) or os.path.isfile(path):
                        os.remove(path)
                    elif os.path.isdir(path):
                        for r, ds, fs in os.walk(path, topdown=False):
                            for name in fs:
                                os.remove(os.path.join(r, name))
                            for name in ds:
                                os.rmdir(os.path.join(r, name))
                        os.rmdir(path)
                except Exception:
                    pass


def _build_isaacsim_experience() -> str:
    experience_name = "cloth_guided_manipulation_no_urdf.kit"
    experience_path = os.path.join(tempfile.gettempdir(), experience_name)

    source_candidates = []
    search_roots = set(site.getsitepackages())
    search_roots.update(path for path in os.sys.path if isinstance(path, str) and "site-packages" in path)
    for root in search_roots:
        source_candidates.extend(glob.glob(os.path.join(root, "isaacsim", "apps", "isaacsim.exp.base.kit")))

    if not source_candidates:
        raise FileNotFoundError("Could not locate the bundled IsaacSim base experience file")

    source_path = source_candidates[0]
    filtered_lines = []
    skip_markers = (
        '"isaacsim.asset.importer.urdf"',
        '"isaacsim.asset.importer.mjcf"',
        '"omni.kit.tool.asset_importer"',
    )
    with open(source_path, "r", encoding="utf-8", errors="ignore") as source_file:
        for line in source_file:
            if any(marker in line for marker in skip_markers):
                continue
            filtered_lines.append(line)

    with open(experience_path, "w", encoding="utf-8") as experience_file:
        experience_file.writelines(filtered_lines)

    return experience_path


def _run_command(command: List[str], timeout: int = 20) -> Tuple[int, str]:
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return completed.returncode, completed.stdout or ""
    except FileNotFoundError:
        return 127, f"Command not found: {' '.join(command)}"
    except subprocess.TimeoutExpired:
        return 124, f"Command timed out: {' '.join(command)}"


def _preflight_isaacsim_runtime() -> None:
    if os.environ.get("ISAACSIM_SKIP_PREFLIGHT", "0") == "1":
        return

    smi_code, smi_out = _run_command(
        ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
        timeout=10,
    )
    if smi_code != 0:
        raise RuntimeError(
            "IsaacSim preflight failed: nvidia-smi is unavailable or cannot query GPUs.\n"
            "Please verify NVIDIA driver and container runtime passthrough.\n"
            f"nvidia-smi output:\n{smi_out}"
        )

    vk_code, vk_out = _run_command(["vulkaninfo", "--summary"], timeout=25)
    if vk_code != 0:
        raise RuntimeError(
            "IsaacSim preflight failed: vulkaninfo did not run successfully.\n"
            "Please ensure Vulkan runtime is installed and NVIDIA ICD is available.\n"
            f"vulkaninfo output:\n{vk_out}"
        )

    vk_text = vk_out.lower()
    bad_markers = (
        "could not get 'vkcreateinstance'",
        "failed to createinstance in icd",
        "error_incompatible_driver",
        "failed to create any gpu devices",
    )
    if any(marker in vk_text for marker in bad_markers):
        raise RuntimeError(
            "IsaacSim preflight failed: Vulkan ICD/driver path is broken for NVIDIA GPU.\n"
            "Fix Vulkan + NVIDIA container runtime first, then rerun.\n"
            f"vulkaninfo output (summary):\n{vk_out}"
        )

    has_cpu_fallback = "llvmpipe" in vk_text
    has_nvidia_device = "nvidia" in vk_text
    if has_cpu_fallback and not has_nvidia_device:
        raise RuntimeError(
            "IsaacSim preflight failed: Vulkan only sees CPU fallback (llvmpipe), not NVIDIA GPU.\n"
            "Please fix GPU device exposure and Vulkan ICD in the runtime environment.\n"
            f"vulkaninfo output (summary):\n{vk_out}"
        )


@dataclass
class SceneCfg:
    square_size: float = 0.5
    cloth_size: float = 0.5
    cloth_resolution: int = 20
    rod_radius: float = 0.02
    rod_geom_height: float = 0.5
    rod_height_init: float = 0.5
    rod_height_min: float = 0.0
    rod_height_max: float = 1.0
    cloth_height: float = 0.5
    ball_radius: float = 0.1
    ball_mass: float = 0.1
    camera_position: Tuple[float, float, float] = (0.0, 0.0, 2.0)
    camera_target: Tuple[float, float, float] = (0.0, 0.0, 0.5)

    @classmethod
    def from_config(cls, config: Dict) -> "SceneCfg":
        square_size = float(_lookup(config, [("scene", "square_size")], 0.5))
        cloth_size = float(_lookup(config, [("scene", "cloth_size")], 0.5))
        cloth_resolution = int(_lookup(config, [("scene", "cloth_resolution")], 20))

        rod_radius = float(_lookup(config, [("scene", "rod_radius")], 0.02))
        rod_height_init = float(_lookup(config, [("scene", "rod_height_init")], 0.5))
        rod_height_min = float(_lookup(config, [("scene", "rod_height_min")], 0.0))
        rod_height_max = float(_lookup(config, [("scene", "rod_height_max")], 1.0))

        return cls(
            square_size=square_size,
            cloth_size=cloth_size,
            cloth_resolution=cloth_resolution,
            rod_radius=rod_radius,
            rod_geom_height=float(_lookup(config, [("scene", "rod_geom_height")], 0.5)),
            rod_height_init=rod_height_init,
            rod_height_min=rod_height_min,
            rod_height_max=rod_height_max,
            cloth_height=float(_lookup(config, [("scene", "cloth_height")], 0.5)),
            ball_radius=float(
                _lookup(
                    config,
                    [("scene", "ball_radius"), ("environment", "ball_radius"), ("dataset", "ball_radius")],
                    0.1,
                )
            ),
            ball_mass=float(
                _lookup(
                    config,
                    [("scene", "ball_mass"), ("environment", "ball_mass"), ("dataset", "ball_mass")],
                    0.1,
                )
            ),
            camera_position=tuple(
                _lookup(
                    config,
                    [
                        ("scene", "camera_position"),
                        ("environment", "camera_position"),
                        ("dataset", "camera_position"),
                    ],
                    (0.0, 0.0, 2.0),
                )
            ),
            camera_target=tuple(
                _lookup(
                    config,
                    [
                        ("scene", "camera_target"),
                        ("environment", "camera_target"),
                        ("dataset", "camera_target"),
                    ],
                    (0.0, 0.0, 0.5),
                )
            ),
        )

    @property
    def rod_xy_positions(self) -> np.ndarray:
        half_size = self.square_size / 2.0
        return np.array(
            [
                [-half_size, -half_size],
                [half_size, -half_size],
                [half_size, half_size],
                [-half_size, half_size],
            ],
            dtype=np.float32,
        )


@dataclass
class EnvCfg:
    headless: bool = True
    image_width: int = 224
    image_height: int = 224
    rod_speed: float = 0.1
    num_rods: int = 4
    mode: str = "rgb_d"

    @classmethod
    def from_config(cls, config: Dict) -> "EnvCfg":
        image_size = _lookup(
            config,
            [("env", "image_size"), ("environment", "image_size"), ("dataset", "image_size")],
            None,
        )
        if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            image_width, image_height = int(image_size[0]), int(image_size[1])
        else:
            image_width = int(_lookup(config, [("env", "image_width"), ("environment", "screen_width"), ("dataset", "screen_width")], 224))
            image_height = int(_lookup(config, [("env", "image_height"), ("environment", "screen_height"), ("dataset", "screen_height")], 224))

        return cls(
            headless=bool(_lookup(config, [("env", "headless"), ("environment", "headless"), ("dataset", "headless")], True)),
            image_width=image_width,
            image_height=image_height,
            rod_speed=float(_lookup(config, [("env", "rod_speed"), ("environment", "rod_speed"), ("dataset", "rod_speed")], 0.1)),
            num_rods=int(_lookup(config, [("env", "num_rods"), ("environment", "num_rods")], 4)),
            mode=str(_lookup(config, [("env", "mode"), ("environment", "mode")], "rgb_d")),
        )


@dataclass
class SimCfg:
    dt: float = 1.0 / 60.0
    substeps: int = 4
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.8)

    @classmethod
    def from_config(cls, config: Dict) -> "SimCfg":
        return cls(
            dt=float(_lookup(config, [("sim", "dt"), ("environment", "dt"), ("dataset", "dt")], 1.0 / 60.0)),
            substeps=int(_lookup(config, [("sim", "substeps"), ("environment", "substeps"), ("dataset", "substeps")], 4)),
            gravity=tuple(
                _lookup(config, [("sim", "gravity"), ("environment", "gravity")], (0.0, 0.0, -9.8))
            ),
        )


class IsaacEnv(gym.Env):
    """Pure IsaacSim environment for the cloth-ball task."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: Optional[Dict] = None) -> None:
        super().__init__()

        self.config = config or {}
        self.scene_cfg = SceneCfg.from_config(self.config)
        self.env_cfg = EnvCfg.from_config(self.config)
        self.sim_cfg = SimCfg.from_config(self.config)

        self.num_rods = self.env_cfg.num_rods
        self.act_dim = self.num_rods

        self.rod_xy_positions = self.scene_cfg.rod_xy_positions
        self.rod_heights = np.full(self.num_rods, self.scene_cfg.rod_height_init, dtype=np.float32)

        self.action_space = gym.spaces.Box(
            low=-self.env_cfg.rod_speed,
            high=self.env_cfg.rod_speed,
            shape=(self.act_dim,),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=255.0,
            shape=(self.env_cfg.image_height, self.env_cfg.image_width, 5),
            dtype=np.float32,
        )

        self._simulation = None
        self._world = None
        self._stage = None
        self._cloth_prim = None
        self._ball_prim = None
        self._rod_prims: List = []
        self._camera = None
        self._camera_prim = None

        self._cloth_corner_indices: List[int] = []

        self._init_isaac_sim()

    def _init_isaac_sim(self) -> None:
        _ensure_isaacsim_library_path()
        _cleanup_omniverse_extension_cache()
        _preflight_isaacsim_runtime()

        try:
            from isaacsim import SimulationApp
        except Exception as exc:
            raise ImportError("IsaacSim is required. The environment no longer has a mock fallback.") from exc

        self._simulation = SimulationApp(
            {
                "headless": self.env_cfg.headless,
                "width": self.env_cfg.image_width,
                "height": self.env_cfg.image_height,
            },
            experience=_build_isaacsim_experience(),
        )

        try:
            from omni.isaac.core import World

            self._world = World(
                stage_units_in_meters=1.0,
                physics_dt=self.sim_cfg.dt,
                rendering_dt=self.sim_cfg.dt,
            )

            if hasattr(self._world, "set_gravity"):
                self._world.set_gravity(np.asarray(self.sim_cfg.gravity, dtype=np.float32))

            self._stage = self._world.stage
            self._setup_scene()
            self._world.reset()
            self._world.step(render=True)
        except Exception:
            self.close()
            raise

    def _setup_scene(self) -> None:
        from omni.isaac.core.objects import DynamicSphere

        stage = self._stage
        self._world.scene.add_default_ground_plane()

        self._setup_rods(stage)
        self._create_cloth(stage, "/World/Cloth")

        ball_position = np.array([0.0, 0.0, self.scene_cfg.cloth_height + self.scene_cfg.ball_radius + 0.01], dtype=np.float32)
        ball = DynamicSphere(
            prim_path="/World/Ball",
            name="ball",
            position=ball_position,
            radius=self.scene_cfg.ball_radius,
            mass=self.scene_cfg.ball_mass,
        )
        self._ball_prim = ball
        self._world.scene.add(ball)

        self._setup_camera()

    def _setup_rods(self, stage) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        self._rod_prims = []
        for idx, (x_pos, y_pos) in enumerate(self.rod_xy_positions):
            rod_path = f"/World/Rod_{idx}"
            rod_prim = UsdGeom.Cylinder.Define(stage, rod_path)
            rod_prim.GetRadiusAttr().Set(self.scene_cfg.rod_radius)
            rod_prim.GetHeightAttr().Set(self.scene_cfg.rod_geom_height)
            rod_prim.GetAxisAttr().Set("Z")

            xform = UsdGeom.Xformable(rod_prim.GetPrim())
            xform.AddTranslateOp().Set(
                Gf.Vec3d(
                    float(x_pos),
                    float(y_pos),
                    float(self.rod_heights[idx] - self.scene_cfg.rod_geom_height / 2.0),
                )
            )

            UsdPhysics.RigidBodyAPI.Apply(rod_prim.GetPrim())
            UsdPhysics.CollisionAPI.Apply(rod_prim.GetPrim())
            if hasattr(UsdPhysics, "MassAPI"):
                mass_api = UsdPhysics.MassAPI.Apply(rod_prim.GetPrim())
                if hasattr(mass_api, "GetMassAttr"):
                    mass_api.GetMassAttr().Set(1.0)

            rigid_api = UsdPhysics.RigidBodyAPI.Apply(rod_prim.GetPrim())
            if hasattr(rigid_api, "GetKinematicEnabledAttr"):
                rigid_api.GetKinematicEnabledAttr().Set(True)

            self._rod_prims.append(rod_prim)

    def _create_cloth(self, stage, cloth_path: str) -> None:
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, Vt

        n = self.scene_cfg.cloth_resolution
        half_size = self.scene_cfg.cloth_size / 2.0
        z = self.scene_cfg.cloth_height

        vertices = []
        for i in range(n):
            for j in range(n):
                x = -half_size + (i / (n - 1)) * self.scene_cfg.cloth_size
                y = -half_size + (j / (n - 1)) * self.scene_cfg.cloth_size
                vertices.append(Gf.Vec3f(float(x), float(y), float(z)))

        face_vertex_counts: List[int] = []
        face_vertex_indices: List[int] = []
        for i in range(n - 1):
            for j in range(n - 1):
                v0 = i * n + j
                v1 = i * n + (j + 1)
                v2 = (i + 1) * n + (j + 1)
                v3 = (i + 1) * n + j
                face_vertex_counts.extend([3, 3])
                face_vertex_indices.extend([v0, v1, v2, v0, v2, v3])

        mesh = UsdGeom.Mesh.Define(stage, cloth_path)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray(vertices))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_vertex_counts))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_vertex_indices))
        if hasattr(mesh, "GetSubdivisionSchemeAttr"):
            mesh.GetSubdivisionSchemeAttr().Set("none")

        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        deformable_api = PhysxSchema.PhysxDeformableBodyAPI.Apply(mesh.GetPrim())
        if hasattr(deformable_api, "GetSolverPositionIterationCountAttr"):
            deformable_api.GetSolverPositionIterationCountAttr().Set(16)
        if hasattr(deformable_api, "GetSelfCollisionAttr"):
            deformable_api.GetSelfCollisionAttr().Set(True)

        material_path = f"{cloth_path}/Material"
        material = PhysxSchema.PhysxDeformableBodyMaterialAPI.Apply(stage.DefinePrim(material_path))
        if hasattr(material, "GetDensityAttr"):
            material.GetDensityAttr().Set(100.0)
        if hasattr(material, "GetDynamicFrictionAttr"):
            material.GetDynamicFrictionAttr().Set(0.5)
        if hasattr(material, "GetYoungsModulusAttr"):
            material.GetYoungsModulusAttr().Set(10000.0)
        if hasattr(material, "GetPoissonsRatioAttr"):
            material.GetPoissonsRatioAttr().Set(0.3)

        self._cloth_corner_indices = [0, n - 1, n * n - 1, n * (n - 1)]
        for idx, corner_idx in enumerate(self._cloth_corner_indices):
            attachment_path = f"{cloth_path}/Attachment_{idx}"
            attachment_prim = stage.DefinePrim(attachment_path)
            attachment_api = PhysxSchema.PhysxDeformableAttachmentAPI.Apply(attachment_prim)

            if hasattr(attachment_api, "GetAttachmentIndicesAttr"):
                attachment_api.GetAttachmentIndicesAttr().Set(Vt.IntArray([int(corner_idx)]))
            if hasattr(attachment_api, "GetAttachmentPointsAttr"):
                attachment_api.GetAttachmentPointsAttr().Set(
                    Vt.Vec3fArray(
                        [
                            Gf.Vec3f(
                                float(self.rod_xy_positions[idx, 0]),
                                float(self.rod_xy_positions[idx, 1]),
                                float(self.rod_heights[idx]),
                            )
                        ]
                    )
                )

            for rel_name in (
                "deformableBody",
                "physics:deformableBody",
                "rigidBody",
                "physics:rigidBody",
                "attachmentBody",
                "physics:attachmentBody",
            ):
                try:
                    rel = attachment_prim.CreateRelationship(rel_name)
                    if "deformable" in rel_name:
                        rel.SetTargets([Sdf.Path(cloth_path)])
                    else:
                        rel.SetTargets([Sdf.Path(f"/World/Rod_{idx}")])
                except Exception:
                    continue

        self._cloth_prim = mesh

    def _setup_camera(self) -> None:
        from pxr import Gf, UsdGeom

        stage = self._stage
        camera_path = "/World/Camera"
        camera_prim = UsdGeom.Camera.Define(stage, camera_path)
        xform = UsdGeom.Xformable(camera_prim.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*self.scene_cfg.camera_position))
        self._camera_prim = camera_prim

        try:
            from omni.isaac.sensor import Camera as IsaacCamera

            self._camera = IsaacCamera(
                prim_path=camera_path,
                resolution=(self.env_cfg.image_width, self.env_cfg.image_height),
            )
            if hasattr(self._camera, "initialize"):
                self._camera.initialize()
            if hasattr(self._camera, "add_rgba_to_frame"):
                self._camera.add_rgba_to_frame()
            if hasattr(self._camera, "add_distance_to_frame"):
                self._camera.add_distance_to_frame()
        except Exception as exc:
            raise RuntimeError("Failed to initialize IsaacSim camera sensor.") from exc

    def reset(self) -> np.ndarray:
        self.rod_heights = np.full(self.num_rods, self.scene_cfg.rod_height_init, dtype=np.float32)
        if self._world is None:
            raise RuntimeError("IsaacSim world is not initialized.")

        self._world.reset()
        self._update_rod_positions()
        self._set_ball_pose(
            np.array(
                [0.0, 0.0, self.scene_cfg.cloth_height + self.scene_cfg.ball_radius + 0.01],
                dtype=np.float32,
            )
        )
        for _ in range(10):
            self._world.step(render=False)
        return self.render()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        action = np.asarray(action, dtype=np.float32).flatten()
        if action.shape[0] != self.act_dim:
            raise ValueError(f"Expected action dim {self.act_dim}, got {action.shape[0]}")

        action = np.clip(action, -self.env_cfg.rod_speed, self.env_cfg.rod_speed)
        self.rod_heights = np.clip(
            self.rod_heights + action,
            self.scene_cfg.rod_height_min,
            self.scene_cfg.rod_height_max,
        )

        self._update_rod_positions()
        for _ in range(self.sim_cfg.substeps):
            self._world.step(render=False)

        obs = self.render()
        reward = self._compute_reward()
        done = False
        info = {
            "rod_heights": self.rod_heights.copy(),
            "ball_position": self.get_ball_position(),
        }
        return obs, reward, done, info

    def _update_rod_positions(self) -> None:
        from pxr import Gf, UsdGeom

        if self._world is None:
            return

        for idx, rod_prim in enumerate(self._rod_prims):
            xform = UsdGeom.Xformable(rod_prim.GetPrim())
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(
                Gf.Vec3d(
                    float(self.rod_xy_positions[idx, 0]),
                    float(self.rod_xy_positions[idx, 1]),
                    float(self.rod_heights[idx] - self.scene_cfg.rod_geom_height / 2.0),
                )
            )

    def _set_ball_pose(self, position: np.ndarray) -> None:
        if self._ball_prim is None:
            return
        if hasattr(self._ball_prim, "set_world_pose"):
            self._ball_prim.set_world_pose(position=position)
        elif hasattr(self._ball_prim, "set_local_pose"):
            self._ball_prim.set_local_pose(position=position)

    def _compute_reward(self) -> float:
        return 0.0

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        if self._camera is None:
            raise RuntimeError("Camera is not initialized.")

        self._world.render()

        rgba = None
        depth = None
        if hasattr(self._camera, "get_rgba"):
            rgba = self._camera.get_rgba()
        if hasattr(self._camera, "get_depth"):
            depth = self._camera.get_depth()

        if rgba is None or depth is None:
            frame = None
            if hasattr(self._camera, "get_current_frame"):
                frame = self._camera.get_current_frame()
            if isinstance(frame, dict):
                if rgba is None:
                    for key in ("rgba", "color", "rgb"):
                        value = frame.get(key)
                        if value is not None:
                            rgba = value
                            break
                if depth is None:
                    for key in ("depth", "distance_to_image_plane"):
                        value = frame.get(key)
                        if value is not None:
                            depth = value
                            break

        if rgba is None or depth is None:
            raise RuntimeError("Failed to retrieve RGB-D frame from IsaacSim camera.")

        rgba = np.asarray(rgba)
        if rgba.ndim == 2:
            rgba = np.repeat(rgba[..., None], 4, axis=-1)
        if rgba.shape[-1] == 3:
            alpha = np.full(rgba.shape[:2] + (1,), 255, dtype=rgba.dtype)
            rgba = np.concatenate([rgba, alpha], axis=-1)
        if rgba.shape[-1] > 4:
            rgba = rgba[..., :4]
        if rgba.dtype != np.float32:
            rgba = rgba.astype(np.float32)
        if np.nanmax(rgba) <= 1.0:
            rgba = rgba * 255.0

        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] != 1:
            depth = depth[..., :1]
        if depth.ndim == 2:
            depth = depth[..., None]
        if depth.shape[:2] != rgba.shape[:2]:
            raise RuntimeError("Camera RGB and depth shapes do not match.")

        return np.concatenate([rgba, depth], axis=-1).astype(np.float32)

    def get_positions(self) -> np.ndarray:
        cloth_pos = self.get_cloth_positions()
        ball_pos = self.get_ball_position().reshape(1, 3)
        all_pos = np.vstack([cloth_pos, ball_pos]).astype(np.float32)
        return np.hstack([all_pos, np.ones((all_pos.shape[0], 1), dtype=np.float32)]).reshape(-1)

    def get_cloth_positions(self) -> np.ndarray:
        if self._cloth_prim is None:
            raise RuntimeError("Cloth prim is not initialized.")
        points = self._cloth_prim.GetPointsAttr().Get()
        return np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in points], dtype=np.float32)

    def get_ball_position(self) -> np.ndarray:
        if self._ball_prim is None:
            raise RuntimeError("Ball prim is not initialized.")
        if hasattr(self._ball_prim, "get_world_pose"):
            position, _ = self._ball_prim.get_world_pose()
            return np.asarray(position, dtype=np.float32)
        if hasattr(self._ball_prim, "get_local_pose"):
            position, _ = self._ball_prim.get_local_pose()
            return np.asarray(position, dtype=np.float32)
        raise RuntimeError("Cannot query ball pose from IsaacSim prim.")

    def get_rod_heights(self) -> np.ndarray:
        return self.rod_heights.copy()

    def set_rod_heights(self, heights: np.ndarray) -> None:
        self.rod_heights = np.clip(
            np.asarray(heights, dtype=np.float32),
            self.scene_cfg.rod_height_min,
            self.scene_cfg.rod_height_max,
        )
        self._update_rod_positions()

    def get_cam_params(self) -> List[float]:
        fov = 60.0
        fx = self.env_cfg.image_width / (2.0 * np.tan(np.deg2rad(fov / 2.0)))
        fy = fx
        cx = self.env_cfg.image_width / 2.0
        cy = self.env_cfg.image_height / 2.0
        return [fx, fy, cx, cy]

    def get_cam_extrinsics(self) -> np.ndarray:
        cam_pos = np.asarray(self.scene_cfg.camera_position, dtype=np.float32)
        cam_target = np.asarray(self.scene_cfg.camera_target, dtype=np.float32)
        forward = cam_target - cam_pos
        forward = forward / np.linalg.norm(forward)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)

        extrinsic = np.eye(4, dtype=np.float32)
        extrinsic[:3, 0] = right
        extrinsic[:3, 1] = up
        extrinsic[:3, 2] = -forward
        extrinsic[:3, 3] = cam_pos
        return extrinsic

    def sample_action(self, n: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        actions = np.random.uniform(-self.env_cfg.rod_speed, self.env_cfg.rod_speed, size=(n, 1, self.act_dim)).astype(
            np.float32
        )
        labels = np.zeros(n, dtype=np.float32)
        return actions, labels

    def close(self) -> None:
        if self._simulation is not None:
            self._simulation.close()
        self._simulation = None
        self._world = None
        self._stage = None
        self._cloth_prim = None
        self._ball_prim = None
        self._rod_prims = []
        self._camera = None
        self._camera_prim = None


def create_isaac_env(config_path: str = None) -> IsaacEnv:
    config = load_yaml(config_path) if config_path is not None else {}
    return IsaacEnv(config)


if __name__ == "__main__":
    config = load_yaml("config/mpc/config.yaml")
    env = IsaacEnv(config)
    obs = env.reset()
    print("Observation shape:", obs.shape)
    print("Rod heights:", env.get_rod_heights())
    print("Ball position:", env.get_ball_position())
    print("Cloth positions shape:", env.get_cloth_positions().shape)
    env.close()