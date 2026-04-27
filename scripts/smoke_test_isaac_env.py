"""Smoke test for the IsaacSim cloth environment.

This script checks that the environment can be created from config/mpc/config.yaml
and that the camera, rods, cloth, and ball are initialized.
"""

import numpy as np

from env.isaac_env import IsaacEnv
from utils import load_yaml


def main() -> None:
    config = load_yaml("config/mpc/config.yaml")
    env = IsaacEnv(config)

    obs = env.reset()
    assert obs.shape == (env.env_cfg.image_height, env.env_cfg.image_width, 5), obs.shape
    assert env._camera is not None, "camera not initialized"
    assert env._ball_prim is not None, "ball not initialized"
    assert env._cloth_prim is not None, "cloth not initialized"
    assert len(env._rod_prims) == 4, len(env._rod_prims)

    rod_heights = env.get_rod_heights()
    ball_pos = env.get_ball_position()
    cloth_pos = env.get_cloth_positions()

    print("obs_shape:", obs.shape)
    print("rod_heights:", rod_heights.tolist())
    print("ball_position:", ball_pos.tolist())
    print("cloth_shape:", cloth_pos.shape)

    zero_action = np.zeros(4, dtype=np.float32)
    obs, reward, done, info = env.step(zero_action)
    assert obs.shape == (env.env_cfg.image_height, env.env_cfg.image_width, 5)
    assert info["rod_heights"].shape == (4,)
    assert info["ball_position"].shape == (3,)

    env.close()
    print("smoke_test_ok")


if __name__ == "__main__":
    main()