import os
import numpy as np
import torch

from env.isaac_env import IsaacEnv
from model.dynamics_net import MLPDynamics, GNNDynamics, TransformerDynamics
from utils import load_yaml


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    n_points = points.shape[0]
    if n_points <= n_samples:
        out = np.zeros((n_samples, points.shape[1]), dtype=np.float32)
        out[:n_points] = points
        return out

    indices = np.zeros(n_samples, dtype=np.int32)
    indices[0] = np.random.randint(0, n_points)
    distances = np.full(n_points, np.inf)
    for i in range(1, n_samples):
        last_point = points[indices[i - 1]]
        dist_to_last = np.linalg.norm(points - last_point, axis=1)
        distances = np.minimum(distances, dist_to_last)
        indices[i] = np.argmax(distances)
    return points[indices]


def build_dynamics_model(config):
    dyn_cfg = config["dynamics"]
    model_type = dyn_cfg["model_type"].lower()
    state_rep = dyn_cfg.get("state_representation", "explicit")

    if model_type == "mlp":
        model = MLPDynamics(
            state_dim=int(dyn_cfg["state_dim"]),
            action_dim=4,
            hidden_dims=dyn_cfg.get("mlp_hidden_dims", [256, 256, 256]),
            output_delta=bool(dyn_cfg.get("output_delta", True)),
        )
    elif model_type == "gnn":
        model = GNNDynamics(
            particle_state_dim=3,
            action_dim=4,
            num_particles=int(dyn_cfg.get("num_particles", 401)),
            num_gnn_layers=int(dyn_cfg.get("gnn_layers", 3)),
            hidden_dim=int(dyn_cfg.get("gnn_hidden_dim", 64)),
            k=int(dyn_cfg.get("gnn_k", 8)),
            output_delta=bool(dyn_cfg.get("output_delta", True)),
        )
    elif model_type == "transformer":
        model = TransformerDynamics(
            state_dim=int(dyn_cfg["state_dim"]),
            action_dim=4,
            hidden_dim=int(dyn_cfg.get("transformer_hidden_dim", 128)),
            num_heads=int(dyn_cfg.get("transformer_heads", 4)),
            num_layers=int(dyn_cfg.get("transformer_layers", 2)),
            forecast_horizon=1,
            dropout_rate=float(dyn_cfg.get("transformer_dropout", 0.1)),
        )
    else:
        raise ValueError(f"Unsupported dynamics model_type: {model_type}")

    ckpt = dyn_cfg.get("checkpoint", "")
    if ckpt and os.path.exists(ckpt):
        state_dict = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        print(f"[visualize_mpc] Loaded dynamics checkpoint: {ckpt}")
    else:
        print(f"[visualize_mpc] Dynamics checkpoint not found, using untrained model: {ckpt}")

    return model, model_type, state_rep


def extract_state(env: IsaacEnv, state_representation: str, num_keypoints: int = 16) -> np.ndarray:
    ball_pos = env.get_ball_position().astype(np.float32)
    cloth_pos = env.get_cloth_positions().astype(np.float32)
    if state_representation == "particle":
        return np.vstack([ball_pos.reshape(1, 3), cloth_pos]).astype(np.float32)
    keypoints = farthest_point_sampling(cloth_pos, num_keypoints)
    return np.concatenate([ball_pos, keypoints.reshape(-1)]).astype(np.float32)


def predict_next_state(model, model_type: str, state: np.ndarray, action: np.ndarray, device: torch.device):
    with torch.no_grad():
        action_t = torch.from_numpy(action[None].astype(np.float32)).to(device)
        if state.ndim == 2:
            state_t = torch.from_numpy(state[None].astype(np.float32)).to(device)
            pred = model(state_t, action_t) if model_type == "gnn" else model(state_t.reshape(1, -1), action_t)
            if model_type == "transformer":
                pred = pred[:, 0]
            pred_np = pred.detach().cpu().numpy()[0]
        else:
            state_t = torch.from_numpy(state[None].astype(np.float32)).to(device)
            pred = model(state_t.reshape(1, -1), action_t)
            if model_type == "transformer":
                pred = pred[:, 0]
            pred_np = pred.detach().cpu().numpy()[0]
        return pred_np


def score_state(pred_state: np.ndarray, goal_ball: np.ndarray, state_representation: str) -> float:
    if state_representation == "particle":
        ball = pred_state[0]
    else:
        ball = pred_state[:3]
    return -float(np.linalg.norm(ball - goal_ball))


def main():
    config = load_yaml("config/mpc/config.yaml")
    env = IsaacEnv(config)

    dyn_model, dyn_model_type, state_rep = build_dynamics_model(config)
    use_gpu = bool(config.get("mpc", {}).get("use_gpu", True)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    dyn_model = dyn_model.to(device).eval()

    goal_ball = np.array(config["reward"]["goal"].get("ball_target", [0.5, 0.5, 0.5]), dtype=np.float32)
    horizon = int(config["eval"].get("max_steps", 100))
    num_samples = int(config["mpc"].get("num_samples", 64))
    action_min = np.array(config["mpc"]["action_bounds"]["min"], dtype=np.float32)
    action_max = np.array(config["mpc"]["action_bounds"]["max"], dtype=np.float32)
    num_keypoints = int((int(config["dynamics"].get("state_dim", 51)) - 3) / 3) if state_rep != "particle" else 16

    env.reset()
    for step in range(horizon):
        state = extract_state(env, state_rep, num_keypoints=num_keypoints)

        sampled_actions = np.random.uniform(action_min, action_max, size=(num_samples, 4)).astype(np.float32)
        scores = np.zeros(num_samples, dtype=np.float32)
        for i in range(num_samples):
            pred_state = predict_next_state(dyn_model, dyn_model_type, state, sampled_actions[i], device)
            scores[i] = score_state(pred_state, goal_ball, state_rep)

        best_idx = int(np.argmax(scores))
        best_action = sampled_actions[best_idx]
        obs, reward, done, info = env.step(best_action)

        ball_now = env.get_ball_position()
        dist = np.linalg.norm(ball_now - goal_ball)
        print(f"[step {step:03d}] score={scores[best_idx]:.4f} dist_to_goal={dist:.4f} action={best_action.tolist()}")

        if dist < 0.05:
            print("[visualize_mpc] Goal reached.")
            break

    env.close()


if __name__ == "__main__":
    main()
