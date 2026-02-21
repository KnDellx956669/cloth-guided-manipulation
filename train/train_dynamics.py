import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

from dataset.dataset_dynamics import DynamicsDataset, DynamicsDatasetWithParticles
from model.dynamics_net import MLPDynamics, GNNDynamics, TransformerDynamics
from utils import (
    AverageMeter,
    count_trainable_parameters,
    get_current_YYYY_MM_DD_hh_mm_ss_ms,
    get_lr,
    load_yaml,
    save_yaml,
    set_seed,
)


def build_loss(loss_name):
    loss_name = loss_name.lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss()
    if loss_name == "huber":
        return nn.HuberLoss()
    raise ValueError(f"Unsupported loss_fn: {loss_name}")


def build_optimizer(config, model):
    train_cfg = config["train"]
    name = train_cfg["optimizer"].lower()
    lr = float(train_cfg["learning_rate"])
    if name == "adam":
        adam_cfg = train_cfg["adam"]
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(adam_cfg["beta1"], adam_cfg["beta2"]),
            eps=float(adam_cfg.get("eps", 1.0e-8)),
            weight_decay=float(adam_cfg.get("weight_decay", 0.0)),
        )
    if name == "sgd":
        sgd_cfg = train_cfg["sgd"]
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(sgd_cfg.get("momentum", 0.9)),
            weight_decay=float(sgd_cfg.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(config, optimizer):
    sc = config["train"]["lr_scheduler"]
    if not sc.get("enabled", False):
        return None
    if sc["type"] == "StepLR":
        return StepLR(optimizer, step_size=int(sc["step_size"]), gamma=float(sc["gamma"]))
    if sc["type"] == "ReduceLROnPlateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(sc["factor"]),
            patience=int(sc["patience"]),
            threshold_mode=sc["threshold_mode"],
            cooldown=int(sc["cooldown"]),
            verbose=True,
        )
    raise ValueError(f"Unsupported scheduler type: {sc['type']}")


def compute_reg_loss(model):
    reg = 0.0
    n_param = 0
    for p in model.parameters():
        reg = reg + (p ** 2).sum()
        n_param += p.numel()
    if n_param == 0:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return reg / n_param


def build_model(config):
    model_cfg = config["model"]
    model_type = model_cfg["type"].lower()
    if model_type == "mlp":
        return MLPDynamics(
            state_dim=int(model_cfg["state_dim"]),
            action_dim=int(model_cfg["action_dim"]),
            hidden_dims=model_cfg["mlp"]["hidden_dims"],
            output_delta=bool(model_cfg.get("output_delta", True)),
            dropout_rate=float(model_cfg["mlp"].get("dropout", 0.1)),
        )
    if model_type == "gnn":
        return GNNDynamics(
            particle_state_dim=int(model_cfg["gnn"].get("num_node_features", 3)),
            action_dim=int(model_cfg["action_dim"]),
            num_gnn_layers=int(model_cfg["gnn"]["num_layers"]),
            hidden_dim=int(model_cfg["gnn"]["hidden_dim"]),
            k=int(model_cfg["gnn"]["k_neighbors"]),
            output_delta=bool(model_cfg.get("output_delta", True)),
        )
    if model_type == "transformer":
        return TransformerDynamics(
            state_dim=int(model_cfg["state_dim"]),
            action_dim=int(model_cfg["action_dim"]),
            hidden_dim=int(model_cfg["transformer"]["hidden_dim"]),
            num_heads=int(model_cfg["transformer"]["num_heads"]),
            num_layers=int(model_cfg["transformer"]["num_layers"]),
            forecast_horizon=1,
            dropout_rate=float(model_cfg["transformer"]["dropout"]),
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def model_forward(model, model_type, state, action):
    if model_type == "gnn":
        if state.ndim == 2:
            if state.shape[1] % 3 != 0:
                raise ValueError("GNN dynamics expects particle state with dimension divisible by 3.")
            state = state.view(state.shape[0], -1, 3)
        pred = model(state, action)
        return pred

    if model_type == "transformer":
        pred = model(state, action)
        return pred[:, 0]

    return model(state, action)


def train():
    config = load_yaml("config/train/dynamics.yaml")
    set_seed(config["train"]["random_seed"])

    use_gpu = torch.cuda.is_available() and config.get("device", "cuda") == "cuda"
    device = torch.device("cuda" if use_gpu else "cpu")

    data_root = config["train"]["data_root"]
    use_particles = config["dataset"]["state_representation"] == "particle"
    if use_particles:
        dataset = DynamicsDatasetWithParticles(data_root)
    else:
        dataset = DynamicsDataset(data_root, state_representation=config["dataset"]["state_representation"])

    if len(dataset) == 0:
        raise RuntimeError(f"No data found in {data_root}")
    if len(dataset) < 2:
        raise RuntimeError("Dynamics dataset must contain at least 2 samples for train/valid split.")

    ratio = float(config["train"]["train_valid_ratio"])
    train_len = max(1, int(len(dataset) * ratio))
    valid_len = len(dataset) - train_len
    if valid_len == 0:
        valid_len = 1
        train_len = len(dataset) - 1

    generator = torch.Generator().manual_seed(config["train"]["random_seed"])
    train_set, valid_set = random_split(dataset, [train_len, valid_len], generator=generator)

    batch_size = int(config["dataset"]["batch_size"])
    num_workers = int(config["dataset"]["num_workers"])
    pin_memory = bool(config["dataset"].get("pin_memory", True))

    dataloaders = {
        "train": DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "valid": DataLoader(
            valid_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }

    model = build_model(config).to(device)
    model_type = config["model"]["type"].lower()
    print(f"model #params: {count_trainable_parameters(model)}")

    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)
    loss_fn = build_loss(config["train"]["loss_fn"])

    train_root = "data/dynamics_model"
    os.makedirs(train_root, exist_ok=True)
    train_dir = os.path.join(train_root, get_current_YYYY_MM_DD_hh_mm_ss_ms())
    os.makedirs(train_dir, exist_ok=True)
    save_yaml(config, os.path.join(train_dir, "config.yaml"))
    log_fout = open(os.path.join(train_dir, "log.txt"), "w")

    n_epoch = int(config["train"]["n_epoch"])
    log_per_iter = int(config["train"]["log_per_iter"])
    ckp_per_iter = int(config["train"]["ckp_per_iter"])
    lam_reg = float(config["train"].get("lam_reg", 0.0))

    global_iter = 0
    best_valid_loss = np.inf

    for epoch in range(n_epoch):
        for phase in ["train", "valid"]:
            model.train(phase == "train")
            meter_loss = AverageMeter()

            for i, data in enumerate(dataloaders[phase]):
                global_iter += 1

                state = data["state"].to(device, non_blocking=True)
                action = data["action"].to(device, non_blocking=True)
                target = data["next_state"].to(device, non_blocking=True)

                with torch.set_grad_enabled(phase == "train"):
                    pred = model_forward(model, model_type, state, action)
                    if model_type == "gnn" and target.ndim == 2:
                        target = target.view(target.shape[0], -1, 3)

                    data_loss = loss_fn(pred, target)
                    reg_loss = compute_reg_loss(model)
                    loss = data_loss + lam_reg * reg_loss

                if phase == "train":
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                meter_loss.update(loss.item(), state.shape[0])

                if i % log_per_iter == 0:
                    log = (
                        f"{phase} [{epoch}/{n_epoch}][{i}/{len(dataloaders[phase])}] "
                        f"LR: {get_lr(optimizer):.6f}, loss: {loss.item():.6f}, "
                        f"data: {data_loss.item():.6f}, reg: {reg_loss.item():.6f}"
                    )
                    print(log)
                    log_fout.write(log + "\n")
                    log_fout.flush()

                if phase == "train" and global_iter % ckp_per_iter == 0:
                    torch.save(model.state_dict(), os.path.join(train_dir, f"net_epoch_{epoch}_iter_{i}.pth"))

            epoch_log = (
                f"{phase} [{epoch}/{n_epoch}] Loss: {meter_loss.avg:.6f}, Best valid: {best_valid_loss:.6f}"
            )
            print(epoch_log)
            log_fout.write(epoch_log + "\n")
            log_fout.flush()

            if phase == "train" and scheduler is not None and config["train"]["lr_scheduler"]["type"] == "StepLR":
                scheduler.step()

            if phase == "valid":
                if (
                    scheduler is not None
                    and config["train"]["lr_scheduler"]["type"] == "ReduceLROnPlateau"
                ):
                    scheduler.step(meter_loss.avg)

                if meter_loss.avg < best_valid_loss:
                    best_valid_loss = meter_loss.avg
                    torch.save(model.state_dict(), os.path.join(train_dir, "net_best.pth"))

    log_fout.close()


if __name__ == "__main__":
    train()
