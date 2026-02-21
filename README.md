# Cloth Manipulation

This repository is a cloth-mediated manipulation project built around:
- `env/isaac_env.py` (simulation environment)
- `model/perception_net.py` (RGB-D to state)
- `model/dynamics_net.py` (state transition model)
- `train/train_perception.py`
- `train/train_dynamics.py`
- `visualize_mpc.py` (lightweight MPC-style random-shooting demo)

## Setup

```bash
conda env create -f env.yaml
conda activate cloth-manip
```

## Generate Data

```bash
python -m data_gen.perception_data
python -m data_gen.dynamics_data
```

Data is written to:
- `data/perception_data`
- `data/dynamics_data`

## Train

```bash
python -m train.train_perception
python -m train.train_dynamics
```

Checkpoints are written to:
- `data/perception_model/<timestamp>/net_best.pth`
- `data/dynamics_model/<timestamp>/net_best.pth`

## Configure MPC Demo

Edit `config/mpc/config.yaml`:
- set `dynamics.checkpoint` to a trained dynamics checkpoint
- optionally set `reward.goal.ball_target`

Run:

```bash
python visualize_mpc.py
```

## Optional Download Scripts

The scripts support URL-based download via environment variables:

```bash
# data
PERCEPTION_DATA_URL=... DYNAMICS_DATA_URL=... bash scripts/download_data.sh

# checkpoints
PERCEPTION_CKPT_URL=... DYNAMICS_CKPT_URL=... bash scripts/download_model.sh
```

## Remote Training

See `README-remote.md` for GitHub + AutoDL + Docker workflow.
