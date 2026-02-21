# Remote Workflow (GitHub + AutoDL + Docker)

## 1. Push to GitHub

```bash
git init
git add .
git commit -m "initial cloth-manip version"
git remote add origin <your-repo-url>
git branch -M main
git push -u origin main
```

## 2. Clone on AutoDL

```bash
git clone <your-repo-url>
cd <repo-name>
```

## 3. Build Docker Image

```bash
docker build -t cloth-manip:latest .
```

## 4. Run Container

```bash
docker run --gpus all --rm -it \
  -v $(pwd):/workspace/cloth-manip \
  -w /workspace/cloth-manip \
  cloth-manip:latest bash
```

## 5. (Optional) Download Data/Checkpoints

```bash
PERCEPTION_DATA_URL=... DYNAMICS_DATA_URL=... bash scripts/download_data.sh
PERCEPTION_CKPT_URL=... DYNAMICS_CKPT_URL=... bash scripts/download_model.sh
```

## 6. Train

```bash
bash run_train.sh perception
bash run_train.sh dynamics
```

## 7. Run MPC Demo

Set `dynamics.checkpoint` in `config/mpc/config.yaml`, then:

```bash
python visualize_mpc.py
```
