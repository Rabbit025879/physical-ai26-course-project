# Running the Pipeline in Docker on an RTX 5090

How to record data, train ACT, and run rollouts on an RTX 5090 host
(Blackwell, compute capability 12.0 / `sm_120`) with `docker/compose.yaml`.
The container is built from the repository's unchanged `Dockerfile`.

## Why the RTX 5090 needs attention

| Environment | PyTorch | Works on the 5090? |
| --- | --- | --- |
| Docker image (`Dockerfile`) | `torch==2.7.0+cu128` (CUDA 12.8.1 base) | Yes: the cu128 build ships `sm_120` kernels |
| Host `.venv-sim` (`make install-sim`) | `torch==2.7.0+cu128` (`requirements-sim.txt`) | Yes |
| Host `.venv` (`make install-gen`, `uv.lock`) | `torch==2.7.0` from PyPI, the **cu126** build | **No**: `torch.cuda.is_available()` returns True, but the first kernel fails with `no kernel image is available for execution on the device` |

So on the 5090, **train inside the container** (or fix the host `.venv` as in
section 6). `python docker/check_gpu.py` checks the current environment.

## 1. Host requirements (once)

- NVIDIA driver 580.x, at least 580.65.06 (the version Isaac Sim 5.1 was tested
  with). Blackwell GPUs need the open kernel module (`nvidia-driver-580-open`).
- Docker and the NVIDIA Container Toolkit; install commands are in
  `docs/getting_started.md`, section 3.1.
  Also install `docker-compose-plugin` (the `docker compose` command), which
  that section leaves out. Use Docker from the official apt repository, not the
  snap package, which often fails to pass the NVIDIA GPU through.
- About 60 GB of free disk (the image is large, plus datasets and checkpoints).
- On a shared server, your user must be in the `docker` group.

Check that containers can see the GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

## 2. Build the image and set tokens

```bash
git submodule update --init --recursive        # the Dockerfile needs the IsaacLab submodule
cp docker/.env.example docker/.env             # fill in HF_TOKEN, WANDB_API_KEY, HF_USER, HOST_UID/GID, GPU
docker compose -f docker/compose.yaml build    # the first build takes long (Isaac Sim is ~20 GB)
```

`docker/.env` is git-ignored; never commit it. `huggingface_hub` and `wandb`
read `HF_TOKEN` and `WANDB_API_KEY` directly, so no `hf auth login` or
`wandb login` is needed inside the container.

## 3. Enter the container and check the GPU

```bash
docker compose -f docker/compose.yaml run --rm sim python docker/check_gpu.py
docker compose -f docker/compose.yaml run --rm sim          # interactive shell
```

`check_gpu.py` must end with `OK: matmul + conv ran on sm_120`.

- The repository is mounted at `/workspace/physicalai`; `datasets/` and
  `outputs/` are written straight to the host. On exit, `datasets/`,
  `outputs/` and `stores/` are chowned back to `HOST_UID:HOST_GID`.
- The Isaac Sim shader cache and the Hugging Face cache live in named volumes
  (`kit-cache`, ...), which survive `--rm`, so only the first Isaac Sim start
  spends minutes compiling shaders.
- Without a desktop (SSH), add `--headless` to every simulator command. For
  the GUI, run `xhost +local:root` on the host first and make sure `DISPLAY`
  is set.

## 4. Smoke test inside the container

In the container, `python` and `lerobot-train` are the system (cu128)
environment. **Do not use `uv run`**: it would create a separate cu126 `.venv`.

```bash
# record 5 episodes
python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 5 \
  --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id ${HF_USER}/cup-stacking-smoke

# train 200 steps
lerobot-train --dataset.repo_id=${HF_USER}/cup-stacking-smoke \
  --dataset.root=datasets/${HF_USER}/cup-stacking-smoke \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --steps=200 --save_freq=200 --output_dir=outputs/train/smoke --job_name=smoke --wandb.enable=false

# 3 rollout episodes
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/smoke/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless --eval_rounds=3
```

If training fails at the first batch with a video decoding error (torchcodec /
libav), add `--dataset.video_backend=pyav`.

Data verification (`scripts/store.py ingest/verify/compare`) needs no GPU; run
it on the host with `uv run` as described in the course documentation.

## 5. Recording and training on one 5090

ACT training uses a few GB of GPU memory and Isaac Sim recording roughly
10–16 GB, so a 32 GB 5090 can usually run both at once, but each slows the
other down. Prefer recording or rollouts during the day and training
overnight. Two containers can run at the same time (`docker compose ... run
--rm sim` twice), but **only one process may write to a given dataset**.

## 6. Training with the host `.venv` on a 5090

To skip the container, replace torch with the cu128 build after
`make install-gen`:

```bash
uv pip install --python .venv/bin/python --reinstall \
  torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python docker/check_gpu.py
```

Then use `source .venv/bin/activate` or `uv run --no-sync ...`. A plain
`uv run` or `uv sync` reinstalls the cu126 torch from `uv.lock`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `could not select device driver "" with capabilities: [[gpu]]` | The NVIDIA Container Toolkit is missing or not configured: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `no kernel image is available for execution on the device` | A cu126 torch is in use. Run in the container, or switch to cu128 as in section 6 |
| `ERROR_INCOMPATIBLE_DRIVER`, no Vulkan ICD found | The host lacks `nvidia_icd.json` or the EGL vendor file; see `bash scripts/setup_brev_host.sh` |
| Isaac Sim crashes when the renderer starts | Crashes of Isaac Sim 5.1 on a 5090 with the 580-open driver are reported on the NVIDIA forums. Use `--headless` first, then try driver 580.65.06 or the latest 580 Production Branch |
| `Could not load libtorchcodec ... libnppicc.so.12` at the first training batch | The simulator environment's torchcodec build needs CUDA NPP libraries that a host without the CUDA toolkit lacks. Add `--dataset.video_backend=pyav` to `lerobot-train` (verified on the RTX 5090 host with `.venv-sim`: ACT trains at about 11.7 steps/s with batch size 8) |
| PhysX is very slow or hangs during recording | PhysX fell back to the CPU, usually a missing `libcuda.so` link; see `setup_brev_host.sh` |
