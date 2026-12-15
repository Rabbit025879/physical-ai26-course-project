# 在 RTX 5090 上用 Docker 跑整條流程

這份是組內筆記：在 RTX 5090（Blackwell，compute capability 12.0 / `sm_120`）主機上，
用 `docker/compose.yaml` 跑收資料、ACT 訓練和 rollout。容器直接用 repo 原本的 `Dockerfile`，沒有改。

## 為什麼要注意 5090

| 環境 | PyTorch | 5090 能不能跑 |
| --- | --- | --- |
| Docker image（`Dockerfile`） | `torch==2.7.0+cu128`（CUDA 12.8.1 base） | 可以，cu128 版有 `sm_120` kernel |
| 主機 `.venv-sim`（`make install-sim`） | `torch==2.7.0+cu128`（`requirements-sim.txt`） | 可以 |
| 主機 `.venv`（`make install-gen`，uv.lock） | `torch==2.7.0` 來自 PyPI，是 **cu126** 版 | **不行**：`is_available()` 會是 True，但第一個 kernel 就報 `no kernel image is available for execution on the device` |

所以在 5090 上**訓練請在容器裡跑**（或照最後一節修主機 `.venv`）。`python docker/check_gpu.py` 可以直接驗證目前環境。

## 1. 主機需求（只做一次）

- NVIDIA 驅動 580.x，至少 580.65.06（Isaac Sim 5.1 測試的版本）。Blackwell 需要 open kernel module（`nvidia-driver-580-open`）。
- Docker 與 NVIDIA Container Toolkit，安裝指令在 `docs/getting_started.md` 3.1 節。
- 約 60 GB 空間（image 本身就很大，再加資料集與 checkpoint）。
- 共用伺服器上要在 `docker` 群組裡，否則請管理者加。

確認 GPU 進得了容器：

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

## 2. 建 image、設定 token

```bash
git submodule update --init --recursive        # Dockerfile 需要 IsaacLab submodule
cp docker/.env.example docker/.env             # 填 HF_TOKEN、WANDB_API_KEY、HF_USER、HOST_UID/GID、GPU
docker compose -f docker/compose.yaml build    # 第一次很久（下載 Isaac Sim 約 20 GB）
```

`docker/.env` 已在 `.gitignore`，不要 commit。`HF_TOKEN` 和 `WANDB_API_KEY` 會被 `huggingface_hub` / `wandb` 直接讀取，容器裡不用再 `hf auth login`、`wandb login`。

## 3. 進容器、檢查 GPU

```bash
docker compose -f docker/compose.yaml run --rm sim python docker/check_gpu.py
docker compose -f docker/compose.yaml run --rm sim          # 互動 shell
```

`check_gpu.py` 最後要印出 `OK: matmul + conv ran on sm_120`。

- repo 掛在 `/workspace/physicalai`，`datasets/`、`outputs/` 直接寫回主機；離開容器時會自動 chown 回 `HOST_UID:HOST_GID`。
- Isaac Sim 的 shader cache、HF cache 放在 named volume（`kit-cache` 等），`--rm` 也不會清掉，所以只有第一次開 Isaac Sim 會卡幾分鐘編 shader。
- 沒有桌面（SSH）時所有模擬指令都加 `--headless`。要開視窗：主機先 `xhost +local:root`，並確認 `DISPLAY` 有設。

## 4. 在容器裡跑 smoke test

容器裡的 `python` / `lerobot-train` 都是 cu128 的系統環境，**不要用 `uv run`**（會另建 cu126 的 `.venv`）。

```bash
# 錄 5 筆
python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 5 \
  --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id ${HF_USER}/cup-stacking-smoke

# 訓練 200 步
lerobot-train --dataset.repo_id=${HF_USER}/cup-stacking-smoke \
  --dataset.root=datasets/${HF_USER}/cup-stacking-smoke \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --steps=200 --save_freq=200 --output_dir=outputs/train/smoke --job_name=smoke --wandb.enable=false

# rollout 3 回合
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/smoke/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless --eval_rounds=3
```

訓練在第一個 batch 就出現影片解碼錯誤（torchcodec / libav）時，加 `--dataset.video_backend=pyav`。

資料驗證（`scripts/store.py ingest/verify/compare`）不需要 GPU，照課程文件在主機用 `uv run` 跑即可。

## 5. 一台 5090 同時收資料和訓練

ACT 訓練約佔幾 GB 顯示記憶體，Isaac Sim 收資料約 10–16 GB，32 GB 的 5090 通常可以同時跑，但會互相拖慢。
建議：白天收資料或 rollout，晚上訓練。兩個容器可以同時開（`docker compose ... run --rm sim` 開兩次），
但**同一份資料集只能有一個行程在寫**。

## 6. 主機 `.venv` 要在 5090 上訓練時

不想用容器的話，`make install-gen` 之後把 torch 換成 cu128 版：

```bash
uv pip install --python .venv/bin/python --reinstall \
  torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python docker/check_gpu.py
```

之後用 `source .venv/bin/activate` 或 `uv run --no-sync ...`。普通的 `uv run` / `uv sync` 會照 `uv.lock` 把 torch 換回 cu126。

## 疑難排解

| 現象 | 處理 |
| --- | --- |
| `could not select device driver "" with capabilities: [[gpu]]` | 沒裝或沒設定 NVIDIA Container Toolkit：`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `no kernel image is available for execution on the device` | 用到 cu126 的 torch。在容器裡跑，或照第 6 節換 cu128 |
| `ERROR_INCOMPATIBLE_DRIVER`、找不到 Vulkan ICD | 主機缺 `nvidia_icd.json` 或 EGL vendor 檔，見 `bash scripts/setup_brev_host.sh` |
| Isaac Sim 開到 renderer 就 crash | NVIDIA 論壇有 5090 + 580-open 在 Isaac Sim 5.1 crash 的回報；先確認是 `--headless`，再試 580.65.06 或最新 580 Production Branch 驅動 |
| 收資料時 PhysX 很慢或卡住 | PhysX 跑到 CPU 上了，通常是 `libcuda.so` 連結缺失，同上 `setup_brev_host.sh` |
