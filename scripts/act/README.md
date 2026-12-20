# ACT training helpers (group g3, Cup Stacking)

Run on the training machine (Pro6000 / hmi2), from the repo root of the fork.

| Step | Command |
|---|---|
| 1. GPU free? | `scripts/act/00_gpu_check.sh` |
| 2. Build .venv (run `conda deactivate` first if a conda env is active; the scripts refuse to run inside one) | `scripts/act/01_setup_gen.sh` (Blackwell GPU: add `--fix-blackwell`) |
| 3. HF login | `source .venv/bin/activate && hf auth whoami` (if not logged in: `hf auth login`, interactive, never `--token` on the command line) |
| 4. Decode check | `python scripts/act/02_check_dataset.py physical-ai-g3/cup-stacking-smoke` |
| 5. Smoke train | `scripts/act/train_act.sh physical-ai-g3/cup-stacking-smoke act_smoke 2000 8 1000` |
| 6. r1 baseline | `BATCH=32 scripts/act/start_r1_tmux.sh` |

After installing, always use `source .venv/bin/activate` (not `uv run`), otherwise `uv` re-syncs torch back to the locked CUDA 12.6 build.
Logs: `outputs/logs/`. Checkpoints: `outputs/train/<job>/checkpoints/<step>/pretrained_model/`.
