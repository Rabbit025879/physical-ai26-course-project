"""Copy an ACT checkpoint and change only how many actions it executes per inference.

Why: the leaderboard runs scripts/rollout.py without --policy_action_horizon, so it uses the
n_action_steps stored in the checkpoint's config. Our ACT runs were trained with chunk 100 and
n_action_steps 100, but executing 50 actions per inference (h50) or temporal ensembling (TE)
works better on the public eval (docs/experiments/cup_stacking_experiment_log.md). This script
writes a copy whose config already holds the chosen setting. The weights and the normaliser
files are copied byte for byte; the script checks that afterwards.

Two modes:
  --n_action_steps N         execute the first N actions of every chunk (1 <= N <= chunk_size);
                             temporal_ensemble_coeff is set to null
  --temporal_ensemble COEFF  query every step and average overlapping chunks with weights
                             exp(-COEFF * i), i = 0 for the oldest action (ACT, Zhao et al. 2023);
                             n_action_steps is set to 1, as LeRobot requires for TE

Both config.json and the "policy" section of train_config.json are changed, so the two agree.

Usage (repository root, any Python 3.9+):
  python3 scripts/flywheel/make_horizon_variant.py \\
      outputs/train/act_r1-improve3_b32/checkpoints/last/pretrained_model \\
      outputs/train/act_r1-improve3_b32/h50_variant/pretrained_model --n_action_steps 50
Check it with the unchanged course script; the log line "[SyncPolicy] ... n_action_steps=50"
confirms the stored value is used (that line does not show temporal_ensemble_coeff; for a TE
variant read it from <out_dir>/config.json):
  python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \\
      --policy_checkpoint_path=<out_dir> ... (no --policy_action_horizon)
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
import sys

CONFIGS = ("config.json", "train_config.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", help="checkpoint folder (contains config.json and model.safetensors)")
    p.add_argument("out", help="new folder; must not exist yet")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--n_action_steps", type=int)
    mode.add_argument("--temporal_ensemble", type=float, metavar="COEFF")
    a = p.parse_args()

    cfg_path = os.path.join(a.src, "config.json")
    if not os.path.isfile(cfg_path) or not os.path.isfile(os.path.join(a.src, "model.safetensors")):
        sys.exit(f"{a.src}: not a LeRobot checkpoint folder (config.json / model.safetensors missing)")
    if os.path.exists(a.out):
        sys.exit(f"{a.out} already exists; remove it or pick another folder")
    cfg = json.load(open(cfg_path))
    if cfg.get("type") != "act":
        sys.exit(f"{a.src}: policy type is {cfg.get('type')!r}, this script is for ACT")
    chunk = cfg["chunk_size"]
    if a.n_action_steps is not None:
        if not 1 <= a.n_action_steps <= chunk:
            sys.exit(f"--n_action_steps must be in 1..{chunk} (chunk_size)")
        new = {"n_action_steps": a.n_action_steps, "temporal_ensemble_coeff": None}
    else:
        if a.temporal_ensemble < 0:
            sys.exit("--temporal_ensemble must be >= 0")
        new = {"n_action_steps": 1, "temporal_ensemble_coeff": a.temporal_ensemble}

    shutil.copytree(a.src, a.out)
    for name in CONFIGS:
        path = os.path.join(a.out, name)
        if not os.path.isfile(path):
            continue
        data = json.load(open(path))
        section = data if name == "config.json" else data.get("policy")
        if not isinstance(section, dict) or "n_action_steps" not in section:
            sys.exit(f"{path}: no n_action_steps field; config layout not as expected")
        section.update(new)
        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    # Everything except the two configs must be byte-identical to the source.
    for name in sorted(os.listdir(a.src)):
        if name in CONFIGS:
            continue
        src, dst = os.path.join(a.src, name), os.path.join(a.out, name)
        if os.path.isfile(src) and not filecmp.cmp(src, dst, shallow=False):
            sys.exit(f"{dst} differs from the source after copying")
    print(f"{a.out}: chunk_size={chunk}, " + ", ".join(f"{k}={v}" for k, v in new.items())
          + "; weights and normalisers identical to the source")


if __name__ == "__main__":
    main()
