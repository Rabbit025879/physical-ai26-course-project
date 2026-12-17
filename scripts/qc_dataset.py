"""Per-episode quality check for a recorded cup-stacking LeRobot dataset.

Flags episodes that would teach the policy something wrong, and prints the
list of episodes to keep, ready for `lerobot-train --dataset.episodes=[...]`.
Nothing in the dataset is changed.

Checks (thresholds are options):
  success   final frame passes the graded success check (blue cup within
            --xy-tol of the pink cup in x and y, and --z-min..--z-max above it)
  push      blue cup slid more than --push-max on the table before it was lifted
            (the gripper pushed it instead of grasping it cleanly)
  lift      blue cup was never lifted
  pink      pink cup moved more than --pink-max during the episode
  grip      gripper command did not change exactly twice (close, open)
  jump      a joint-position target changed more than --jump-max rad in one step
  length    episode length differs from the median by more than --len-tol frames
  nan       NaN in state or action

Usage (general environment):
  .venv/bin/python scripts/qc_dataset.py datasets/physical-ai-g3/cup-stacking-r1-improve2
  .venv/bin/python scripts/qc_dataset.py <dataset> --json outputs/qc/<name>.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

COLUMNS = [
    "episode_index",
    "frame_index",
    "action",
    "observation.state",
    "object_position.blue_cup",
    "object_position.pink_cup",
]


def load(dataset: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(dataset, "data", "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"No parquet files under {dataset}/data")
    df = pd.concat(pd.read_parquet(f, columns=COLUMNS) for f in files)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def check_episode(g: pd.DataFrame, a: argparse.Namespace) -> dict:
    blue = np.stack(g["object_position.blue_cup"].to_numpy())
    pink = np.stack(g["object_position.pink_cup"].to_numpy())
    act = np.stack(g["action"].to_numpy())
    state = np.stack(g["observation.state"].to_numpy())

    lifted = blue[:, 2] > blue[0, 2] + a.lift_min
    lift_frame = int(np.argmax(lifted)) if lifted.any() else -1
    push = float(np.linalg.norm(blue[lift_frame - 1, :2] - blue[0, :2])) if lift_frame > 0 else float("nan")
    pink_move = float(np.linalg.norm(pink[:, :2] - pink[0, :2], axis=1).max())
    off = blue[-1] - pink[-1]
    success = bool(np.all(np.abs(off[:2]) <= a.xy_tol) and a.z_min <= off[2] <= a.z_max)
    grip_changes = int((np.diff(np.sign(act[:, -1])) != 0).sum())
    jump = float(np.abs(np.diff(act[:, :-1], axis=0)).max()) if len(act) > 1 else 0.0
    has_nan = bool(np.isnan(act).any() or np.isnan(state).any())

    issues = []
    if not success:
        issues.append(f"success(dxy={np.abs(off[:2]).max():.3f},dz={off[2]:.3f})")
    if lift_frame < 0:
        issues.append("lift")
    elif push > a.push_max:
        issues.append(f"push({push:.3f})")
    if pink_move > a.pink_max:
        issues.append(f"pink({pink_move:.3f})")
    if grip_changes != 2:
        issues.append(f"grip({grip_changes})")
    if jump > a.jump_max:
        issues.append(f"jump({jump:.3f})")
    if has_nan:
        issues.append("nan")

    return {
        "episode": int(g["episode_index"].iloc[0]),
        "length": len(g),
        "success": success,
        "final_dxy": float(np.abs(off[:2]).max()),
        "final_dz": float(off[2]),
        "push": push,
        "pink_move": pink_move,
        "grip_changes": grip_changes,
        "max_jump": jump,
        "blue_start": [round(float(v), 3) for v in blue[0, :2]],
        "pink_start": [round(float(v), 3) for v in pink[0, :2]],
        "issues": issues,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="dataset folder, e.g. datasets/physical-ai-g3/cup-stacking-r1-improve2")
    p.add_argument("--xy-tol", type=float, default=0.02)
    p.add_argument("--z-min", type=float, default=0.08)
    p.add_argument("--z-max", type=float, default=0.10)
    p.add_argument("--lift-min", type=float, default=0.02, help="blue cup z rise that counts as lifted (m)")
    p.add_argument("--push-max", type=float, default=0.02, help="max blue-cup slide before lift (m)")
    p.add_argument("--pink-max", type=float, default=0.01, help="max pink-cup movement (m)")
    p.add_argument("--jump-max", type=float, default=0.2, help="max joint-target change per step (rad)")
    p.add_argument("--len-tol", type=int, default=30, help="allowed deviation from median length (frames)")
    p.add_argument("--json", help="write per-episode results to this file")
    a = p.parse_args()

    df = load(a.dataset)
    rows = [check_episode(g, a) for _, g in df.groupby("episode_index")]
    med = int(np.median([r["length"] for r in rows]))
    for r in rows:
        if abs(r["length"] - med) > a.len_tol:
            r["issues"].append(f"length({r['length']})")

    bad = [r for r in rows if r["issues"]]
    good = [r["episode"] for r in rows if not r["issues"]]
    push = np.array([r["push"] for r in rows], dtype=float)

    print(f"Dataset : {a.dataset}")
    print(f"Episodes: {len(rows)}   frames: {len(df)}   median length: {med}")
    print(f"Passed  : {len(good)}   flagged: {len(bad)}")
    print()
    print(f"  graded success at last frame : {sum(r['success'] for r in rows)}/{len(rows)}")
    print(f"  blue pushed before lift      : >1cm {int(np.nansum(push > 0.01))}, >{a.push_max*100:.0f}cm "
          f"{int(np.nansum(push > a.push_max))}, max {np.nanmax(push) if np.isfinite(push).any() else float('nan'):.3f} m")
    print(f"  never lifted                 : {sum('lift' in r['issues'] for r in rows)}")
    print(f"  pink moved > {a.pink_max*100:.0f}cm             : {sum(any(i.startswith('pink') for i in r['issues']) for r in rows)}")
    print(f"  gripper changes != 2         : {sum(r['grip_changes'] != 2 for r in rows)}")
    print(f"  max joint jump               : median {np.median([r['max_jump'] for r in rows]):.3f}, "
          f"max {max(r['max_jump'] for r in rows):.3f} rad")
    if bad:
        print("\nFlagged episodes:")
        for r in bad:
            print(f"  ep {r['episode']:4d}  blue@{r['blue_start']} pink@{r['pink_start']}  {', '.join(r['issues'])}")
    print("\nTrain on the passed episodes only:")
    print(f"  --dataset.episodes='[{','.join(map(str, good))}]'")

    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"dataset": a.dataset, "good": good, "episodes": rows}, f, indent=1)
        print(f"\nWrote {a.json}")


if __name__ == "__main__":
    main()
