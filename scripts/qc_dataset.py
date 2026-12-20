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
  rough     joint targets are much less smooth than usual: mean |second difference|
            above --rough-factor x the dataset median
  inconsistent
            the episode's actions differ much more from episodes that started
            from nearly the same cup positions than is usual in the dataset

The last two follow "Data Quality in Imitation Learning" (Belkhale et al. 2023,
arXiv:2306.02437): good demonstrations are consistent (similar states get
similar actions) and smooth; an outlier among its neighbours teaches the
policy a conflicting action for the same situation.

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

CONSISTENCY_SAMPLES = 100  # points per episode when comparing action trajectories
# Joints compared in the consistency check: arm joints 1-6. Joint 7 (wrist rotation) is left
# out because the state machine draws a random gripper yaw (+-0.15 rad) every episode on
# purpose; including it would flag that intended variety as "inconsistent".
CONSISTENCY_JOINTS = slice(0, 6)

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
    # Smoothness: mean absolute second difference of the arm joint targets (rad/step^2).
    roughness = float(np.abs(np.diff(act[:, :-1], n=2, axis=0)).mean()) if len(act) > 2 else 0.0
    # Arm joint targets resampled to a fixed number of points, for comparing episodes of different length.
    t_src = np.linspace(0.0, 1.0, len(act))
    t_dst = np.linspace(0.0, 1.0, CONSISTENCY_SAMPLES)
    arm = act[:, CONSISTENCY_JOINTS]
    action_curve = np.stack([np.interp(t_dst, t_src, arm[:, k]) for k in range(arm.shape[1])], axis=1)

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
        "roughness": roughness,
        "_action_curve": action_curve,  # internal, removed before printing / JSON
        "blue_start": [round(float(v), 3) for v in blue[0, :2]],
        "pink_start": [round(float(v), 3) for v in pink[0, :2]],
        "issues": issues,
    }


def flag_rough_episodes(rows: list[dict], factor: float) -> float:
    """Flag episodes whose roughness exceeds `factor` x the median; returns the median."""
    median = float(np.median([r["roughness"] for r in rows]))
    if median <= 0.0:  # e.g. all actions constant: nothing to compare against
        return median
    for r in rows:
        if r["roughness"] > factor * median:
            r["issues"].append(f"rough({r['roughness'] / median:.1f}x median)")
    return median


def flag_inconsistent_episodes(rows: list[dict], radius: float, mad_k: float, min_neighbours: int) -> float:
    """Action divergence from neighbouring episodes (Belkhale et al. 2023).

    Neighbours: episodes where BOTH cups start within `radius` metres of this episode's
    cups (checked per cup). An episode's divergence is the mean |action difference| (rad,
    arm joints 1-6, see CONSISTENCY_JOINTS) to its
    neighbours over the resampled trajectory. Episodes with at least `min_neighbours`
    neighbours and divergence above median + mad_k * MAD are flagged. Returns the median.
    """
    blue = np.array([r["blue_start"] for r in rows], dtype=float)
    pink = np.array([r["pink_start"] for r in rows], dtype=float)
    curves = np.stack([r["_action_curve"] for r in rows])
    dist = np.maximum(
        np.linalg.norm(blue[:, None] - blue[None], axis=-1), np.linalg.norm(pink[:, None] - pink[None], axis=-1)
    )
    for i, r in enumerate(rows):
        neighbours = [j for j in np.flatnonzero(dist[i] <= radius) if j != i]
        r["neighbours"] = len(neighbours)
        r["divergence"] = (
            float(np.mean([np.abs(curves[i] - curves[j]).mean() for j in neighbours])) if neighbours else float("nan")
        )
    scored = np.array([r["divergence"] for r in rows if r["neighbours"] >= min_neighbours])
    if scored.size == 0:
        return float("nan")
    median = float(np.median(scored))
    mad = float(np.median(np.abs(scored - median))) or 1e-9
    for r in rows:
        if r["neighbours"] >= min_neighbours and r["divergence"] > median + mad_k * mad:
            r["issues"].append(f"inconsistent(div={r['divergence']:.3f} vs median {median:.3f}, {r['neighbours']} nb)")
    return median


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
    p.add_argument("--rough-factor", type=float, default=3.0, help="flag roughness above this x the median")
    p.add_argument("--neighbour-radius", type=float, default=0.04, help="max start-position distance per cup for neighbours (m)")
    p.add_argument("--inconsistency-mad", type=float, default=4.0, help="flag divergence above median + k*MAD")
    p.add_argument("--min-neighbours", type=int, default=2, help="score consistency only with this many neighbours")
    p.add_argument("--json", help="write per-episode results to this file")
    a = p.parse_args()

    df = load(a.dataset)
    rows = [check_episode(g, a) for _, g in df.groupby("episode_index")]
    med = int(np.median([r["length"] for r in rows]))
    for r in rows:
        if abs(r["length"] - med) > a.len_tol:
            r["issues"].append(f"length({r['length']})")
    rough_median = flag_rough_episodes(rows, a.rough_factor)
    divergence_median = flag_inconsistent_episodes(rows, a.neighbour_radius, a.inconsistency_mad, a.min_neighbours)
    for r in rows:
        del r["_action_curve"]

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
    print(f"  roughness (mean |2nd diff|)  : median {rough_median:.5f} rad, flagged "
          f"{sum(any(i.startswith('rough') for i in r['issues']) for r in rows)}")
    scored = sum(r["neighbours"] >= a.min_neighbours for r in rows)
    print(f"  action consistency           : median divergence {divergence_median:.4f} rad over {scored} episodes "
          f"with >= {a.min_neighbours} neighbours within {a.neighbour_radius*100:.0f} cm, flagged "
          f"{sum(any(i.startswith('inconsistent') for i in r['issues']) for r in rows)}")
    if bad:
        print("\nFlagged episodes:")
        for r in bad:
            print(f"  ep {r['episode']:4d}  blue@{r['blue_start']} pink@{r['pink_start']}  {', '.join(r['issues'])}")
    print("\nTrain on the passed episodes only:")
    print(f"  --dataset.episodes='[{','.join(map(str, good))}]'")

    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as f:
            # NaN (no neighbours) is not valid JSON; write null instead.
            clean = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]
            json.dump({"dataset": a.dataset, "good": good, "episodes": clean}, f, indent=1)
        print(f"\nWrote {a.json}")


if __name__ == "__main__":
    main()
