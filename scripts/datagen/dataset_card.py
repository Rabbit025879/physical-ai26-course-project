"""Write how a dataset was made into the dataset itself: meta/g3_provenance.json and README.md.

README.md is the Hugging Face dataset card (it is uploaded with the dataset).
Facts that can be read from the data are computed here (episodes, frames, episode
lengths, cup start ranges, light ranges, spec cell coverage, QC summary). Facts the
data does not hold are given on the command line: the git commit of the recording
code, the task id and state machine version actually used, the recording command
and seed, and free notes. Re-running overwrites both files.

Usage (general environment, repository root):
  .venv/bin/python scripts/datagen/dataset_card.py datasets/physical-ai-g3/cup-stacking-r1-improve2 \\
      --git-commit 3b09e0f --task-id HCIS-CupStacking-SingleArm-v0 --state-machine "original (cup_stacking.py)" \\
      --command "generate.py --num_demos 400 --num_envs 8 ..." --seed "time-based (not recorded)" \\
      --qc-json outputs/qc/cup-stacking-r1-improve2.json --spec my_specs/object_pose.ttl \\
      --note "..." --note "..."
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fill_coverage_gaps import episode_start_positions, read_object_grids  # noqa: E402


def light_ranges(dataset: str) -> dict[str, list[float]] | None:
    files = sorted(glob.glob(os.path.join(dataset, "data", "**", "*.parquet"), recursive=True))
    cols = pd.read_parquet(files[0]).columns
    if "lighting.rect_light" not in cols:
        return None
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "lighting.rect_light"]) for f in files)
    first = np.stack(df.sort_values("frame_index").groupby("episode_index").head(1)["lighting.rect_light"].to_numpy())
    return {"intensity": [float(first[:, 0].min()), float(first[:, 0].max())],
            "color_temperature_K": [float(first[:, 1].min()), float(first[:, 1].max())]}


def episode_lengths(dataset: str) -> list[int]:
    files = sorted(glob.glob(os.path.join(dataset, "data", "**", "*.parquet"), recursive=True))
    df = pd.concat(pd.read_parquet(f, columns=["episode_index"]) for f in files)
    return df.groupby("episode_index").size().tolist()


def coverage(dataset: str, spec: str) -> dict[str, str]:
    """'cells meeting the minimum / all cells' per object, same counting as fill_coverage_gaps.py."""
    grids = read_object_grids(spec)
    starts = episode_start_positions(dataset, [g.name for g in grids])
    out = {}
    for g in grids:
        counts = np.zeros((g.cells_x, g.cells_y), dtype=int)
        for x, y in zip(starts[f"{g.name}_x"], starts[f"{g.name}_y"]):
            cell = g.cell_of(x, y)
            if cell:
                counts[cell] += 1
        out[g.name] = f"{int((counts >= g.min_per_cell).sum())}/{counts.size} cells with >= {g.min_per_cell} episodes"
    return out


def start_ranges(dataset: str, names: list[str]) -> dict[str, dict[str, list[float]]]:
    starts = episode_start_positions(dataset, names)
    return {n: {"x": [round(float(starts[f"{n}_x"].min()), 3), round(float(starts[f"{n}_x"].max()), 3)],
                "y": [round(float(starts[f"{n}_y"].min()), 3), round(float(starts[f"{n}_y"].max()), 3)]} for n in names}


def qc_summary(qc_json: str) -> dict:
    episodes = json.load(open(qc_json))["episodes"]
    kinds: dict[str, int] = {}
    for e in episodes:
        for issue in {i.split("(")[0] for i in e["issues"]}:
            kinds[issue] = kinds.get(issue, 0) + 1
    return {"file": qc_json, "passed": sum(not e["issues"] for e in episodes), "total": len(episodes),
            "issues": kinds, "graded_failures": [e["episode"] for e in episodes if not e["success"]]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--git-commit", required=True, help="commit of the code that recorded the data")
    p.add_argument("--task-id", required=True, help="task actually used (settings, not just the name in the data)")
    p.add_argument("--state-machine", required=True, help="e.g. 'original (cup_stacking.py)' or 'tuned (cup_stacking_tuned.py)'")
    p.add_argument("--command", default="", help="recording command line(s)")
    p.add_argument("--seed", default="not recorded")
    p.add_argument("--qc-json", help="qc_dataset.py --json output")
    p.add_argument("--spec", help="object pose spec (.ttl) for the coverage line")
    p.add_argument("--note", action="append", default=[], help="free text, repeatable")
    a = p.parse_args()

    info = json.load(open(os.path.join(a.dataset, "meta", "info.json")))
    name = os.path.basename(os.path.normpath(a.dataset))
    lengths = episode_lengths(a.dataset)
    objects = ["blue_cup", "pink_cup"]
    prov = {
        "dataset": name,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": a.git_commit,
        "task_id": a.task_id,
        "state_machine": a.state_machine,
        "command": a.command,
        "seed": a.seed,
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "fps": info["fps"],
        "episode_length": {"min": min(lengths), "median": int(np.median(lengths)), "max": max(lengths)},
        "cameras": [k for k in info["features"] if k.startswith("observation.images.")],
        "cup_start_ranges": start_ranges(a.dataset, objects),
        "light_ranges": light_ranges(a.dataset),
        "coverage": coverage(a.dataset, a.spec) if a.spec else None,
        "qc": qc_summary(a.qc_json) if a.qc_json else None,
        "notes": a.note,
    }
    with open(os.path.join(a.dataset, "meta", "g3_provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)

    r = prov["cup_start_ranges"]
    lines = [
        "---", "license: apache-2.0", "task_categories:", "- robotics", "tags:", "- LeRobot", "- cup-stacking", "---",
        f"# {name}", "",
        f"- Task: {a.task_id}, state machine: {a.state_machine}",
        f"- Code: commit {a.git_commit}",
        f"- Recording: {a.command or 'see notes'} (seed: {a.seed})",
        f"- Size: {prov['episodes']} episodes, {prov['frames']:,} frames, {prov['fps']} fps; "
        f"episode length {prov['episode_length']['min']}-{prov['episode_length']['max']} frames",
        f"- Cameras: {', '.join(prov['cameras'])}",
        f"- Cup start x/y ranges: blue x {r['blue_cup']['x']} y {r['blue_cup']['y']}; "
        f"pink x {r['pink_cup']['x']} y {r['pink_cup']['y']}",
    ]
    if prov["light_ranges"]:
        lr = prov["light_ranges"]
        lines.append(f"- Light: intensity {lr['intensity'][0]:.0f}-{lr['intensity'][1]:.0f}, "
                     f"colour temperature {lr['color_temperature_K'][0]:.0f}-{lr['color_temperature_K'][1]:.0f} K")
    if prov["coverage"]:
        lines.append(f"- Coverage vs {a.spec}: " + "; ".join(f"{k} {v}" for k, v in prov["coverage"].items()))
    if prov["qc"]:
        q = prov["qc"]
        lines.append(f"- QC (scripts/qc_dataset.py): {q['passed']}/{q['total']} pass every check; issues {q['issues']}; "
                     f"episodes failing the graded success check: {q['graded_failures']}")
    lines += [f"- Note: {n}" for n in a.note]
    lines += ["- Full record: meta/g3_provenance.json", "- Training: on machines without the CUDA toolkit, add `--dataset.video_backend=pyav`", ""]
    with open(os.path.join(a.dataset, "README.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
