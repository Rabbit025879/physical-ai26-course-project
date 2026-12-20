"""Record extra cup-stacking episodes exactly where the dataset misses coverage.

Coverage-driven collection ("diversity over quantity", Lin et al. 2024, Data
Scaling Laws in Imitation Learning): instead of recording more episodes
everywhere, find the object-position grid cells of the spec that have fewer
than `minEpisodesPerCell` episodes, then record only there until every cell is
covered.

Loop, up to --max-passes times:
  1. Count, per cell of every object in the Object Poses spec, the episodes
     whose first frame puts the object in that cell.
  2. List the cells below the minimum. With --rollout-log, cells where rollout
     runs failed come first.
  3. For each gap cell: run scripts/datagen/generate.py with --resume and
     CUP_STACKING_SPAWN_AREAS restricted to that cell (the other cup keeps its
     default range), for enough attempts to cover the deficit at the expected
     state-machine success rate.

The dataset is copied to <dataset>.bak_<time> before the first recording.

Run from the repository root in the GENERAL environment (.venv); it starts the
simulator itself with .venv-sim:
  .venv/bin/python scripts/datagen/fill_coverage_gaps.py \\
      --dataset datasets/physical-ai-g3/cup-stacking-r1-improve3 \\
      --spec my_specs/object_pose.ttl \\
      --rollout-log outputs/rollout/20261217-143712.jsonl
Add --dry-run to only print the gap cells and the planned recordings.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace

CP = Namespace("http://taica.course/cp/ontology#")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# g3 task variant: its env cfg reads CUP_STACKING_SPAWN_AREAS, and it uses the tuned state machine.
TASK_ID = "HCIS-CupStacking-SingleArm-g3-v0"
SPAWN_AREAS_ENV_VAR = "CUP_STACKING_SPAWN_AREAS"  # read by cup_stacking_env_cfg.py


# ---------------------------------------------------------------------------
# Spec and coverage
# ---------------------------------------------------------------------------
@dataclass
class ObjectGrid:
    """Coverage grid of one object, read from an Object Poses spec (.ttl)."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    cells_x: int
    cells_y: int
    min_per_cell: int

    def cell_of(self, x: float, y: float) -> tuple[int, int] | None:
        """Grid cell (i along x, j along y) containing (x, y), or None outside the area."""
        if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
            return None
        i = min(int((x - self.x_min) / (self.x_max - self.x_min) * self.cells_x), self.cells_x - 1)
        j = min(int((y - self.y_min) / (self.y_max - self.y_min) * self.cells_y), self.cells_y - 1)
        return i, j

    def cell_bounds(self, i: int, j: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """((x_lo, x_hi), (y_lo, y_hi)) of cell (i, j)."""
        w = (self.x_max - self.x_min) / self.cells_x
        h = (self.y_max - self.y_min) / self.cells_y
        return (self.x_min + i * w, self.x_min + (i + 1) * w), (self.y_min + j * h, self.y_min + (j + 1) * h)


@dataclass
class GapCell:
    """A grid cell with fewer episodes than the spec requires."""

    grid: ObjectGrid
    i: int
    j: int
    have: int
    failed_rollouts: int = 0
    need: int = field(init=False)

    def __post_init__(self) -> None:
        self.need = self.grid.min_per_cell - self.have

    def describe(self) -> str:
        (x0, x1), (y0, y1) = self.grid.cell_bounds(self.i, self.j)
        return (
            f"{self.grid.name} cell (i={self.i}, j={self.j}) x=[{x0:.3f},{x1:.3f}] y=[{y0:.3f},{y1:.3f}]: "
            f"has {self.have}, needs {self.need} more, failed rollouts here: {self.failed_rollouts}"
        )


def read_object_grids(spec_path: str) -> list[ObjectGrid]:
    """Read every ObjectPositionRequirement of an Object Poses spec."""
    g = Graph()
    g.parse(spec_path, format="turtle")
    grids = []
    for req in g.subjects(predicate=CP.hasTaskObject):
        obj = g.value(req, CP.hasTaskObject)
        area = g.value(req, CP.hasAreaConfiguration)
        grid = g.value(area, CP.hasCoverageGrid)
        grids.append(
            ObjectGrid(
                name=str(g.value(obj, CP.name)),
                x_min=float(g.value(area, CP.areaXMin)),
                x_max=float(g.value(area, CP.areaXMax)),
                y_min=float(g.value(area, CP.areaYMin)),
                y_max=float(g.value(area, CP.areaYMax)),
                cells_x=int(g.value(grid, CP.numCellW)),
                cells_y=int(g.value(grid, CP.numCellH)),
                min_per_cell=int(g.value(req, CP.minEpisodesPerCell)),
            )
        )
    if not grids:
        sys.exit(f"No object position requirements found in {spec_path}")
    return grids


def episode_start_positions(dataset: str, object_names: list[str]) -> pd.DataFrame:
    """One row per episode: the (x, y) of every object at the first recorded frame."""
    columns = ["episode_index", "frame_index"] + [f"object_position.{n}" for n in object_names]
    files = sorted(glob.glob(os.path.join(dataset, "data", "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"No parquet files under {dataset}/data")
    df = pd.concat(pd.read_parquet(f, columns=columns) for f in files)
    first = df.sort_values("frame_index").groupby("episode_index").head(1)
    rows = {"episode_index": first["episode_index"].to_numpy()}
    for n in object_names:
        pos = np.stack(first[f"object_position.{n}"].to_numpy())
        rows[f"{n}_x"], rows[f"{n}_y"] = pos[:, 0], pos[:, 1]
    return pd.DataFrame(rows)


def failed_rollout_counts(rollout_logs: list[str], grids: list[ObjectGrid]) -> dict[tuple[str, int, int], int]:
    """Count failed rollout runs per (object, i, j) cell, from rollout .jsonl logs."""
    counts: dict[tuple[str, int, int], int] = {}
    for path in rollout_logs:
        for line in open(path):
            rec = json.loads(line)
            if rec.get("type") != "episode" or rec.get("status") != "failed":
                continue
            for grid in grids:
                pos = rec.get("factors", {}).get("object_position", {}).get(grid.name)
                cell = grid.cell_of(pos[0], pos[1]) if pos else None
                if cell:
                    key = (grid.name, *cell)
                    counts[key] = counts.get(key, 0) + 1
    return counts


def find_gaps(dataset: str, grids: list[ObjectGrid], failed: dict[tuple[str, int, int], int]) -> list[GapCell]:
    """Cells below the spec minimum, most failed rollouts first, then largest deficit."""
    starts = episode_start_positions(dataset, [g.name for g in grids])
    gaps = []
    for grid in grids:
        counts = np.zeros((grid.cells_x, grid.cells_y), dtype=int)
        for x, y in zip(starts[f"{grid.name}_x"], starts[f"{grid.name}_y"]):
            cell = grid.cell_of(x, y)
            if cell:
                counts[cell] += 1
        for i in range(grid.cells_x):
            for j in range(grid.cells_y):
                if counts[i, j] < grid.min_per_cell:
                    gaps.append(GapCell(grid, i, j, int(counts[i, j]), failed.get((grid.name, i, j), 0)))
    return sorted(gaps, key=lambda c: (-c.failed_rollouts, -c.need))


def dataset_episode_count(dataset: str) -> int:
    with open(os.path.join(dataset, "meta", "info.json")) as f:
        return int(json.load(f)["total_episodes"])


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
def planned_attempts(need: int, success_rate: float, num_envs: int) -> int:
    """Attempts for `need` successes at `success_rate`, rounded up to whole rounds of num_envs."""
    attempts = math.ceil(need / max(success_rate, 0.05))
    return math.ceil(attempts / num_envs) * num_envs


# Spawn area = cell shrunk by this much on every side, so a cup that settles a
# little after spawning still starts inside the cell it was recorded for.
CELL_MARGIN_M = 0.002

# generate.py catches errors inside its episode loop, prints this line and still
# exits with code 0, so the log has to be checked as well as the exit code.
GENERATE_ERROR_MARKER = "[ERROR] An error occurred"


def recording_in_progress(repo_id: str) -> bool:
    """True if another generate.py process is writing this dataset (its parquet is not finalized yet)."""
    result = subprocess.run(["pgrep", "-af", "generate.py"], capture_output=True, text=True)
    return any(repo_id in line for line in result.stdout.splitlines())


def record_in_cell(gap: GapCell, repo_id: str, attempts: int, num_envs: int, log_path: str, extra_args: list[str]) -> int:
    """Run generate.py --resume with the gap's cup restricted to the cell. Returns the exit code."""
    dataset = os.path.join(REPO_ROOT, "datasets", repo_id)
    existing = dataset_episode_count(dataset)
    (x0, x1), (y0, y1) = gap.grid.cell_bounds(gap.i, gap.j)
    x0, x1, y0, y1 = x0 + CELL_MARGIN_M, x1 - CELL_MARGIN_M, y0 + CELL_MARGIN_M, y1 - CELL_MARGIN_M
    env = dict(os.environ)
    env[SPAWN_AREAS_ENV_VAR] = json.dumps({gap.grid.name: {"x": [x0, x1], "y": [y0, y1]}})
    env["TMPDIR"] = env.get("TMPDIR") or os.path.expanduser("~/tmp")  # /tmp/isaaclab may belong to another user
    env.update(ACCEPT_EULA="Y", OMNI_KIT_ACCEPT_EULA="YES", PRIVACY_CONSENT="Y", HF_LEROBOT_HOME=os.path.join(REPO_ROOT, "datasets"))
    cmd = [
        os.path.join(REPO_ROOT, ".venv-sim", "bin", "python"), "-u", "scripts/datagen/generate.py",
        "--task", TASK_ID,
        "--num_demos", str(existing + attempts),  # --resume counts the existing episodes toward num_demos
        "--num_envs", str(num_envs),
        "--device", "cuda", "--enable_cameras", "--headless",
        "--record", "--use_lerobot_recorder", "--resume",
        "--lerobot_dataset_repo_id", repo_id,
        *extra_args,  # e.g. the DART flags, so gap-filled episodes match the rest of the dataset
    ]
    print(f"  recording {attempts} attempts -> log {log_path}", flush=True)
    with open(log_path, "w") as log:
        return subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="datasets/<org>/<name> (must already exist)")
    p.add_argument("--spec", required=True, help="Object Poses spec, e.g. my_specs/object_pose.ttl")
    p.add_argument("--rollout-log", nargs="*", default=[], help="rollout .jsonl logs; cells with failed runs go first")
    p.add_argument("--success-rate", type=float, default=0.4, help="expected state-machine success rate in a gap cell")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--max-passes", type=int, default=3, help="re-check coverage and record again at most this often")
    p.add_argument("--dry-run", action="store_true", help="only print the gaps and the planned recordings")
    p.add_argument(
        "--generate-args", default="",
        help='extra generate.py flags used for the rest of the dataset, e.g. "--dart_noise_std 0.01"; '
        "pass them here so gap-filled episodes are recorded the same way",
    )
    a = p.parse_args()

    # Resolve against the repository, not the current directory: generate.py always
    # writes to REPO_ROOT/datasets/<repo_id>, so the counted dataset must be that one.
    dataset = os.path.abspath(a.dataset)
    repo_id = os.path.relpath(dataset, os.path.join(REPO_ROOT, "datasets"))
    if repo_id.startswith("..") or not os.path.exists(os.path.join(dataset, "meta", "info.json")):
        sys.exit(f"{a.dataset} is not an existing dataset under {REPO_ROOT}/datasets")
    if recording_in_progress(repo_id):
        sys.exit(f"generate.py is still recording {repo_id}; wait until it finishes (its data is not finalized).")
    extra_args = a.generate_args.split()
    grids = read_object_grids(a.spec)
    failed = failed_rollout_counts(a.rollout_log, grids)
    log_dir = os.path.join(REPO_ROOT, "outputs", "logs")
    os.makedirs(log_dir, exist_ok=True)

    for n_pass in range(1, a.max_passes + 1):
        gaps = find_gaps(dataset, grids, failed)
        print(f"\n=== pass {n_pass}: {dataset_episode_count(dataset)} episodes, {len(gaps)} gap cell(s) ===")
        for gap in gaps:
            print("  " + gap.describe())
        if not gaps:
            print("Every cell meets the spec minimum.")
            return
        if a.dry_run:
            for gap in gaps:
                print(f"  would record {planned_attempts(gap.need, a.success_rate, a.num_envs)} attempts for {gap.grid.name} ({gap.i},{gap.j})")
            return
        if n_pass == 1:
            # Kept outside datasets/ so tools that list that folder do not see the backup as a dataset.
            backup = os.path.join(REPO_ROOT, "outputs", "dataset_backups", f"{os.path.basename(dataset)}.bak_{time.strftime('%Y%m%d_%H%M%S')}")
            shutil.copytree(dataset, backup)
            print(f"Backed up dataset to {backup}")
        for gap in gaps:
            print(gap.describe())
            log = os.path.join(log_dir, f"fill_gap_{os.path.basename(dataset)}_{gap.grid.name}_{gap.i}{gap.j}_{time.strftime('%H%M%S')}.log")
            before = dataset_episode_count(dataset)
            code = record_in_cell(gap, repo_id, planned_attempts(gap.need, a.success_rate, a.num_envs), a.num_envs, log, extra_args)
            with open(log) as f:
                crashed = GENERATE_ERROR_MARKER in f.read()
            if code != 0 or crashed:
                sys.exit(f"generate.py failed (exit code {code}, error in log: {crashed}); see {log}. Backup: {backup}")
            added = dataset_episode_count(dataset) - before
            print(f"  added {added} episode(s)", flush=True)
            if added == 0:
                print("  WARNING: no successful episode in this cell; the state machine may not reach it.", flush=True)

    remaining = find_gaps(dataset, grids, failed)
    print(f"\nStopped after {a.max_passes} passes; {len(remaining)} gap cell(s) remain:")
    for gap in remaining:
        print("  " + gap.describe())


if __name__ == "__main__":
    main()
