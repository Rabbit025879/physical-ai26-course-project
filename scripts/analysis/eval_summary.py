"""Summarize eval rollouts: success rates with confidence intervals, success by cup cell,
failure types, and paired comparisons between runs.

Inputs are the per-episode logs written by scripts/rollout.py / rollout_save_frames.py
(outputs/rollout/<timestamp>.jsonl), each given a short label:

  --run r1=outputs/rollout/20261217-102233.jsonl \\
  --run improve2=outputs/rollout/20261217-143712.jsonl:outputs/rollout_frames/improve2/outcomes.jsonl

The optional second path (after ':') is the outcomes.jsonl from
rollout_save_frames.py --save_frames_dir; with it, failures are broken down by type.

Output (stdout, Markdown; --out also writes it to a file):
  1. one row per run: checkpoint, seed, successes / episodes, 95% Wilson interval
  2. per run, success / episodes in each cell of the spec grid of each cup
  3. failure types per run (when outcomes are given)
  4. every pair of runs evaluated on the same episodes (same seed and cup positions):
     both / only A / only B / neither, and the exact McNemar p-value. Same-seed runs see
     identical scenes, so comparing episode by episode removes scene difficulty from the
     comparison and needs fewer episodes than comparing two success rates.

Usage (general environment, repository root):
  .venv/bin/python scripts/analysis/eval_summary.py --spec my_specs/object_pose.ttl \\
      --run r1=... --run improve2=... --out docs/experiments/eval_summary.md
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datagen"))
from fill_coverage_gaps import read_object_grids  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (only A) and c (only B)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_run(spec: str) -> dict:
    label, _, paths = spec.partition("=")
    log, _, outcomes = paths.partition(":")
    header, episodes = {}, {}
    for line in open(log):
        rec = json.loads(line)
        if rec.get("type") == "header":
            header = rec
        elif rec.get("type") == "episode":
            episodes[rec["episode"]] = rec
    out = {}
    if outcomes:
        for line in open(outcomes):
            rec = json.loads(line)
            out[rec["episode"]] = rec
    return {"label": label, "log": log, "header": header, "episodes": episodes, "outcomes": out}


def scene_key(rec: dict) -> tuple:
    """Rounded cup positions: two runs are paired only if every episode has the same scene."""
    pos = rec.get("factors", {}).get("object_position", {})
    return tuple(round(v, 3) for name in sorted(pos) for v in pos[name][:2])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="LABEL=ROLLOUT_JSONL[:OUTCOMES_JSONL]")
    p.add_argument("--spec", help="object pose spec (.ttl) for the per-cell table")
    p.add_argument("--out", help="also write the Markdown to this file")
    a = p.parse_args()

    runs = [load_run(r) for r in a.run]
    lines = ["# Eval summary", "", "| run | checkpoint | seed | success | 95% CI |", "|---|---|---|---|---|"]
    for r in runs:
        eps = r["episodes"].values()
        k, n = sum(e["status"] == "succeeded" for e in eps), len(r["episodes"])
        lo, hi = wilson(k, n)
        ckpt = r["header"].get("checkpoint", "?").replace("outputs/train/", "").replace("/pretrained_model", "")
        lines.append(f"| {r['label']} | `{ckpt}` | {r['header'].get('seed')} | {k}/{n} ({k / max(n, 1):.0%}) | {lo:.0%}-{hi:.0%} |")
    lines.append("")

    if a.spec:
        grids = read_object_grids(a.spec)
        lines += ["## Success by cell (successes/episodes; i along x, j along y; '.' = no episode)", ""]
        for r in runs:
            for g in grids:
                cells: dict[tuple[int, int], list[int]] = {}
                for e in r["episodes"].values():
                    pos = e.get("factors", {}).get("object_position", {}).get(g.name)
                    cell = g.cell_of(pos[0], pos[1]) if pos else None
                    if cell:
                        tally = cells.setdefault(cell, [0, 0])
                        tally[0] += e["status"] == "succeeded"
                        tally[1] += 1
                header = "| j \\ i | " + " | ".join(str(i) for i in range(g.cells_x)) + " |"
                lines += [f"**{r['label']}, {g.name}**", "", header, "|" + "---|" * (g.cells_x + 1)]
                for j in reversed(range(g.cells_y)):
                    row = [f"{cells[(i, j)][0]}/{cells[(i, j)][1]}" if (i, j) in cells else "." for i in range(g.cells_x)]
                    lines.append(f"| {j} | " + " | ".join(row) + " |")
                lines.append("")

    with_outcomes = [r for r in runs if r["outcomes"]]
    if with_outcomes:
        kinds = ["never_lifted", "dropped", "off_centre_on_pink", "held_at_timeout"]
        lines += ["## Failure types", "", "| run | failures | " + " | ".join(kinds) + " | knocked pink |",
                  "|---|---|" + "---|" * (len(kinds) + 1)]
        for r in with_outcomes:
            fails = [o for o in r["outcomes"].values() if o["outcome"] != "succeeded"]
            counts = [sum(o["outcome"] == k for o in fails) for k in kinds]
            knocked = sum(o["knocked_pink"] for o in fails)
            lines.append(f"| {r['label']} | {len(fails)} | " + " | ".join(map(str, counts)) + f" | {knocked} |")
        lines.append("")

    pairs = []
    for ra, rb in itertools.combinations(runs, 2):
        common = sorted(set(ra["episodes"]) & set(rb["episodes"]))
        if not common or any(scene_key(ra["episodes"][e]) != scene_key(rb["episodes"][e]) for e in common):
            continue
        sa = [ra["episodes"][e]["status"] == "succeeded" for e in common]
        sb = [rb["episodes"][e]["status"] == "succeeded" for e in common]
        both = sum(x and y for x, y in zip(sa, sb))
        only_a = sum(x and not y for x, y in zip(sa, sb))
        only_b = sum(y and not x for x, y in zip(sa, sb))
        pairs.append(f"| {ra['label']} vs {rb['label']} | {len(common)} | {both} | {only_a} | {only_b} | "
                     f"{len(common) - both - only_a - only_b} | {mcnemar_exact(only_a, only_b):.3f} |")
    if pairs:
        lines += ["## Paired comparisons (same episodes)", "",
                  "| pair | episodes | both succeed | only first | only second | neither | McNemar p |",
                  "|---|---|---|---|---|---|---|", *pairs, "",
                  "p < 0.05: the difference is unlikely to be chance. Only discordant episodes count.", ""]

    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
