"""Build a Markdown QC report with screenshots of good and problem episodes.

Takes the output of `scripts/qc_dataset.py --json`, picks example episodes for
every kind of issue (plus a few that passed, as a reference), makes a snapshot
sheet for each with `episode_snapshot_sheet.py`, and writes

  <out-dir>/report.md          issue counts, then a section per issue with the images
  <out-dir>/<dataset>_epNNNN.png

Optionally also lists eval rollouts: with --rollout-log (outputs/rollout/*.jsonl)
and --rollout-frames (the folder from `scripts/rollout_save_frames.py
--save_frames_dir`), failed eval episodes are listed with their cup start
positions and their frame sheets, so dataset problems and policy failures can be
read side by side.

Usage (general environment, from the repository root):
  .venv/bin/python scripts/qc_dataset.py datasets/physical-ai-g3/cup-stacking-r1-improve2 \\
      --json outputs/qc/cup-stacking-r1-improve2.json
  .venv/bin/python scripts/viz/qc_report.py datasets/physical-ai-g3/cup-stacking-r1-improve2 \\
      --qc-json outputs/qc/cup-stacking-r1-improve2.json --out-dir outputs/qc_report/r1-improve2 \\
      [--rollout-log outputs/rollout/<run>.jsonl --rollout-frames outputs/rollout_frames/<run>]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episode_snapshot_sheet import make_sheet  # noqa: E402

# What each qc_dataset.py issue name means, for the report.
ISSUE_MEANING = {
    "success": "final stack fails the graded check (xy within 2 cm, height difference 8-10 cm)",
    "lift": "blue cup never lifted",
    "push": "blue cup pushed more than 2 cm before it was lifted",
    "pink": "pink cup moved more than 1 cm",
    "grip": "gripper did not close and open exactly once",
    "jump": "large jump between consecutive joint targets",
    "length": "episode length far from the median",
    "nan": "NaN in actions or states",
    "rough": "jerky actions (roughness well above the dataset median)",
    "inconsistent": "actions differ from episodes with nearly the same cup start positions",
}


def issue_kind(issue: str) -> str:
    """'push(0.031)' -> 'push'."""
    return issue.split("(")[0]


def pick_examples(episodes: list[dict], per_kind: int, n_good: int, seed: int) -> dict[str, list[dict]]:
    """Example episodes per issue kind (most severe first where a number is available), plus random passes."""
    rng = random.Random(seed)
    by_kind: dict[str, list[dict]] = {}
    for e in episodes:
        for issue in e["issues"]:
            by_kind.setdefault(issue_kind(issue), []).append(e)
    severity = {"success": "final_dxy", "push": "push", "pink": "pink_move", "jump": "max_jump", "rough": "roughness"}
    picked = {}
    for kind, eps in by_kind.items():
        key = severity.get(kind)
        eps = sorted(eps, key=lambda e: -(e.get(key) or 0)) if key else eps
        picked[kind] = eps[:per_kind]
    good = [e for e in episodes if not e["issues"]]
    picked["passed"] = rng.sample(good, min(n_good, len(good)))
    return picked


def rollout_section(log_path: str, frames_dir: str | None, out_dir: str) -> list[str]:
    lines = [f"## Eval rollouts: `{log_path}`", ""]
    header, episodes = None, []
    for line in open(log_path):
        rec = json.loads(line)
        if rec.get("type") == "header":
            header = rec
        elif rec.get("type") == "episode":
            episodes.append(rec)
    if header:
        lines.append(f"checkpoint `{header.get('checkpoint')}`, seed {header.get('seed')}")
    ok = sum(e["status"] == "succeeded" for e in episodes)
    lines += [f"**{ok}/{len(episodes)} succeeded**", "", "| episode | status | blue start | pink start | light | frames |", "|---|---|---|---|---|---|"]
    for e in episodes:
        if e["status"] == "succeeded":
            continue
        pos = e.get("factors", {}).get("object_position", {})
        light = e.get("factors", {}).get("lighting", {}).get("rect_light", [])
        fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f})" if p else "-"  # noqa: E731
        img = ""
        if frames_dir:
            png = os.path.join(frames_dir, f"ep{e['episode']:04d}_{e['status']}.png")
            if os.path.exists(png):
                img = f"[sheet]({os.path.relpath(png, out_dir)})"
        light_txt = f"{light[0]:.0f} / {light[1]:.0f} K" if len(light) == 2 else "-"
        lines.append(f"| {e['episode']} | {e['status']} | {fmt(pos.get('blue_cup'))} | {fmt(pos.get('pink_cup'))} | {light_txt} | {img} |")
    if frames_dir:
        lines += ["", "Failed episodes:", ""]
        for e in episodes:
            png = os.path.join(frames_dir, f"ep{e['episode']:04d}_{e['status']}.png")
            if e["status"] != "succeeded" and os.path.exists(png):
                lines.append(f"![eval episode {e['episode']}]({os.path.relpath(png, out_dir)})")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="datasets/<org>/<name>")
    p.add_argument("--qc-json", required=True, help="output of qc_dataset.py --json")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--per-issue", type=int, default=3, help="example episodes per issue kind")
    p.add_argument("--passed", type=int, default=3, help="random passing episodes shown for reference")
    p.add_argument("--seed", type=int, default=0, help="seed for choosing the passing examples")
    p.add_argument("--rollout-log", help="optional outputs/rollout/*.jsonl to list eval failures")
    p.add_argument("--rollout-frames", help="optional folder from rollout_save_frames.py --save_frames_dir")
    a = p.parse_args()

    qc = json.load(open(a.qc_json))
    episodes = qc["episodes"]
    fps = json.load(open(os.path.join(a.dataset, "meta", "info.json")))["fps"]
    name = os.path.basename(os.path.normpath(a.dataset))
    os.makedirs(a.out_dir, exist_ok=True)

    examples = pick_examples(episodes, a.per_issue, a.passed, a.seed)
    counts = {k: sum(any(issue_kind(i) == k for i in e["issues"]) for e in episodes) for k in examples if k != "passed"}
    n_pass = sum(not e["issues"] for e in episodes)

    lines = [
        f"# QC report: `{name}`",
        "",
        f"QC file `{a.qc_json}`. **{n_pass}/{len(episodes)} episodes pass every check.** "
        "An episode can have several issues. Each image: key moments (start, grasp, lift, place, end) "
        "from the front (top) and wrist (bottom) cameras.",
        "",
        "| issue | episodes | meaning |",
        "|---|---|---|",
    ]
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {kind} | {n} | {ISSUE_MEANING.get(kind, '')} |")
    lines.append("")

    done: set[int] = set()
    for kind in ["passed"] + sorted(counts, key=lambda k: -counts[k]):
        title = "Passed (reference)" if kind == "passed" else f"Issue: {kind}"
        lines += [f"## {title}", ""]
        for e in examples[kind]:
            ep = e["episode"]
            png = f"{name}_ep{ep:04d}.png"
            if ep not in done:
                label = ", ".join(e["issues"]) or "QC passed"
                make_sheet(a.dataset, ep, fps, f"{name}  episode {ep}  {label}", os.path.join(a.out_dir, png))
                done.add(ep)
                print(f"sheet: episode {ep}", flush=True)
            lines += [f"**Episode {ep}**: {', '.join(e['issues']) or 'passed'}  ", f"![episode {ep}]({png})", ""]

    if a.rollout_log:
        lines += rollout_section(a.rollout_log, a.rollout_frames, a.out_dir)

    report = os.path.join(a.out_dir, "report.md")
    with open(report, "w") as f:
        f.write("\n".join(lines))
    print(report)


if __name__ == "__main__":
    main()
