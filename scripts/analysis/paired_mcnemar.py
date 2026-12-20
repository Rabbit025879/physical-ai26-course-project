"""Paired comparison of two policies over one or more eval seeds, pooled: exact McNemar test.

Why: an eval seed fixes the scene of every episode (cup positions and lighting depend only on
the seed and the episode index), so two policies run on the same seed see identical scenes.
Comparing them episode by episode removes scene difficulty from the comparison. Only the
discordant episodes carry information: b = A succeeds and B fails, c = B succeeds and A fails.
Under "A and B are equally good" each discordant episode is a fair coin, so the two-sided
p-value is the exact binomial tail of min(b, c) in b + c trials (McNemar 1947).

Pooling across seeds adds the discordant counts. This is valid because the null hypothesis
gives each discordant episode probability 1/2 whatever its seed.

Each --pair is checked before it is counted (and no seed or log may appear in two pairs): both logs must come from the same eval file
(eval_sha256), the same seed and the same episode indices, and every episode must have the
same cup positions and lighting. A mismatch stops the script instead of producing a p-value.

Usage (repository root, any Python 3.9+; no third-party packages):
  python3 scripts/analysis/paired_mcnemar.py --labels s2000 s1000 \\
      --pair outputs/rollout/20261220-051848.jsonl outputs/rollout/20261218-172424.jsonl \\
      --pair outputs/rollout/20261220-091826.jsonl outputs/rollout/20261220-052204.jsonl

Pair A is always the first log of each --pair. Output: one row per pair, then the pooled row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (only A) and c (only B).

    Same formula as scripts/analysis/eval_summary.py; kept here so this script has no imports.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(path: str) -> tuple[dict, dict]:
    header, episodes = {}, {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                sys.exit(f"{path}:{n}: not JSON; is this a rollout log (outputs/rollout/*.jsonl)?")
            if rec.get("type") == "header":
                header = rec
            elif rec.get("type") == "episode":
                if rec["episode"] in episodes:
                    sys.exit(f"{path}: episode {rec['episode']} appears twice")
                if not rec.get("factors", {}).get("object_position"):
                    sys.exit(f"{path}: episode {rec['episode']} has no cup positions; cannot check pairing")
                episodes[rec["episode"]] = rec
    if not header or not episodes:
        sys.exit(f"{path}: no header or no episodes; is this a rollout log (outputs/rollout/*.jsonl)?")
    return header, episodes


def scene(rec: dict) -> tuple:
    """Cup positions (x, y, rounded to 1 mm) and light parameters of one episode."""
    f = rec.get("factors", {})
    pos = f.get("object_position", {})
    light = f.get("lighting", {})
    return (tuple(round(v, 3) for k in sorted(pos) for v in pos[k][:2]),
            tuple(round(v, 1) for k in sorted(light) for v in light[k]))


def compare(path_a: str, path_b: str) -> dict:
    ha, ea = load(path_a)
    hb, eb = load(path_b)
    for key in ("seed", "eval_sha256", "task"):
        if ha.get(key) is None or hb.get(key) is None:
            sys.exit(f"header has no {key}; cannot check pairing\n  {path_a}\n  {path_b}")
        if ha.get(key) != hb.get(key):
            sys.exit(f"not paired: {key} differs ({ha.get(key)} vs {hb.get(key)})\n  {path_a}\n  {path_b}")
    if ha.get("perturbation") != hb.get("perturbation"):  # perturbation test settings (absent = none)
        sys.exit(f"not paired: perturbation settings differ\n  {path_a}\n  {path_b}")
    if set(ea) != set(eb):
        sys.exit(f"not paired: different episode indices ({len(ea)} vs {len(eb)})\n  {path_a}\n  {path_b}")
    for i in ea:
        if scene(ea[i]) != scene(eb[i]):
            sys.exit(f"not paired: episode {i} has a different scene\n  {path_a}\n  {path_b}")
    sa = {i: ea[i]["status"] == "succeeded" for i in ea}
    sb = {i: eb[i]["status"] == "succeeded" for i in eb}
    return {
        "seed": ha["seed"], "n": len(ea),
        "a": sum(sa.values()), "b_total": sum(sb.values()),
        "only_a": sum(sa[i] and not sb[i] for i in ea),
        "only_b": sum(sb[i] and not sa[i] for i in ea),
        "ckpt_a": ha.get("checkpoint", "?"), "ckpt_b": hb.get("checkpoint", "?"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("LOG_A", "LOG_B"),
                   help="two rollout logs of the same seed; repeat for more seeds")
    p.add_argument("--labels", nargs=2, default=["A", "B"], metavar=("A", "B"))
    a = p.parse_args()
    la, lb = a.labels

    # Each scene may be counted once: the same log twice, or two pairs on the same seed (e.g. a
    # run and its rerun), would count the same episodes twice and overstate significance.
    for side in (0, 1):
        logs = [os.path.realpath(pr[side]) for pr in a.pair]
        if len(set(logs)) != len(logs):
            sys.exit("the same log appears in more than one --pair; each scene may be counted once")
    rows = [compare(x, y) for x, y in a.pair]
    seeds = [r["seed"] for r in rows]
    if len(set(seeds)) != len(seeds):
        sys.exit(f"two --pair arguments use the same seed ({seeds}); each scene may be counted once")
    print(f"| seed | episodes | {la} | {lb} | only {la} | only {lb} | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | {r['n']} | {r['a']} | {r['b_total']} | {r['only_a']} | {r['only_b']} | "
              f"{mcnemar_exact(r['only_a'], r['only_b']):.4f} |")
    if len(rows) > 1:
        n = sum(r["n"] for r in rows)
        oa = sum(r["only_a"] for r in rows)
        ob = sum(r["only_b"] for r in rows)
        print(f"| pooled | {n} | {sum(r['a'] for r in rows)} | {sum(r['b_total'] for r in rows)} | "
              f"{oa} | {ob} | {mcnemar_exact(oa, ob):.4f} |")
    print()
    print(f"{la}: " + ", ".join(sorted({r['ckpt_a'] for r in rows})))
    print(f"{lb}: " + ", ".join(sorted({r['ckpt_b'] for r in rows})))


if __name__ == "__main__":
    main()
