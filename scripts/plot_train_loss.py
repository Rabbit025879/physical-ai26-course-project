"""Plot the training loss of a lerobot-train run from its console log.

lerobot-train prints one line per log_freq steps, for example
    step:33K smpl:1M ep:2K epch:9.08 loss:0.035
The step in that line is rounded (33K), so the exact step is rebuilt from the
line index and --log-freq, which must match the run's log_freq (default 200).

Writes <out>.csv (step, epoch, loss) and <out>.png (loss on a log axis).

Usage:
    python scripts/plot_train_loss.py <train.log> <out_prefix> --title "ACT, cup-stacking-r2-balanced"
"""

import argparse
import csv
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LINE = re.compile(r"step:\S+ smpl:\S+ ep:\S+ epch:([\d.]+) loss:([\d.e+-]+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", help="console log of lerobot-train")
    parser.add_argument("out", help="output prefix, writes <out>.csv and <out>.png")
    parser.add_argument("--log-freq", type=int, default=200, help="log_freq of the run (default 200)")
    parser.add_argument("--title", default="Training loss")
    args = parser.parse_args()

    text = open(args.log, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    rows = [
        ((i + 1) * args.log_freq, float(m[1]), float(m[2]))
        for i, m in enumerate(LINE.finditer(text))
    ]
    if not rows:
        raise SystemExit(f"no loss lines found in {args.log}")

    with open(args.out + ".csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step", "epoch", "loss"))
        writer.writerows(rows)

    steps, _, losses = zip(*rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, losses, lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (L1 + KL, log scale)")
    ax.set_title(args.title)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"{len(rows)} points, last step {steps[-1]}, loss first {losses[0]:.3f} min {min(losses):.4f} last {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
