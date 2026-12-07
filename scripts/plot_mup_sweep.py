"""Plot final validation loss vs learning rate, one curve per width, SP next to muP.

    python scripts/plot_mup_sweep.py --entity <wandb-entity> --out assets/mup_sweep.png

Reads the runs of the W&B group written by scripts/mup_sweep.py (needs matplotlib).
"""

import argparse
import math
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import wandb

NAME = re.compile(r"(?P<param>sp|mup)-w(?P<width>\d+)-lr(?P<lr>[\d.e+-]+)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="maevit")
    parser.add_argument("--group", default="mup-sweep")
    parser.add_argument("--metric", default="val/loss")
    parser.add_argument("--out", default="mup_sweep.png")
    args = parser.parse_args()

    curves: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for run in wandb.Api().runs(f"{args.entity}/{args.project}", filters={"group": args.group}):
        match, loss = NAME.fullmatch(run.name), run.summary.get(args.metric)
        if match and loss is not None and math.isfinite(loss):
            curves[match["param"]][int(match["width"])].append((float(match["lr"]), loss))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (param, title) in zip(axes, [("sp", "Standard parametrization"), ("mup", "muP")], strict=True):
        for width, points in sorted(curves[param].items()):
            lrs, losses = zip(*sorted(points), strict=True)
            ax.plot(lrs, losses, marker="o", label=f"width {width}")
        ax.set(xscale="log", xlabel="base learning rate", title=title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"final {args.metric}")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
