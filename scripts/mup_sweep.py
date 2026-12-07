"""SP vs muP: sweep learning rate x width for a short MAE pre-training, log every run to W&B.

Expected result: with SP the best learning rate moves as width grows; with muP it stays put,
so a learning rate tuned on the narrow model transfers to the wide one.

    python scripts/mup_sweep.py                          # full grid (2 x 3 x 8 = 48 runs)
    python scripts/mup_sweep.py --widths 128 256 --dry-run
    python scripts/mup_sweep.py -- --data.init_args.root /kaggle/working/data   # extra CLI args

Widths grow by adding heads of fixed size (64 in the encoder, 32 in the decoder);
the decoder is kept at half the encoder width so every hidden dim scales together.
"""

import argparse
import subprocess
import sys
from pathlib import Path

CONFIG = Path(__file__).parents[1] / "configs" / "stl10" / "mup" / "width_sweep.yaml"
PARAMETRIZATIONS = {"sp": "maevit.methods.StandardParametrization", "mup": "maevit.methods.MuP"}


def run_args(parametrization: str, width: int, base_lr: float) -> list[str]:
    name = f"{parametrization}-w{width}-lr{base_lr:.1e}"
    return [
        "fit",
        "-c", str(CONFIG),
        "--model.init_args.parametrization", PARAMETRIZATIONS[parametrization],
        "--model.init_args.encoder.init_args.embed_dim", str(width),
        "--model.init_args.encoder.init_args.num_heads", str(width // 64),
        "--model.init_args.decoder_dim", str(width // 2),
        "--model.init_args.decoder_heads", str(width // 64),
        "--model.init_args.optim.base_lr", str(base_lr),
        "--trainer.default_root_dir", f"runs/stl10/mup/{name}",
        "--trainer.logger.init_args.name", name,
        "--trainer.logger.init_args.tags", f"[{parametrization}, w{width}]",
        "--trainer.enable_checkpointing", "false",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parametrizations", nargs="+", default=list(PARAMETRIZATIONS), choices=PARAMETRIZATIONS)
    parser.add_argument("--widths", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--lrs", nargs="+", type=float, default=[2.0**-k for k in range(6, 14)])
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]

    for parametrization in args.parametrizations:
        for width in args.widths:
            for base_lr in args.lrs:
                command = [sys.executable, "-m", "maevit.cli", *run_args(parametrization, width, base_lr), *extra]
                print(" ".join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, check=False)


if __name__ == "__main__":
    main()
