import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from .protocol import MODELS
from .baselines.methods import TRAINED_METHODS, resolve_methods


def main():
    parser = argparse.ArgumentParser(prog="wrong-turn")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mechanism", add_help=False)
    correct = commands.add_parser("correct", add_help=False)
    correct.add_argument("--model", choices=MODELS, required=True)
    correct.add_argument("--model-path", type=Path, required=True)
    correct.add_argument("--questions", type=Path, required=True)
    correct.add_argument("--training-data", type=Path)
    correct.add_argument("--output", required=True, type=Path)
    correct.add_argument("--methods", default="original,entropy_only,route")
    correct.add_argument("--gpus", default="0")
    correct.add_argument("--reserve-gib", type=float, default=6)
    correct.add_argument("--batch-size", type=int, choices=(1, 2, 3), default=1)
    correct.add_argument("--summary-only", action="store_true")
    plot = commands.add_parser("plot")
    plot.add_argument("--input", required=True, type=Path)
    plot.add_argument("--output", required=True, type=Path)
    args, extra = parser.parse_known_args()
    if args.command == "mechanism":
        script = Path(__file__).resolve().parents[1] / "mechanism.py"
        sys.argv = [str(script)] + extra
        runpy.run_path(str(script), run_name="__main__")
        return
    if extra:
        parser.error("Unknown arguments: " + " ".join(extra))
    if args.command == "correct":
        try:
            args.methods = resolve_methods(args.methods)
        except ValueError as error:
            parser.error(str(error))
        if TRAINED_METHODS.intersection(args.methods) and args.training_data is None:
            parser.error(
                "The selected methods need --training-data with 4000 training and 1000 validation trajectories"
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        from .correction import run

        run(args)
    elif args.command == "plot":
        from .plots import correction

        correction(args.input, args.output)


if __name__ == "__main__":
    main()
