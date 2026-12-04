import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from .protocol import MODELS


def main():
    parser = argparse.ArgumentParser(prog="wrong-turn")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mechanism", add_help=False)
    data = commands.add_parser("data")
    data.add_argument("--model", required=True)
    data.add_argument("--role", required=True)
    data.add_argument("--path", required=True, type=Path)
    data.add_argument("--checksum", action="store_true")
    correct = commands.add_parser("correct")
    correct.add_argument("--model", choices=MODELS, required=True)
    correct.add_argument("--model-path", type=Path)
    correct.add_argument("--questions", type=Path)
    correct.add_argument("--training-data", type=Path)
    correct.add_argument("--output", required=True, type=Path)
    correct.add_argument("--methods", default="original,entropy_only,route")
    correct.add_argument("--gpus", required=True)
    correct.add_argument("--reserve-gib", type=float, default=6)
    correct.add_argument("--batch-size", type=int, choices=(1, 2, 3), default=1)
    correct.add_argument("--summary-only", action="store_true")
    plot = commands.add_parser("plot")
    plot.add_argument("--input", required=True, type=Path)
    plot.add_argument("--output", required=True, type=Path)
    args, extra = parser.parse_known_args()
    if args.command == "mechanism":
        script = Path(__file__).resolve().parents[2] / "scripts/mechanism.py"
        sys.argv = [str(script)] + extra
        runpy.run_path(str(script), run_name="__main__")
        return
    if extra:
        parser.error("Unknown arguments: " + " ".join(extra))
    if args.command == "data":
        from .catalog import register

        print(json.dumps(register(args.model, args.role, args.path, args.checksum), indent=2))
    elif args.command == "correct":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        from .catalog import resolve

        args.model_path = args.model_path or resolve(args.model, "model")
        args.questions = args.questions or resolve(args.model, "test")
        if set(args.methods.split(",")) - {"original", "entropy_only", "route"}:
            args.training_data = args.training_data or resolve(args.model, "training")
        from .correction import run

        run(args)
    elif args.command == "plot":
        from .plots import correction

        correction(args.input, args.output)


if __name__ == "__main__":
    main()
