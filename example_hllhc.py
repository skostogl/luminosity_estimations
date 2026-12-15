"""Run an HL-LHC luminosity estimate from a YAML configuration:

    python3 example_hllhc.py config_2041.yaml [--output-dir DIR] [--workers N]

The fill itself is lumimodel.run_fill (lumimodel/simulation.py); the outputs are written by
lumimodel.outputs.save_outputs. Same as `lumimodel run config_2041.yaml`.
"""
import argparse
from pathlib import Path

from lumimodel.cli import add_run_arguments, run


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run an HL-LHC luminosity estimate from a YAML configuration."
    )
    add_run_arguments(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = args.output_dir or Path(__file__).resolve().parent / "outputs" / args.config.stem
    run(args.config, output_dir, args.workers)
