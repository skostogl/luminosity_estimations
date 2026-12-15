"""Command line: `lumimodel run config_2041.yaml [--output-dir DIR]` (same as python example_hllhc.py ...)."""
import argparse
import shutil
import sys
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="lumimodel", description="LHC / HL-LHC luminosity evolution model.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Simulate one fill from a YAML configuration.")
    add_run_arguments(run)
    return parser.parse_args(argv)


def add_run_arguments(parser):
    parser.add_argument("config", type=Path, help="YAML configuration file, for example config_2041.yaml")
    parser.add_argument("--output-dir", type=Path,
                        help="Output folder (default: outputs/<config filename without extension>)")
    parser.add_argument("--workers", type=int,
                        help="Processes for the per-bunch luminosity integrals (default: filling_scheme.workers, or 1)")


def run(config, output_dir=None, workers=None):
    """Run the fill and write results.parquet and the plots; returns (model, results)."""
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")  # plots are only saved to files
    from .outputs import save_outputs
    from .simulation import run_fill

    config_path = Path(config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    output_dir = (Path(output_dir).expanduser().resolve() if output_dir
                  else Path.cwd() / "outputs" / config_path.stem)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / config_path.name)

    model, results = run_fill(config_path, workers=workers)
    results = save_outputs(model, results, output_dir)
    return model, results


def main(argv=None):
    args = parse_args(argv)
    if args.command == "run":
        run(args.config, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
