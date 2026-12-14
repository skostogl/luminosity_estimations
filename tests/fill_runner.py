"""Runs short fills for the regression tests: the golden comparison and the smoke test of every config."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_STEPS = 20  # 100 min of beam: covers the cryo step and the crab ramp

# name -> config; compared number by number against tests/golden/<name>.parquet
GOLDEN_CASES = {
    # production case: crab cavities, LHCb, cryo step + crab ramp, measured vertical emittance
    "config_2041": REPO / "config_2041.yaml",
    # no crab cavities, cryo step without the crab ramp, beta_min 0.3, lower intensity
    "config_2030": REPO / "config_2030.yaml",
    # B1-only crabbing (cc_b2_fraction: 0)
    "config_2041_nocc": REPO / "config_2041_nocc.yaml",
    # flat optics (betaratio 3.3333)
    "config_2041_flat": REPO / "tests" / "configs" / "config_2041_flat.yaml",
}

# wall-clock time at which the fill was started: always differs between runs
VOLATILE_COLUMNS = ["time"]


def repository_configs():
    """Every config in the repository; all must keep loading and running."""
    return sorted(REPO.glob("config*.yaml"))


def with_steps(config, steps, folder):
    """Copy of the config with simulation_parameters.time_periods set to steps (other lines unchanged)."""
    lines = Path(config).read_text().splitlines()
    found = [i for i, line in enumerate(lines) if line.strip().startswith("time_periods:")]
    if len(found) != 1:
        raise ValueError(f"{config}: expected one time_periods line, found {len(found)}")
    lines[found[0]] = f"  time_periods: {steps}"
    out = Path(folder) / Path(config).name
    out.write_text("\n".join(lines) + "\n")
    return out


def run_fill(config, steps, env=None):
    """Run example_hllhc.py on the config for the given number of steps; return results.parquet as a DataFrame."""
    with tempfile.TemporaryDirectory() as tmp:
        short = with_steps(config, steps, tmp)
        out_dir = Path(tmp) / "out"
        run_env = dict(os.environ, MPLBACKEND="Agg", **(env or {}))
        proc = subprocess.run([sys.executable, "example_hllhc.py", str(short), "--output-dir", str(out_dir)],
                              cwd=REPO, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{config} failed:\n{proc.stdout[-3000:]}")
        return pd.read_parquet(out_dir / "results.parquet")


def comparable(df):
    return df.drop(columns=[c for c in VOLATILE_COLUMNS if c in df.columns])


def differing_columns(result, golden):
    """Columns whose values are not exactly equal (and columns present in only one of the two)."""
    result, golden = comparable(result), comparable(golden)
    only = sorted(set(result.columns) ^ set(golden.columns))
    common = [c for c in golden.columns if c in result.columns]
    return only + [c for c in common if not result[c].equals(golden[c])]
