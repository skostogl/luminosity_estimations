"""Regenerate the golden results in tests/golden/.

Only do this when a change is meant to change the results (e.g. a bug fix). Record in the commit message which
quantities moved and by how much, and commit the new golden files together with the change.

    python tests/make_golden.py            # all cases
    python tests/make_golden.py config_2041
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill_runner import GOLDEN_CASES, GOLDEN_DIR, GOLDEN_STEPS, run_fill  # noqa: E402

if __name__ == "__main__":
    names = sys.argv[1:] or list(GOLDEN_CASES)
    GOLDEN_DIR.mkdir(exist_ok=True)
    for name in names:
        results = run_fill(GOLDEN_CASES[name], GOLDEN_STEPS)
        results.to_parquet(GOLDEN_DIR / f"{name}.parquet")
        print(f"{name}: {len(results)} steps, {results.shape[1]} columns -> {GOLDEN_DIR / (name + '.parquet')}")
