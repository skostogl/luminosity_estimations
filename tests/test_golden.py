"""Regression tests on whole fills. Slow (a few minutes): run with RUN_SLOW=1.

- Golden: 4 configs x 20 steps must reproduce tests/golden/*.parquet exactly, in every column except the
  wall-clock "time". These results include today's known bugs on purpose; see tests/make_golden.py for when and
  how to regenerate them.
- Smoke: every config in the repository must still load and run 2 steps.
"""
import os
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill_runner import (GOLDEN_CASES, GOLDEN_DIR, GOLDEN_STEPS, comparable, differing_columns,  # noqa: E402
                         repository_configs, run_fill)

SLOW = os.environ.get("RUN_SLOW") == "1"


@unittest.skipUnless(SLOW, "slow: set RUN_SLOW=1")
class GoldenFillTest(unittest.TestCase):

    def test_golden_results(self):
        for name, config in GOLDEN_CASES.items():
            with self.subTest(name):
                golden = pd.read_parquet(GOLDEN_DIR / f"{name}.parquet")
                result = run_fill(config, GOLDEN_STEPS)
                self.assertEqual(differing_columns(result, golden), [], f"{name}: columns that differ")
                pd.testing.assert_frame_equal(comparable(result), comparable(golden), check_exact=True)


@unittest.skipUnless(SLOW, "slow: set RUN_SLOW=1")
class EveryConfigRunsTest(unittest.TestCase):

    def test_every_config_runs_two_steps(self):
        configs = repository_configs()
        self.assertGreater(len(configs), 0)
        for config in configs:
            with self.subTest(config.name):
                result = run_fill(config, 2)
                self.assertEqual(len(result), 2)


class GoldenFilesTest(unittest.TestCase):

    def test_golden_files_exist(self):
        for name in GOLDEN_CASES:
            with self.subTest(name):
                golden = pd.read_parquet(GOLDEN_DIR / f"{name}.parquet")
                self.assertEqual(len(golden), GOLDEN_STEPS)


if __name__ == "__main__":
    unittest.main()
