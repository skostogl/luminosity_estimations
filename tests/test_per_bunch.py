"""Per-bunch inputs to the luminosity integrals: one value per bunch pair, each equal (bit for bit) to the value
for that pair alone, as computed in the averaged mode (1-element arrays)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_compiled_integrands import SCENARIOS, Z_POINTS, hllhc_kwargs  # noqa: E402

from lumimodel.luminosity import integrals  # noqa: E402

SPREAD = np.array([0.9, 1.0, 1.15])
PER_BUNCH = ["N1", "N2", "epsilon_x1", "epsilon_x2", "epsilon_y1", "epsilon_y2", "sigma_z1", "sigma_z2"]


def per_bunch_kwargs(kwargs, names=PER_BUNCH, spread=SPREAD):
    """kwargs with the given inputs as one value per pair (3 pairs, different values)."""
    out = dict(kwargs)
    for k, name in enumerate(names):
        out[name] = np.ravel(kwargs[name])[0] * np.roll(spread, k)
    return out


def pair(kwargs, i):
    """The inputs of pair i alone, as 1-element arrays."""
    return {name: (value[i:i + 1] if isinstance(value, np.ndarray) and value.size > 1 else value)
            for name, value in kwargs.items()}


class PerBunchLuminosityTest(unittest.TestCase):

    def test_each_pair_as_alone(self):
        for name, kwargs in SCENARIOS.items():
            with self.subTest(name):
                bunches = per_bunch_kwargs(kwargs)
                values = integrals.luminosity(**bunches)
                self.assertEqual(values.shape, (3,))
                for i in range(3):
                    np.testing.assert_array_equal(values[i:i + 1], integrals.luminosity(**pair(bunches, i)))
                self.assertEqual(len(set(values)), 3, "the pairs must differ")

    def test_single_bunch_unchanged(self):
        # 1-element arrays (the averaged mode) take the function as it was, with the same result shape
        kwargs = hllhc_kwargs()
        value = integrals.luminosity(**kwargs)
        unwrapped = integrals.luminosity.__wrapped__(**kwargs)
        np.testing.assert_array_equal(value, unwrapped)
        self.assertEqual(np.shape(value), np.shape(unwrapped))

    def test_one_per_bunch_input_is_enough(self):
        kwargs = per_bunch_kwargs(hllhc_kwargs(), names=["N1"])
        values = integrals.luminosity(**kwargs)
        self.assertEqual(values.shape, (3,))
        np.testing.assert_allclose(values / values[1], SPREAD / SPREAD[1], rtol=1e-12)  # L ~ N1

    def test_luminosity_z_and_u_per_bunch(self):
        bunches = per_bunch_kwargs(hllhc_kwargs())
        for z in Z_POINTS[:2]:
            values = integrals.luminosity_z(z, **bunches)
            for i in range(3):
                np.testing.assert_array_equal(values[i:i + 1], integrals.luminosity_z(z, **pair(bunches, i)))
        values = integrals.luminosity_u(1e-6, direction="x", **bunches)
        for i in range(3):
            np.testing.assert_array_equal(values[i:i + 1], integrals.luminosity_u(1e-6, direction="x",
                                                                                  **pair(bunches, i)))

    def test_rejects_inconsistent_inputs(self):
        kwargs = per_bunch_kwargs(hllhc_kwargs())
        kwargs["N2"] = np.full(4, 2.2e11)
        with self.assertRaises(ValueError):
            integrals.luminosity(**kwargs)
        kwargs = hllhc_kwargs()
        kwargs["N1"] = np.full((2, 2), 2.2e11)
        with self.assertRaises(ValueError):
            integrals.luminosity(**kwargs)


class ParallelPairsTest(unittest.TestCase):
    """set_workers(n): the pairs are integrated in n processes, with the same values as one after the other."""

    def tearDown(self):
        integrals.set_workers(1)

    def test_same_values_as_sequential(self):
        bunches = {name: per_bunch_kwargs(kwargs) for name, kwargs in SCENARIOS.items()}
        z = Z_POINTS[0]
        sequential = {name: (integrals.luminosity(**kw), integrals.luminosity_z(z, **kw))
                      for name, kw in bunches.items()}
        for workers in (2, 5):  # 5 workers for 3 pairs: one block per pair
            integrals.set_workers(workers)
            for name, kw in bunches.items():
                with self.subTest(name, workers=workers):
                    np.testing.assert_array_equal(integrals.luminosity(**kw), sequential[name][0])
                    np.testing.assert_array_equal(integrals.luminosity_z(z, **kw), sequential[name][1])

    def test_workers_follow_the_python_integrand_switch(self):
        from unittest import mock
        kwargs = per_bunch_kwargs(hllhc_kwargs())
        integrals.set_workers(2)
        integrals.luminosity(**kwargs)  # the workers start with the compiled integrands
        with mock.patch.object(integrals, "USE_COMPILED_INTEGRANDS", False):
            parallel = integrals.luminosity(**kwargs)
            integrals.set_workers(1)
            sequential = integrals.luminosity(**kwargs)
        np.testing.assert_array_equal(parallel, sequential)

    def test_errors_in_a_worker_reach_the_caller(self):
        integrals.set_workers(2)
        kwargs = per_bunch_kwargs(hllhc_kwargs())
        kwargs["f"] = None
        with self.assertRaises(TypeError):
            integrals.luminosity(**kwargs)

    def test_worker_count(self):
        from lumimodel.simulation import worker_count
        self.assertEqual(worker_count({}), 1)
        self.assertEqual(worker_count({"filling_scheme": {"workers": None}}), 1)
        self.assertEqual(worker_count({"filling_scheme": {"workers": 6}}), 6)
        with self.assertRaises(ValueError):
            integrals.set_workers(0)


if __name__ == "__main__":
    unittest.main()


# --- per-bunch fills ------------------------------------------------------------------------------------------------

import re  # noqa: E402
import tempfile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def fill_config(directory, name, b1_slots, b2_slots, per_bunch=True, lhcb=True, steps=3, simple=False):
    """config_2041 with the given filled slots, short."""
    text = (REPO / "config_2041.yaml").read_text()
    if per_bunch:
        text = text.replace("  compute_filling_scheme: false\n", "  compute_filling_scheme: false\n  bunch_by_bunch: true\n")
    text = re.sub(r"idx_b1: # filled slots\n  - 0\n", "idx_b1:\n" + "".join(f"  - {s}\n" for s in b1_slots), text)
    text = re.sub(r"idx_b2:\n  - 0\n", "idx_b2:\n" + "".join(f"  - {s}\n" for s in b2_slots), text)
    text = re.sub(r"time_periods:.*\n", f"time_periods: {steps}\n", text)
    if not lhcb:
        text = re.sub(r"include_lhcb: *true", "include_lhcb: false", text)
    if simple:
        text = text.replace("flag_lumi_simple: false", "flag_lumi_simple: true")
    path = Path(directory) / f"{name}.yaml"
    path.write_text(text)
    return path


def last(results, column):
    return np.asarray(results[column].iloc[-1], dtype=float)


class PerBunchFillTest(unittest.TestCase):
    """Short per-bunch fills of config_2041 (a few seconds each)."""

    @classmethod
    def setUpClass(cls):
        from lumimodel import run_fill
        cls.run_fill = staticmethod(run_fill)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fill(self, *args, **kwargs):
        return self.run_fill(fill_config(self.tmp.name, *args, **kwargs))

    def test_identical_bunches_reproduce_the_averaged_mode(self):
        # 3 identical bunches colliding only in IP1/5: every bunch evolves as the averaged bunch
        _, averaged = self.fill("avg", [0], [0], per_bunch=False, lhcb=False)
        model, bunches = self.fill("bbb", [0, 1, 2], [0, 1, 2], lhcb=False)
        self.assertEqual(len(model.collisions.pairs("ip15")), 3)
        compared = 0
        for column in averaged.columns.drop("time"):
            for a, b in zip(averaged[column], bunches[column]):
                a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
                if a.size == 0:
                    continue
                np.testing.assert_allclose(b, np.full(b.shape, a[0]) if a.size == 1 else a, rtol=1e-10,
                                           atol=1e-30, err_msg=column)
                compared += 1
        self.assertGreater(compared, 40 * 3)

    def test_ip8_burn_off_only_for_bunches_colliding_in_ip8(self):
        # slots 0, 894, 1788 in both beams: in IP8, B1 894 meets B2 0 and B1 1788 meets B2 894;
        # B1 slot 0 and B2 slot 1788 collide only in IP1/5
        model, results = self.fill("ip8", [0, 894, 1788], [0, 894, 1788])
        np.testing.assert_array_equal(model.collisions.collides("ip8", 1), [False, True, True])
        np.testing.assert_array_equal(model.collisions.collides("ip8", 2), [True, True, False])
        self.assertEqual(last(results, "lumi_LHCB").shape, (2,))
        self.assertEqual(last(results, "lumi_ATLAS").shape, (3,))
        for beam, alone in ((1, 0), (2, 2)):
            intensity = last(results, f"inten_B{beam}")
            others = np.delete(intensity, alone)
            self.assertTrue(np.all(intensity[alone] > others), f"B{beam}: {intensity}")
            # the two bunches colliding in IP8 lose (almost) the same
            self.assertLess(abs(others[0] - others[1]), 0.01 * (intensity[alone] - others.max()))
        # IP8 is levelled on the mean over its pairs
        self.assertAlmostEqual(np.mean(last(results, "lumi_LHCB")) / model.level_lumi_ip8, 1.0, delta=0.02)

    def test_beams_with_different_bunches(self):
        # B1 slot 1788 has no partner in IP1/5 (B2 slot 1788 is empty) but meets B2 slot 894 in IP8
        for simple in (False, True):
            with self.subTest(flag_lumi_simple=simple):
                model, results = self.fill(f"asym_{simple}", [0, 894, 1788], [0, 894], simple=simple)
                self.assertEqual(last(results, "lumi_ATLAS").shape, (2,))
                self.assertEqual(last(results, "inten_B1").shape, (3,))
                self.assertEqual(last(results, "inten_B2").shape, (2,))
                intensity, emittance = last(results, "inten_B1"), last(results, "emitx_B1")
                # IP8 only: least burn-off, and no elastic scattering from IP1/5
                self.assertTrue(np.all(intensity[2] > intensity[:2]))
                self.assertTrue(np.all(emittance[2] < emittance[:2]))

    def test_parallel_fill_is_identical(self):
        from lumimodel.luminosity import integrals
        slots = [0, 1, 894, 895, 1788]
        path = fill_config(self.tmp.name, "parallel", slots, slots)
        try:
            _, sequential = self.run_fill(path, start_time="2041-01-01", workers=1)
            _, parallel = self.run_fill(path, start_time="2041-01-01", workers=3)
        finally:
            integrals.set_workers(1)
        self.assertEqual(sequential.shape, parallel.shape)
        for column in sequential.columns:
            for a, b in zip(sequential[column], parallel[column]):
                if isinstance(a, (np.ndarray, float, np.floating)):
                    np.testing.assert_array_equal(a, b, err_msg=column)
                else:
                    self.assertEqual(a, b, column)

    def test_no_pairs_in_ip8_is_an_error(self):
        with self.assertRaises(ValueError):
            self.fill("no_ip8", [0, 1], [0, 1])


class PerBunchOutputsTest(unittest.TestCase):

    def test_averaged_view_and_bunch_table(self):
        import pandas as pd
        from lumimodel import bunches
        from lumimodel.filling import CollisionMatrix
        collisions = CollisionMatrix([0, 894, 1788], [0, 894])
        results = pd.DataFrame({"inten_B1": [np.array([1.0, 2.0, 6.0])], "inten_B2": [np.array([3.0, 5.0])],
                                "lumi_ATLAS": [np.array([2.0, 4.0])], "betax": [0.5]})
        mean = bunches.averaged(results)
        np.testing.assert_array_equal(mean["inten_B1"].iloc[0], [3.0])
        np.testing.assert_array_equal(mean["lumi_ATLAS"].iloc[0], [3.0])
        self.assertEqual(mean["betax"].iloc[0], 0.5)
        table = bunches.bunch_table(collisions)
        self.assertEqual(list(table.slot), [0, 894, 1788, 0, 894])
        self.assertEqual(list(table.pair_ip15), [0, 1, -1, 0, 1])
        self.assertEqual(list(table.pair_ip8), [-1, 0, 1, 0, 1])

    def test_outputs_of_a_per_bunch_fill(self):
        import matplotlib
        matplotlib.use("Agg")
        import pandas as pd
        from lumimodel import run_fill
        from lumimodel.outputs import save_outputs
        with tempfile.TemporaryDirectory() as tmp:
            model, results = run_fill(fill_config(tmp, "out", [0, 894, 1788], [0, 894], steps=2))
            save_outputs(model, results, Path(tmp) / "out")
            out = Path(tmp) / "out"
            for name in ("results.parquet", "results_per_bunch.parquet", "bunches.parquet", "per_bunch.png",
                         "1.png", "2.png", "3.png", "4.png", "5.png"):
                self.assertTrue((out / name).is_file(), name)
            per_bunch = pd.read_parquet(out / "results_per_bunch.parquet")
            mean = pd.read_parquet(out / "results.parquet")
            self.assertEqual(np.size(per_bunch["inten_B1"].iloc[-1]), 3)
            self.assertEqual(np.size(mean["inten_B1"].iloc[-1]), 1)
            np.testing.assert_allclose(mean["lumi_ATLAS"].iloc[-1], np.mean(per_bunch["lumi_ATLAS"].iloc[-1]))
            self.assertIn("lumi_ATLAS", mean)
            self.assertTrue(set(per_bunch.columns) < set(mean.columns), "luminous-region columns added")
