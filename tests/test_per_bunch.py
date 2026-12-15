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


if __name__ == "__main__":
    unittest.main()
