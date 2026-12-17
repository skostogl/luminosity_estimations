"""The luminosity must not depend on the calls made before it.

numba compiles the kernels once per combination of argument types. With mixed int/float parameters (x_1 = 0 at one IP,
y_1 = 0 at another, the separation a float) it was seen to run the version compiled for the other types, turning the
separation into 0; the result depended on the call history and on PYTHONHASHSEED. integrals._as_floats gives the
kernels floats only. Each check runs in a fresh Python process, as the outcome depends on what was compiled before.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

SCRIPT = r"""
import sys
import numpy as np
from lumimodel.luminosity import integrals
ip1 = dict(f=11245.5, nb=1, N1=2.19e11, N2=2.19e11, x_1=0, x_2=0, y_1=4.16e-06, y_2=-4.16e-06,
           px_1=0.00025, px_2=-0.00025, py_1=0.0, py_2=-0.0, energy_tot1=7e12, energy_tot2=7e12,
           epsilon_x1=2.5e-06, epsilon_x2=2.5e-06, epsilon_y1=2.5e-06, epsilon_y2=2.5e-06,
           sigma_z1=0.0761, sigma_z2=0.0761, beta_x1=0.206, beta_x2=0.206, beta_y1=0.206, beta_y2=0.206,
           R12_1=1, R22_1=0, R34_1=1, R44_1=0, R12_2=1, R22_2=0, R34_2=1, R44_2=0, sigma_integration=3)
ip5_type = dict(ip1, x_1=4.16e-06, x_2=-4.16e-06, y_1=0, y_2=0)
if sys.argv[1] == "after_ip5":
    integrals.luminosity(**ip5_type)
print(repr(float(np.ravel(integrals.luminosity(**ip1))[0])))
"""


def ip1_luminosity(order, seed, compiled):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), LUMI_COMPILED_INTEGRANDS="1" if compiled else "0",
               PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT, order], cwd=REPO, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return float(out.stdout.strip().splitlines()[-1])


class CallOrderTest(unittest.TestCase):

    def test_same_luminosity_whatever_was_computed_before(self):
        for compiled in (False, True):
            alone = ip1_luminosity("alone", 0, compiled)
            for seed in (0, 1):
                with self.subTest(compiled=compiled, PYTHONHASHSEED=seed):
                    self.assertEqual(ip1_luminosity("after_ip5", seed, compiled), alone)


class AsFloatsTest(unittest.TestCase):

    def test_single_numbers_become_floats(self):
        from lumimodel.luminosity.integrals import _as_floats
        values = _as_floats((0, 4e-6, np.float64(1.5), np.array([2.0]), True, np.int64(3)))
        self.assertEqual(values, (0.0, 4e-6, 1.5, 2.0, 1.0, 3.0))
        self.assertTrue(all(type(v) is float for v in values))

    def test_other_entries_left_unchanged(self):
        from lumimodel.luminosity.integrals import _as_floats
        params = (0, np.array([1.0, 2.0]))
        self.assertIs(_as_floats(params), params)


if __name__ == "__main__":
    unittest.main()
