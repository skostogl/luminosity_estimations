"""The compiled integrands (scipy LowLevelCallable) must give exactly the same numbers as the Python lambdas.

Run from the repository root:
    python -m unittest discover -s tests -v
The full-fill comparison is slow (a few minutes) and only runs with RUN_SLOW=1.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.constants import c as clight

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import lumi_integrals  # noqa: E402

ENERGY = 7e12  # total energy [eV]
F_CC = 400.79e6


def crab_voltage(angle):
    """Crab-cavity voltage for a half crab angle, as in LumiModel.Lumi_integrals (R12 = 1)."""
    return angle * ENERGY / (2 * np.pi) / F_CC * clight


def hllhc_kwargs(beta_x=0.15, beta_y=0.15, x=0.0, y=0.0, px=250e-6, py=0.0, crab_x=-190e-6, crab_y=0.0,
                 cc_b1=1.0, cc_b2=1.0, emit_n=2.5e-6, sigma_z=0.0761, as_arrays=True):
    """Arguments shaped like LumiModel.Lumi_integrals passes them: the emittances and bunch lengths are 1-element
    arrays in the model, so by default they are here too."""
    wrap = (lambda v: np.array([v])) if as_arrays else (lambda v: v)
    emit = wrap(emit_n)  # normalized emittance: luminosity() divides by betagamma itself
    vx, vy = crab_voltage(crab_x), crab_voltage(crab_y)
    return dict(
        f=11245.5, nb=2748, N1=2.2e11, N2=2.2e11,
        x_1=x, x_2=-x, y_1=y, y_2=-y, px_1=px, px_2=-px, py_1=py, py_2=-py,
        energy_tot1=ENERGY, energy_tot2=ENERGY, deltap_p0_1=0, deltap_p0_2=0,
        epsilon_x1=emit, epsilon_x2=emit, epsilon_y1=emit, epsilon_y2=emit,
        sigma_z1=wrap(sigma_z), sigma_z2=wrap(sigma_z),
        beta_x1=beta_x, beta_x2=beta_x, beta_y1=beta_y, beta_y2=beta_y,
        alpha_x1=0, alpha_x2=-0, alpha_y1=0, alpha_y2=-0,
        dx_1=0, dx_2=0, dy_1=0, dy_2=0, dpx_1=0, dpx_2=0, dpy_1=0, dpy_2=0,
        CC_V_x_1=cc_b1 * vx, CC_f_x_1=F_CC, CC_phase_x_1=0,
        CC_V_x_2=-cc_b2 * vx, CC_f_x_2=F_CC, CC_phase_x_2=0,
        CC_V_y_1=cc_b1 * vy, CC_f_y_1=F_CC, CC_phase_y_1=0,
        CC_V_y_2=-cc_b2 * vy, CC_f_y_2=F_CC, CC_phase_y_2=0,
        R12_1=1, R22_1=0, R34_1=1, R44_1=0, R12_2=1, R22_2=0, R34_2=1, R44_2=0,
        verbose=False, sigma_integration=3,
    )


# name -> arguments; each one goes through a different integral or input shape
SCENARIOS = {
    "crab, horizontal crossing (IP5-like)": hllhc_kwargs(),
    "crab, vertical crossing (IP1-like)": hllhc_kwargs(px=0.0, py=250e-6, crab_x=0.0, crab_y=-190e-6),
    "crab, B1 only, with separation": hllhc_kwargs(cc_b2=0.0, y=1.5e-6),
    "crab, flat optics": hllhc_kwargs(beta_x=0.18, beta_y=0.075),
    "crab, scalar inputs": hllhc_kwargs(as_arrays=False),
    "no crab (single integral)": hllhc_kwargs(crab_x=0.0),
    "no crab, IP8-like, with separation": hllhc_kwargs(beta_x=1.5, beta_y=1.5, crab_x=0.0, px=135e-6, x=20e-6),
    "q-Gaussian, crab": dict(hllhc_kwargs(), flag_qGauss_pdf=True, q=0.9),
    "q-Gaussian, no crab": dict(hllhc_kwargs(crab_x=0.0), flag_qGauss_pdf=True, q=0.8),
}

Z_POINTS = [-0.09, -0.03, 0.0, 0.0125, 0.06]


def run(func, *args, compiled, **kwargs):
    """Call func with the compiled integrands on or off, and report whether the compiled path was taken."""
    used = []
    real = lumi_integrals._compiled

    def spy(*a, **k):
        result = real(*a, **k)
        used.append(result[0] is not None)
        return result

    with mock.patch.object(lumi_integrals, "USE_COMPILED_INTEGRANDS", compiled), \
            mock.patch.object(lumi_integrals, "_compiled", side_effect=spy):
        value = func(*args, **kwargs)
    return value, used


class CompiledIntegrandsTest(unittest.TestCase):

    def test_all_callbacks_compiled(self):
        # if a callback failed to compile, the results would still match but without the speed-up
        for name, callback in lumi_integrals.COMPILED_INTEGRANDS.items():
            self.assertIsNotNone(callback, name)

    def test_luminosity_identical(self):
        for name, kwargs in SCENARIOS.items():
            with self.subTest(name):
                legacy, _ = run(lumi_integrals.luminosity, compiled=False, **kwargs)
                fast, used = run(lumi_integrals.luminosity, compiled=True, **kwargs)
                self.assertTrue(all(used) and used, "compiled path not taken")
                self.assertTrue(np.isfinite(fast) and fast > 0)
                self.assertEqual(fast, legacy)

    def test_luminosity_z_identical(self):
        # the luminous-region profile integrates over t at fixed z (only when there is a t integral)
        for name in ["crab, horizontal crossing (IP5-like)", "crab, B1 only, with separation", "q-Gaussian, crab"]:
            for z in Z_POINTS:
                with self.subTest(name, z=z):
                    kwargs = SCENARIOS[name]
                    legacy, _ = run(lumi_integrals.luminosity_z, z, compiled=False, **kwargs)
                    fast, used = run(lumi_integrals.luminosity_z, z, compiled=True, **kwargs)
                    self.assertTrue(all(used) and used, "compiled path not taken")
                    self.assertEqual(fast, legacy)

    def test_per_bunch_arrays_keep_todays_behaviour(self):
        # multi-element (per-bunch) inputs are not passed to the compiled path; they behave exactly as before,
        # including today's TypeError in the crab-cavity integral (known bug, fixed separately)
        kwargs = hllhc_kwargs()
        emit = np.full(3, 2.5e-6)
        kwargs.update(epsilon_x1=emit, epsilon_x2=emit, epsilon_y1=emit, epsilon_y2=emit)
        outcomes = []
        for compiled in (False, True):
            try:
                value, used = run(lumi_integrals.luminosity, compiled=compiled, **kwargs)
                outcomes.append(("value", value))
            except Exception as error:
                outcomes.append(("error", type(error)))
                used = [False]
            if compiled:
                self.assertFalse(any(used), "per-bunch arrays must not take the compiled path")
        self.assertEqual(outcomes[0], outcomes[1])


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "slow: set RUN_SLOW=1")
class FullFillTest(unittest.TestCase):
    """A short fill with example_hllhc.py, run with and without the compiled integrands: results.parquet must be
    identical, column by column."""

    CONFIGS = ["config_2041.yaml", "config_2030.yaml", "config_2041_nocc.yaml"]
    STEPS = 20

    def run_fill(self, config, out_dir, compiled):
        env = dict(os.environ, LUMI_COMPILED_INTEGRANDS="1" if compiled else "0", MPLBACKEND="Agg")
        subprocess.run([sys.executable, "example_hllhc.py", str(config), "--output-dir", str(out_dir)],
                       cwd=REPO, env=env, check=True, stdout=subprocess.DEVNULL)
        import pandas as pd
        return pd.read_parquet(out_dir / "results.parquet")

    def test_results_identical(self):
        import pandas as pd
        for name in self.CONFIGS:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                text = (REPO / name).read_text()
                lines = [f"  time_periods: {self.STEPS}" if line.strip().startswith("time_periods:") else line
                         for line in text.splitlines()]
                config = tmp / name
                config.write_text("\n".join(lines) + "\n")
                legacy = self.run_fill(config, tmp / "legacy", compiled=False)
                fast = self.run_fill(config, tmp / "compiled", compiled=True)
                # "time" is the wall-clock time at which example_hllhc.py started, so it always differs
                legacy, fast = legacy.drop(columns="time"), fast.drop(columns="time")
                different = [col for col in legacy.columns if not legacy[col].equals(fast[col])]
                self.assertEqual(different, [], "columns that differ")
                pd.testing.assert_frame_equal(fast, legacy, check_exact=True)


if __name__ == "__main__":
    unittest.main()
