# Cross-check of the luminosity integrals against the formula of
# https://seeding.docs.cern.ch/luminosity_formula/ (G. Sterbini), implemented here independently:
# Gaussian beams, drift around the IP (hourglass), crossing angle and crab cavity kick
# theta(z -/+ ct) = (V/E) sin(2 pi f (z -/+ ct)/c) with R12 = 1, R22 = 0, alpha = 0, no dispersion.
# Runs with pytest or as a script: python tests/test_luminosity_formula.py
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lumi_integrals  # noqa: E402

E = 7e12  # total energy [eV]
GAMMA = E / 938.27208816e6
BETAGAMMA = np.sqrt(GAMMA**2 - 1)
BETA_R = BETAGAMMA / GAMMA
FREV, NB, N = 11245.5, 2748, 2.2e11
EMIT_N = 2.5e-6
SIGMA_Z = 1.0153691057831748e-09 / 4 * c  # 4-sigma bunch length / 4
F_CC = 400e6
K_CC = 2 * np.pi * F_CC / c

# (beta*_x, beta*_y [m], half crossing in x [rad], half crab in x [rad]); a crab of opposite sign to
# the crossing compensates it
POINTS = [(0.15, 0.15, 250e-6, -190e-6),
          (0.18, 0.11, 190e-6, -190e-6),
          (0.56, 0.56, 250e-6, -190e-6),
          (0.15, 0.15, 250e-6, 0.0),
          (0.18, 0.11, 190e-6, 0.0)]


def lumi_page(betax, betay, half_xing, half_crab, nsigma=8):
    """Page formula: L = N1 N2 nb f (2c) int int K(z, t) dz dt with the kernel after the x and y
    integration, integrated numerically over +-nsigma sigma_z."""
    a1, a2 = half_crab / K_CC, -half_crab / K_CC  # R12 V/E per beam, B2 with the opposite voltage

    def kernel(t, z):
        sx2 = 2 * (betax + z**2 / betax) * EMIT_N / BETAGAMMA  # sigma_x1^2 + sigma_x2^2
        sy2 = 2 * (betay + z**2 / betay) * EMIT_N / BETAGAMMA
        mu1 = a1 * np.sin(K_CC * (z - c * t)) + half_xing * z
        mu2 = a2 * np.sin(K_CC * (z + c * t)) - half_xing * z
        return (np.exp(-(z - BETA_R * c * t)**2 / (2 * SIGMA_Z**2) - (z + BETA_R * c * t)**2 / (2 * SIGMA_Z**2)
                       - (mu1 - mu2)**2 / (2 * sx2))
                / (4 * np.pi**2 * SIGMA_Z**2 * np.sqrt(sx2 * sy2)))

    lim = nsigma * SIGMA_Z
    integral = integrate.dblquad(kernel, -lim, lim, -lim / c, lim / c, epsabs=0, epsrel=1e-9)[0]
    return N * N * NB * FREV * 2 * c * integral


def lumi_framework(betax, betay, half_xing, half_crab, sigma_integration=3):
    """lumi_integrals.luminosity with the inputs used by LumiModel.Lumi_integrals."""
    volt = half_crab * E / (2 * np.pi) / F_CC * c
    return lumi_integrals.luminosity(
        f=FREV, nb=NB, N1=N, N2=N, px_1=half_xing, px_2=-half_xing, energy_tot1=E, energy_tot2=E,
        epsilon_x1=EMIT_N, epsilon_x2=EMIT_N, epsilon_y1=EMIT_N, epsilon_y2=EMIT_N,
        sigma_z1=SIGMA_Z, sigma_z2=SIGMA_Z, beta_x1=betax, beta_x2=betax, beta_y1=betay, beta_y2=betay,
        CC_V_x_1=volt, CC_f_x_1=F_CC, CC_V_x_2=-volt, CC_f_x_2=F_CC, R12_1=1, R12_2=1,
        sigma_integration=sigma_integration)


def test_matches_page_formula():
    # with crab cavities the +-3 sigma_z integration box of the framework loses ~1e-5
    for point in POINTS:
        page, framework = lumi_page(*point), lumi_framework(*point)
        tolerance = 5e-5 if point[3] else 1e-6
        assert abs(framework / page - 1) < tolerance, (point, page, framework)


def test_wide_integration_box_matches_page_formula():
    for point in POINTS[:2]:
        page, framework = lumi_page(*point), lumi_framework(*point, sigma_integration=6)
        assert abs(framework / page - 1) < 1e-6, (point, page, framework)


def test_analytic_limit():
    # long beta* (hourglass negligible), no crab: N^2 nb f / (4 pi sigma_x sigma_y) / sqrt(1 + phi^2)
    beta, half_xing = 5.0, 250e-6
    sigma = np.sqrt(beta * EMIT_N / BETAGAMMA)
    phi = half_xing * SIGMA_Z / sigma
    analytic = N * N * NB * FREV / (4 * np.pi * sigma**2) / np.sqrt(1 + phi**2)
    assert abs(lumi_framework(beta, beta, half_xing, 0.0) / analytic - 1) < 2e-4


def test_crab_compensation():
    # full crabbing recovers most of the head-on luminosity, anti-crabbing reduces it
    no_crab = lumi_framework(0.15, 0.15, 250e-6, 0.0)
    assert lumi_framework(0.15, 0.15, 250e-6, -190e-6) > 1.5 * no_crab
    assert lumi_framework(0.15, 0.15, 250e-6, 190e-6) < no_crab


def test_single_and_double_integral_agree():
    # a vanishing crab switches to the double integral (z, t); it must give the single integral (z)
    for betax, betay, half_xing, _ in POINTS:
        single = lumi_framework(betax, betay, half_xing, 0.0)
        double = lumi_framework(betax, betay, half_xing, -1e-12)
        assert abs(double / single - 1) < 5e-5, (betax, betay, single, double)



class LuminosityFormulaTest(unittest.TestCase):
    """Runs the test_* functions above under unittest (python -m unittest discover -s tests)."""


for _name, _func in list(globals().items()):
    if _name.startswith("test_") and callable(_func):
        setattr(LuminosityFormulaTest, _name, lambda self, _func=_func: _func())
del _name, _func

if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
    print(f"{'point':>34s} {'page [1e34]':>12s} {'framework':>12s} {'rel diff':>10s}")
    for point in POINTS:
        page, framework = lumi_page(*point), lumi_framework(*point)
        label = (f"{point[0] * 100:g}/{point[1] * 100:g} cm, {point[2] * 1e6:g} urad, "
                 f"crab {point[3] * 1e6:g} urad")
        print(f"{label:>34s} {page / 1e38:12.5f} {framework / 1e38:12.5f} {framework / page - 1:10.2e}")
