"""Single-bunch-pair luminosity with crab-cavity phase modulation.

Thin wrapper around lumi_integrals.luminosity that mirrors how
lumi_class.LumiModel.Lumi_integrals calls it (R12 = 1, crab voltage derived from
the crab angle), but takes a *time delay* per beam (dt1, dt2) and turns it into
a crab-cavity phase.

Conventions (checked numerically, see bunch_by_bunch_sanity_checks.ipynb):
  - dt1, dt2 are the physical arrival delays of the B1 and B2 bunch [s].
  - phase_B1 = +2 pi f dt1, phase_B2 = -2 pi f dt2. The sign flip on B2 comes from
    the way lumi_integrals writes the B2 kick (theta_*_2(z + c t)).
  - ccx, ccy are the crab angles [rad] as in the config (ccx_ip1, ccy_ip5, ...),
    negative sign = compensating a positive crossing half-angle px, py.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import c as clight

import lumi_integrals as li

FREV = 11245.5
M_PROTON_GEV = 0.9382720813


@dataclass
class Bunch:
    N1: float = 2.2e11
    N2: float = 2.2e11
    ex1: float = 2.5e-6  # normalized emittances [m]
    ey1: float = 2.5e-6
    ex2: float = 2.5e-6
    ey2: float = 2.5e-6
    bl_s1: float = 1.0153691e-9  # 4 sigma bunch length [s]
    bl_s2: float = 1.0153691e-9
    betax: float = 0.2  # beta* [m]
    betay: float = 0.2
    px: float = 190e-6  # crossing half-angle [rad]
    py: float = 0.0
    sepx: float = 0.0  # separation (each beam at +-sep) [m]
    sepy: float = 0.0
    ccx: float = 0.0  # crab angle [rad]
    ccy: float = 0.0
    cc1: float = 1.0  # fraction of the crab angle on B1 / B2
    cc2: float = 1.0
    dt1: float = 0.0  # arrival delay of B1 / B2 bunch [s]
    dt2: float = 0.0
    E_GeV: float = 7000.0
    f_crab: float = 400.79e6
    sigma_integration: float = 3

    def but(self, **kw):
        return replace(self, **kw)


def crab_voltage(ccx, E_GeV, f_crab):
    """V/R12 [V] for R12 = 1, same formula as lumi_class.Lumi_integrals."""
    return ccx * E_GeV * 1e9 / (2.0 * np.pi) / f_crab * clight


def _kwargs(b):
    ccvx = crab_voltage(b.ccx, b.E_GeV, b.f_crab)
    ccvy = crab_voltage(b.ccy, b.E_GeV, b.f_crab)
    w = 2.0 * np.pi * b.f_crab
    ph1, ph2 = w * b.dt1, -w * b.dt2
    E = b.E_GeV * 1e9
    return dict(
        f=FREV, nb=1, N1=b.N1, N2=b.N2,
        x_1=b.sepx, x_2=-b.sepx, y_1=b.sepy, y_2=-b.sepy,
        px_1=b.px, px_2=-b.px, py_1=b.py, py_2=-b.py,
        energy_tot1=E, energy_tot2=E,
        epsilon_x1=b.ex1, epsilon_x2=b.ex2, epsilon_y1=b.ey1, epsilon_y2=b.ey2,
        sigma_z1=b.bl_s1 / 4.0 * clight, sigma_z2=b.bl_s2 / 4.0 * clight,
        beta_x1=b.betax, beta_x2=b.betax, beta_y1=b.betay, beta_y2=b.betay,
        CC_V_x_1=b.cc1 * ccvx, CC_f_x_1=b.f_crab, CC_phase_x_1=ph1,
        CC_V_x_2=-b.cc2 * ccvx, CC_f_x_2=b.f_crab, CC_phase_x_2=ph2,
        CC_V_y_1=b.cc1 * ccvy, CC_f_y_1=b.f_crab, CC_phase_y_1=ph1,
        CC_V_y_2=-b.cc2 * ccvy, CC_f_y_2=b.f_crab, CC_phase_y_2=ph2,
        R12_1=1, R22_1=0, R34_1=1, R44_1=0, R12_2=1, R22_2=0, R34_2=1, R44_2=0,
        sigma_integration=b.sigma_integration,
    )


def luminosity(b, nb=1):
    """Luminosity [cm-2 s-1 as in the model] of nb identical bunch pairs."""
    return nb * li.luminosity(**_kwargs(b))


def sigma_star(b):
    """Single-beam transverse sigma at the IP of B1 [m] (x, y)."""
    gam = b.E_GeV / M_PROTON_GEV
    bg = np.sqrt(gam**2 - 1.0)
    return np.sqrt(b.betax * b.ex1 / bg), np.sqrt(b.betay * b.ey1 / bg)


def centroid_lines(b, z, plane="x"):
    """Transverse centroid of B1 and B2 as a function of the longitudinal slice position z [m].

    These are mx1(z, t=0) and mx2(z, t=0) of lumi_integrals (my1/my2 for plane="y"):
        m_i(z) = pos_i + R12 * theta_i(z) + p_i * z,   theta_i(z) = V_i / E * sin(phase_i + 2 pi f z / c)
    """
    kw = _kwargs(b)
    E = kw["energy_tot1"]
    z = np.asarray(z, dtype=float)
    th1 = getattr(li, f"theta_{plane}_1")
    th2 = getattr(li, f"theta_{plane}_2")
    m1 = (kw[f"{plane}_1"] + th1(z, kw[f"CC_V_{plane}_1"], E, kw[f"CC_f_{plane}_1"], kw[f"CC_phase_{plane}_1"])
          + kw[f"p{plane}_1"] * z)
    m2 = (kw[f"{plane}_2"] + th2(z, kw[f"CC_V_{plane}_2"], E, kw[f"CC_f_{plane}_2"], kw[f"CC_phase_{plane}_2"])
          + kw[f"p{plane}_2"] * z)
    return m1, m2


def ip_geometry(b):
    """Where the two bunch centroids are at the IP, as seen by the integrand.

    Returns the centroid separation at z = 0 and the net relative crossing angle
    (slope of the separation vs z), in each plane.
    """
    out = {}
    eps = 1e-3  # 1 mm in z, derivative of a smooth sine
    for pl in ("x", "y"):
        def sep(z):
            m1, m2 = centroid_lines(b, z, pl)
            return float(m1 - m2)
        out[f"d{pl}"] = sep(0.0)
        out[f"angle_{pl}"] = (sep(eps) - sep(-eps)) / (2 * eps)
    sx, sy = sigma_star(b)
    out["dx_sigma"], out["dy_sigma"] = out["dx"] / sx, out["dy"] / sy
    return out


def plot_bunch_pair(b, ax, plane="x", nsig_z=2.5, xlim_um=None):
    """Draw both bunches in the (z, transverse) plane with the model's own centroid lines.

    Axes in physical units (z in cm, transverse position in um), no exaggeration. The band is the +-1 sigma beam size
    including the hourglass. Dots mark mx1(0) and mx2(0); the double arrow is the centroid offset dx at z = 0.
    """
    sz = b.bl_s1 / 4.0 * clight
    z = np.linspace(-nsig_z * sz, nsig_z * sz, 200)
    m1, m2 = centroid_lines(b, z, plane)

    gam = b.E_GeV / M_PROTON_GEV
    bg = np.sqrt(gam**2 - 1.0)
    beta0 = b.betax if plane == "x" else b.betay
    e1, e2 = (b.ex1, b.ex2) if plane == "x" else (b.ey1, b.ey2)
    beta = beta0 + z**2 / beta0
    s1, s2 = np.sqrt(e1 * beta / bg), np.sqrt(e2 * beta / bg)

    zc = z * 100.0
    for m, s, col, name in [(m1, s1, "C0", "B1"), (m2, s2, "C1", "B2")]:
        ax.fill_between(zc, (m - s) * 1e6, (m + s) * 1e6, color=col, alpha=0.25, lw=0)
        ax.plot(zc, m * 1e6, color=col, lw=1.5, label=name)

    z0 = 0.0
    a1, a2 = (float(v) for v in centroid_lines(b, z0, plane))
    ax.plot([0, 0], [a1 * 1e6, a2 * 1e6], "o", color="k", ms=4, zorder=5)
    dxum = (a1 - a2) * 1e6
    if abs(dxum) > 0.2:
        ax.annotate("", xy=(0, a1 * 1e6), xytext=(0, a2 * 1e6),
                    arrowprops=dict(arrowstyle="<->", color="red", lw=1.5), zorder=6)
        ax.text(3.0, 0.5 * (a1 + a2) * 1e6 + 9, f"dx = {dxum:.1f} um", color="red", fontsize=9, va="center",
                bbox=dict(boxstyle="round", fc="white", ec="red", alpha=0.9))
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.axhline(0, color="gray", lw=0.6, ls=":")

    eps = 1e-3
    m1p, m2p = centroid_lines(b, eps, plane)
    m1m, m2m = centroid_lines(b, -eps, plane)
    sl1, sl2 = float((m1p - m1m) / (2 * eps)) * 1e6, float((m2p - m2m) / (2 * eps)) * 1e6
    ax.text(0.02, 0.97,
            f"slope B1 = {sl1:+.0f} urad\nslope B2 = {sl2:+.0f} urad\nhalf rel. angle = {(sl1 - sl2) / 2:.0f} urad",
            transform=ax.transAxes, fontsize=8.5, va="top", ha="left",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.set_xlabel("z [cm]")
    ax.set_ylabel(f"{plane} [um]")
    if xlim_um is not None:
        ax.set_ylim(-xlim_um, xlim_um)
    #ax.grid(alpha=0.25)


def gaussian_offset_factor(d, sigma):
    """Head-on, equal round beams, pure offset d: L/L0 = exp(-d^2 / (4 sigma^2))."""
    return np.exp(-(d**2) / (4.0 * sigma**2))


def load_eol(results_path, ccx=-190e-6):
    """End-of-leveling bunch from a results.parquet written by example_hllhc.py (IP1).

    End of leveling = last step where ATLAS is still on the leveled plateau. The leveling separation is set to 0 so
    that beta* is the only leveling knob. Returns the Bunch and a dict with the plateau luminosity and row info.
    """
    import pandas as pd

    results = pd.read_parquet(results_path)
    lumi = results.lumi_ATLAS.apply(lambda x: float(np.ravel(x)[0])).values
    i = int(np.where(np.isclose(lumi, lumi.max(), rtol=1e-3))[0][-1])
    r = results.iloc[i]
    b = Bunch(N1=r.inten_B1[0], N2=r.inten_B2[0],
              ex1=r.emitx_B1[0], ey1=r.emity_B1[0], ex2=r.emitx_B2[0], ey2=r.emity_B2[0],
              bl_s1=r.bl_s_B1[0], bl_s2=r.bl_s_B2[0],
              betax=r.betax_ip1, betay=r.betay_ip1,
              px=r.xing_ip1_x / 2, py=r.xing_ip1_y / 2, ccx=ccx)
    info = dict(row=i, t_h=r.rel_time / 3600.0, level_lumi=float(lumi.max()), beta_row=float(r.betax_ip1))
    return b, info


def luminosity_from_kwargs(kw):
    """Top-level (picklable) worker: one lumi_integrals.luminosity call from a kwargs dict."""
    return li.luminosity(**kw)
