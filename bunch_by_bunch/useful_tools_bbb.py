"""Evolution plots of useful_tools with a bunch-by-bunch spread.

plot_lumi_profiles_bbb / plot_ip15_separation_bbb draw exactly the figures of useful_tools (they call them on the bunch-averaged
results), and add for every per-bunch quantity a light band min-max and a darker band 10-90 percentile over the bunches.
The luminosity panels show the total luminosity (mean over bunches of nb * L_i); the band is nb * L_i of the lowest and highest
bunch, and the pileup axis on the right (linked to the luminosity axis) therefore shows the pileup spread of the bunches.
"""
import numpy as np

import useful_tools

LIGHT, DARK = 0.18, 0.35


def _per_bunch(results, col):
    return np.array([np.ravel(x) for x in results[col]], dtype=float)


def collapse_to_average_bunch(results):
    """Copy of results where every per-bunch array is replaced by its mean (length-1 array), as in the average-bunch run."""
    avg = results.copy()
    for col in avg.columns:
        if avg[col].apply(lambda x: isinstance(x, np.ndarray) and x.ndim > 0).all():
            avg[col] = avg[col].apply(lambda x: np.array([np.mean(x)]))
    return avg


def _band(ax, t, values, color, scale=1.0, label=None):
    """values: (steps, bunches). Light band min-max, darker band 10-90 percentile."""
    v = values * scale
    ax.fill_between(t, v.min(axis=1), v.max(axis=1), color=color, alpha=LIGHT, lw=0, label=label)
    ax.fill_between(t, np.percentile(v, 10, axis=1), np.percentile(v, 90, axis=1), color=color, alpha=DARK, lw=0)


def _inset(ax, rect, t, series, ylabel="vs average (%)", legend=None):
    """Zoom on the spread between the bunches: every bunch relative to the average, in %.
    series: list of (values (steps, bunches), color). Light band min-max, dark band 10-90 percentile, line = lowest/highest bunch."""
    ins = ax.inset_axes(rect)
    for values, color in series:
        ratio = (values / values.mean(axis=1, keepdims=True) - 1.0) * 100.0
        ins.fill_between(t, ratio.min(axis=1), ratio.max(axis=1), color=color, alpha=0.25, lw=0)
        ins.fill_between(t, np.percentile(ratio, 10, axis=1), np.percentile(ratio, 90, axis=1), color=color, alpha=0.45, lw=0)
        ins.plot(t, ratio.min(axis=1), color=color, lw=1.0)
        ins.plot(t, ratio.max(axis=1), color=color, lw=1.0)
    ins.axhline(0.0, color="k", lw=0.6)
    ins.grid(alpha=0.3)
    ins.tick_params(labelsize=10)
    ins.set_ylabel(ylabel, fontsize=10)
    ins.patch.set_alpha(0.9)
    return ins


def plot_lumi_profiles_bbb(results, myLumiModel):
    avg, fig, ax, opt_fill_length, level_time_ATLAS, level_time_CMS = useful_tools.plot_lumi_profiles(
        collapse_to_average_bunch(results), myLumiModel=myLumiModel)
    t = avg["rel_time"].values / 3600.0
    clight = 299792458.0

    _band(ax[0, 1], t, _per_bunch(results, "inten_B1"), "b", 1e-11)
    for col, color in [("emitx_B1", "c"), ("emity_B1", "m"), ("emitx_B2", "c"), ("emity_B2", "m")]:
        _band(ax[1, 0], t, _per_bunch(results, col), color, 1e6)
    _band(ax[1, 1], t, _per_bunch(results, "bl_s_B1"), "g", clight / 4.0 * 1e2)
    # nb * L_i / 1e38, so that the average of the band is the total luminosity of the panel
    _band(ax[2, 1], t, _per_bunch(results, "lumi_ATLAS"), "b", 1e-38)
    _band(ax[2, 1], t, _per_bunch(results, "lumi_CMS"), "r", 1e-38)
    ax[2, 1].autoscale_view()

    # zoom on the spread of every bunch around the average (the bands above are thinner than the lines)
    _inset(ax[0, 1], [0.52, 0.52, 0.44, 0.36], t, [(_per_bunch(results, "inten_B1"), "b")])
    _inset(ax[1, 0], [0.70, 0.08, 0.27, 0.26], t, [(_per_bunch(results, "emitx_B1"), "c"), (_per_bunch(results, "emity_B1"), "m")])
    _inset(ax[2, 1], [0.10, 0.38, 0.26, 0.30], t, [(_per_bunch(results, "lumi_ATLAS"), "b"), (_per_bunch(results, "lumi_CMS"), "r")],
           ylabel="lumi, PU vs avg (%)")
    return avg, fig, ax, opt_fill_length, level_time_ATLAS, level_time_CMS


def plot_ip15_separation_bbb(results, myLumiModel, emit_0=2.5, flag_virtual=False):
    avg, fig, ax = useful_tools.plot_ip15_separation(collapse_to_average_bunch(results), myLumiModel,
                                                     emit_0=emit_0, flag_virtual=flag_virtual)
    t = results["rel_time"].values / 3600.0 if "rel_time" in results else avg["rel_time"].values / 3600.0
    _band(ax[0], t, _per_bunch(results, "lumi_ATLAS"), "b", 1e-38)
    _band(ax[0], t, _per_bunch(results, "lumi_CMS"), "r", 1e-38)
    _inset(ax[0], [0.10, 0.30, 0.27, 0.40], t, [(_per_bunch(results, "lumi_ATLAS"), "b"), (_per_bunch(results, "lumi_CMS"), "r")],
           ylabel="lumi, PU vs avg (%)")
    return avg, fig, ax


def plot_bbb_spread(results, myLumiModel, slots=None):
    """Spread between the bunches. Top: against time, normalised to the average (light band = min-max, dark band = 10-90
    percentile): pileup, intensity and, in ps, the delay of the B1 and B2 bunches. Bottom: against the position of the bunch
    in the train, at three times (after the crab ramp, end of leveling = last step at the pileup limit, end of the run): pileup,
    intensity and the delays of B1 (solid) and B2 (dashed).

    slots: slot of every bunch (default: 0, 1, 2, ...).
    """
    import matplotlib.pyplot as plt

    t = results["rel_time"].values / 3600.0
    pu, inten = _per_bunch(results, "pu_ATLAS"), _per_bunch(results, "inten_B1")
    d1 = _per_bunch(results, "bunch_delay_b1_s") * 1e12 if "bunch_delay_b1_s" in results else None
    d2 = _per_bunch(results, "bunch_delay_b2_s") * 1e12 if "bunch_delay_b2_s" in results else None
    x = np.asarray(slots) if slots is not None else np.arange(pu.shape[1])
    mean_pu = pu.mean(axis=1)
    limit = np.where(mean_pu >= 0.99 * mean_pu.max())[0]
    steps = [(min(5, len(t) - 1), "after crab ramp"), (limit[-1], "end of leveling"), (len(t) - 1, "end of run")]
    colors = ["tab:green", "tab:orange", "tab:purple"]

    fig, ax = plt.subplots(2, 3, figsize=(23, 11))
    for a, values, color, ylabel in [(ax[0, 0], pu, "tab:red", "Bunch pileup / average"),
                                     (ax[0, 1], inten, "tab:blue", "Bunch intensity / average")]:
        a.axhline(1.0, color="k", lw=1)
        _band(a, t, values / values.mean(axis=1, keepdims=True), color)
        a.set_xlabel("Time in SB (h)"); a.set_ylabel(ylabel); a.grid(alpha=0.3)
    if d1 is not None:
        _band(ax[0, 2], t, d1, "tab:blue", label="B1")
        _band(ax[0, 2], t, d2, "tab:orange", label="B2")
        ax[0, 2].axhline(0.0, color="k", lw=1); ax[0, 2].legend(fontsize=13)
    ax[0, 2].set_xlabel("Time in SB (h)"); ax[0, 2].set_ylabel("Bunch delay (ps)"); ax[0, 2].grid(alpha=0.3)

    for a, values, ylabel in [(ax[1, 0], pu, "Bunch pileup"), (ax[1, 1], inten / 1e11, r"Bunch intensity ($10^{11}$ ppb)")]:
        for (k, label), color in zip(steps, colors):
            a.plot(x, values[k], "o-" if values.shape[1] < 40 else "-", ms=4, lw=1.5, color=color, label=f"{label} (t = {t[k]:.1f} h)")
        a.set_xlabel("Bunch slot"); a.set_ylabel(ylabel); a.grid(alpha=0.3)
    ax[1, 0].axhline(myLumiModel.max_pileup_ip1, color="gray", lw=1)
    ax[1, 0].legend(fontsize=12)
    if d1 is not None:
        for (k, label), color in zip(steps, colors):
            ax[1, 2].plot(x, d1[k], "-", lw=1.5, color=color, label=f"B1, {label}")
            ax[1, 2].plot(x, d2[k], "--", lw=1.5, color=color)
        ax[1, 2].legend(fontsize=11)
    ax[1, 2].set_xlabel("Bunch slot"); ax[1, 2].set_ylabel("Bunch delay (ps), B1 solid, B2 dashed"); ax[1, 2].grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax
