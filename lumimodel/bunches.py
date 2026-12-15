"""Results of a per-bunch fill (filling_scheme.bunch_by_bunch: true).

In the results table of a per-bunch fill, the beam columns (inten_B1, emitx_B2, bl_s_B1, ...) hold one value per
bunch of that beam, ordered by slot, and the luminosity and pile-up columns of an IP (lumi_ATLAS, pu_LHCB, ...) one
value per bunch pair colliding there, ordered by B1 slot. Each pair's luminosity is scaled to the whole machine (as
in the averaged mode), so the IP luminosity is the mean over its pairs.

- averaged(): the same table with the mean over bunches / pairs, in the layout of the averaged mode (1-element
  arrays), so that every script and plot made for that mode can read it
- bunch_table(): which slot each position is, and its pairs
- plot(): intensity, emittance and luminosity per bunch at the start and at the end of the fill
"""
import numpy as np
import pandas as pd

BEAM_COLUMNS = ["emitx_B{beam}", "emity_B{beam}", "emitx_B{beam}_uncoupled", "emity_B{beam}_uncoupled",
                "bl_s_B{beam}", "inten_B{beam}"]
PAIR_COLUMNS = {"ip15": ["lumi_ATLAS", "lumi_CMS", "pu_ATLAS", "pu_CMS"], "ip8": ["lumi_LHCB", "pu_LHCB"]}


def averaged(results):
    """The mean over bunches (or pairs) of every per-bunch column, as 1-element arrays."""
    out = results.copy()
    for column in out.columns:
        values = out[column]
        if values.map(lambda v: isinstance(v, np.ndarray) and v.size > 1).any():
            out[column] = values.map(lambda v: np.array([np.mean(v)]) if isinstance(v, np.ndarray) else v)
    return out


def bunch_table(collisions):
    """One row per bunch: beam, position in the beam's arrays, slot, and its position in the arrays of the pairs
    colliding in IP1/5 and IP8 (-1 if it does not collide there)."""
    rows = []
    for beam, slots in ((1, collisions.b1_slots), (2, collisions.b2_slots)):
        table = pd.DataFrame({"beam": beam, "position": np.arange(len(slots)), "slot": slots})
        for ip in ("ip15", "ip8", "ip2"):
            pairs = collisions.pairs(ip)
            pair = np.full(len(slots), -1)
            pair[pairs.b1 if beam == 1 else pairs.b2] = np.arange(len(pairs))
            table[f"pair_{ip}"] = pair
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def check_shapes(results, collisions):
    """Raise if a per-bunch column does not have one value per bunch (or pair)."""
    for beam, n in ((1, len(collisions.b1_slots)), (2, len(collisions.b2_slots))):
        for pattern in BEAM_COLUMNS:
            column = pattern.format(beam=beam)
            sizes = set(results[column].map(np.size))
            if sizes != {n}:
                raise ValueError(f"{column}: {sizes} values per step, expected {n} (bunches in B{beam})")
    for ip, columns in PAIR_COLUMNS.items():
        n = len(collisions.pairs(ip))
        for column in columns:
            if column in results and results[column].map(lambda v: isinstance(v, np.ndarray)).all():
                sizes = set(results[column].map(np.size))
                if sizes != {n}:
                    raise ValueError(f"{column}: {sizes} values per step, expected {n} (pairs in {ip})")


def plot(results, collisions, include_lhcb=True):
    """Intensity, horizontal emittance and IP1 / IP8 luminosity per bunch, at the first and the last step."""
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 12, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 10, "figure.autolayout": True}):
        return _plot(plt, results, collisions, include_lhcb)


def _plot(plt, results, collisions, include_lhcb):
    rows = 4 if include_lhcb else 3
    fig, ax = plt.subplots(rows, 1, sharex=True, figsize=(12, 3.2 * rows))
    steps = [(0, "start", "C0"), (len(results) - 1, "end", "C1")]
    for step, label, colour in steps:
        row = results.iloc[step]
        for beam, slots, marker in ((1, collisions.b1_slots, "o"), (2, collisions.b2_slots, "x")):
            ax[0].plot(slots, np.asarray(row[f"inten_B{beam}"]) / 1e11, marker, c=colour, ms=4,
                       label=f"B{beam}, {label}")
            ax[1].plot(slots, np.asarray(row[f"emitx_B{beam}"]) * 1e6, marker, c=colour, ms=4)
        b1_ip15 = collisions.b1_slots[collisions.pairs("ip15").b1]
        ax[2].plot(b1_ip15, np.asarray(row["lumi_ATLAS"]) / 1e38, "o", c=colour, ms=4, label=label)
        if include_lhcb:
            b1_ip8 = collisions.b1_slots[collisions.pairs("ip8").b1]
            ax[3].plot(b1_ip8, np.asarray(row["lumi_LHCB"]) / 1e38, "o", c=colour, ms=4)
    ax[0].set_ylabel("N [$10^{11}$ p]")
    ax[1].set_ylabel(r"$\epsilon_x$ [$\mu$m]")
    ax[2].set_ylabel("$L_{IP1}$ [$10^{34}$ Hz/cm$^2$]")
    if include_lhcb:
        ax[3].set_ylabel("$L_{IP8}$ [$10^{34}$ Hz/cm$^2$]")
    ax[-1].set_xlabel("Slot (luminosity: B1 slot of the pair)")
    ax[0].legend(ncol=2)
    for a in ax:
        a.grid(True)
    fig.suptitle("Per bunch (luminosity per pair, scaled to the whole machine)")
    return fig, ax
