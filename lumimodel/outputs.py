"""Writes the results of a fill: results.parquet and the plots 1-5.png (as example_hllhc.py always did).
A per-bunch fill also writes results_per_bunch.parquet, bunches.parquet and per_bunch.png (see bunches.py)."""
from pathlib import Path

import matplotlib.pyplot as plt

from . import bunches, plotting

PLOT_STYLE = {'xtick.labelsize': 22,
              'ytick.labelsize': 22,
              'font.size': 20,
              'figure.autolayout': True,
              'figure.figsize': (10, 8),
              'axes.titlesize': 30,
              'axes.labelsize': 30,
              'lines.linewidth': 4,
              'lines.markersize': 12,
              'legend.fontsize': 15,
              'mathtext.fontset': 'stix',
              'font.family': 'STIXGeneral'}


def save_outputs(model, results, output_dir):
    """results.parquet, the performance plot, the IP1/5 separation, the longitudinal luminous region and, with
    LHCb, the IP8 plots. The luminous-region columns are added to results, which is returned and saved again."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(PLOT_STYLE)

    if getattr(model, "collisions", None) is not None:
        # per-bunch fill: the per-bunch values in their own files; results.parquet and the plots below use the
        # mean over the bunches (pairs), in the layout of the averaged mode
        bunches.check_shapes(results, model.collisions)
        results.to_parquet(output_dir / "results_per_bunch.parquet")
        bunches.bunch_table(model.collisions).to_parquet(output_dir / "bunches.parquet")
        fig, ax = bunches.plot(results, model.collisions, include_lhcb=model.include_lhcb)
        fig.savefig(output_dir / "per_bunch.png")
        plt.close(fig)
        results = bunches.averaged(results)

    results.to_parquet(output_dir / "results.parquet")

    myresults, fig, ax, opt_fill_length, level_time_ATLAS, level_time_CMS = plotting.plot_lumi_profiles(
        results, myLumiModel=model)
    fig.savefig(output_dir / "1.png")
    myresults, fig, ax = plotting.plot_ip15_separation(results, model, emit_0=model.init_normalized_emittance,
                                                       flag_virtual=False)
    fig.savefig(output_dir / "2.png")

    results, res_density, res_pu_density = plotting.cmp_longitudinal_luminous_region(results, model, verbose=False)
    fig, ax = plotting.plot_longitudinal_luminous_region(results, model, emit_0=model.init_normalized_emittance)
    fig.savefig(output_dir / "3.png")

    # transverse (horizontal + vertical) luminous region, same idea as the longitudinal one above but scanning
    # the collision offset in x/y instead of z (off: slow)
    # results, res_density_trans, res_pu_density_trans = plotting.cmp_transverse_luminous_region(
    #     results, model, direction="both", verbose=False)
    # fig, ax = plotting.plot_transverse_luminous_region(results, model, direction="both")
    # fig.savefig(output_dir / "3b.png")

    if model.include_lhcb:
        fig, ax = plotting.plot_ip8(results, model, level_time_ip15=level_time_ATLAS,
                                    opt_fill_length=opt_fill_length, emit_0=2.0)
        plt.sca(ax[0, 0])
        plt.ylim(0, 74)
        fig.savefig(output_dir / "4.png")
        fig, ax = plotting.plot_ip8_longitudinal_luminous_region(results, opt_fill_length=opt_fill_length)
        fig.savefig(output_dir / "5.png")
        # fig, ax = plotting.plot_ip8_transverse_luminous_region(results, opt_fill_length=opt_fill_length,
        #                                                        direction="both")
        # fig.savefig(output_dir / "5b.png")

    results.to_parquet(output_dir / "results.parquet")
    print(f"Results saved in {output_dir}")
    return results
