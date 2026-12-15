"""run_fill(): one fill, from the config to the results table.

This is the loop that used to be at module level in example_hllhc.py, unchanged, as one function that can be read
from top to bottom: each time step applies the schedule, evolves the beams (IBS, SR, elastic scattering, coupling,
extra blow-up, crab-cavity noise, burn-off), computes the luminosity and levels it.

Optional config section (shown with the defaults):

    processes:
      coupling: true             # x-y coupling (Coupling_model)
      extra_blowup: true         # extra emittance growth (ExtraBU_model), only without measured emittances
      crab_cavity_noise: true    # crab-cavity noise (CCnoise_model), only with crab cavities
"""
import time

import numpy as np

from . import ip, processes
from . import schedule as schedule_module
from .luminosity import integrals
from .initial import fit_emittance_growth_from_data, synthetic_beam_data
from .model import LumiModel

PROCESS_DEFAULTS = {
    "coupling": True,
    "extra_blowup": True,
    "crab_cavity_noise": True,
}


def process_settings(config):
    given = (config or {}).get("processes") or {}
    unknown = sorted(set(given) - set(PROCESS_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown process settings: {unknown}; known: {sorted(PROCESS_DEFAULTS)}")
    return {**PROCESS_DEFAULTS, **given}


def bunch_by_bunch(config):
    """filling_scheme.bunch_by_bunch (default false): follow every filled bunch (filling_scheme.idx_b1/idx_b2, or
    the measured intensities) instead of one averaged bunch."""
    return bool(((config or {}).get("filling_scheme") or {}).get("bunch_by_bunch", False))


def worker_count(config):
    """filling_scheme.workers (default 1): in the per-bunch mode, integrate the bunch pairs in this many processes."""
    return int(((config or {}).get("filling_scheme") or {}).get("workers") or 1)


def run_fill(config_path, beam_data=None, start_time=None, verbose=False, workers=None):
    """Simulate one fill.

    config_path: the YAML configuration.
    beam_data: the frame of logging variables passed to LumiModel.initialize (measured data, for a replay);
               by default, constant beam parameters from the config (initial.synthetic_beam_data).
    start_time: start of the synthetic time axis (default: now, UTC).
    verbose: the model's verbose printing during the fill.
    workers: processes for the per-bunch luminosity integrals (default: filling_scheme.workers, or 1).

    Returns (model, results): the LumiModel after the fill, and the results table (LumiModel.dump_to_df).
    """
    model = LumiModel(config_path=str(config_path))
    per_bunch = bunch_by_bunch(model.config)
    if beam_data is None:
        beam_data = synthetic_beam_data(model, start_time, per_bunch=per_bunch)
    integrals.set_workers(workers if workers is not None else worker_count(model.config))
    model.initialize(beam_data, bbb_or_avg="bbb" if per_bunch else "avg")
    model.verbose = verbose

    process_switches = process_settings(model.config)

    schedule_settings = schedule_module.settings(model.config)
    schedule = schedule_module.build(model, schedule_settings)
    flag_cryo_step = schedule.cryo_step
    level_lumi_final = schedule.level_lumi_final
    cryo_lumi = schedule.lumi_target
    crab_angle = schedule.crab_angle
    flag_change_lookup = schedule_settings["ibs_table_switch"]
    lookup_switch_beta = schedule_settings["ibs_table_switch_beta_m"]

    start = time.time()

    for current_time_step in range(0, model.steps):

        print(current_time_step, model.steps)
        model.current_time = current_time_step

        model.leveling_ended = False

        # --- schedule: luminosity target (cryo step) and crab angle
        if flag_cryo_step:
            model.level_lumi_ip1 = cryo_lumi[current_time_step]
            model.level_lumi_ip5 = cryo_lumi[current_time_step]
            if model.level_lumi_ip1 < level_lumi_final:
                model.level_by_pu(how="ip1")
            if model.level_lumi_ip5 < level_lumi_final:
                model.level_by_pu(how="ip5")

        if model.include_cc:
            if (model.ATLAS_crossing == "V") and (model.CMS_crossing == "H"):
                model.ccx_ip1 = 0
                model.ccy_ip1 = crab_angle[current_time_step]
                model.ccx_ip5 = crab_angle[current_time_step]
                model.ccy_ip5 = 0
            else:
                model.ccx_ip1 = crab_angle[current_time_step]
                model.ccy_ip1 = 0
                model.ccx_ip5 = 0
                model.ccy_ip5 = crab_angle[current_time_step]

        # --- first step: state and luminosity at t = 0
        if model.current_time == 0:
            model.initialize_t0(bunch_family="coll")
            fit_emittance_growth_from_data(model, bunch_family="coll")

        # --- beam evolution (IBS, SR, elastic scattering, coupling, extra blow-up, crab noise, burn-off)
        processes.evolve_beams(model, process_switches)

        # --- luminosity and levelling: the shared IP1/5 beta* and crossing, mapped to each IP's planes
        ip.set_ip15_optics(model)

        model.current_lumi_ATLAS, model.current_lumi_CMS = model.compute_CMS_ATLAS_lumi()

        if model.include_lhcb:
            model.current_lumi_LHCB = ip.ip8_luminosity(model)

        if model.level_on_ATLAS_or_CMS == 'avg':
            current_lumi = 0.5 * (np.mean(model.current_lumi_ATLAS) + np.mean(model.current_lumi_CMS))
            target_lumi = 0.5 * (model.level_lumi_ip1 + model.level_lumi_ip5)
        elif model.level_on_ATLAS_or_CMS == "ATLAS":
            current_lumi = np.mean(model.current_lumi_ATLAS)
            target_lumi = model.level_lumi_ip1
        elif model.level_on_ATLAS_or_CMS == 'CMS':
            current_lumi = np.mean(model.current_lumi_CMS)
            target_lumi = model.level_lumi_ip5

        if (current_lumi < target_lumi - model.lumi_tol_percentage/100.0*target_lumi) and \
                (not model.beta_continuous_leveling_ended):
            model.level_ip15_lumi_beta_continuous()
            model.level_ip15_lumi_separation(experiment="ATLAS")
        elif model.beta_continuous_leveling_ended:
            model.current_on_sep1_x, model.current_on_sep1_y = 0, 0
            model.current_on_sep5_x, model.current_on_sep5_y = 0, 0
            current_lumi_ATLAS, current_lumi_CMS = model.compute_CMS_ATLAS_lumi()
            if np.mean(current_lumi_ATLAS) > model.level_lumi_ip1:
                model.level_ip15_lumi_separation(experiment="ATLAS")

        if model.include_lhcb:
            if (np.mean(model.current_lumi_LHCB) > model.level_lumi_ip8) or (
                    np.mean(model.current_lumi_LHCB) < model.level_lumi_ip8
                    - model.lumi_tol_percentage_ip8 / 100.0 * model.level_lumi_ip8):
                model.level_ip8_by_orthogonal_separation()

        model.current_lumi_ATLAS, model.current_lumi_CMS = model.compute_CMS_ATLAS_lumi()
        model.current_pu_ATLAS = model.cmp_pileup(model.current_lumi_ATLAS)
        model.current_pu_CMS = model.cmp_pileup(model.current_lumi_CMS)

        if model.include_lhcb:
            model.current_lumi_LHCB = ip.ip8_luminosity(model)
            model.current_pu_LHCB = model.cmp_pileup(model.current_lumi_LHCB, how="ip8")

        # --- schedule: IBS lookup table for the smaller beta*
        if ((model.current_betax == lookup_switch_beta) or (model.current_betay == lookup_switch_beta)) and \
                (flag_change_lookup):
            model.current_lookup_table = model.lookup_table[lookup_switch_beta]

        model.save_data()

    print(f"Finished in {time.time()-start}s")
    results = model.dump_to_df()
    print("Finished!")
    return model, results
