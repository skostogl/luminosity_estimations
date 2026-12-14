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

from . import schedule as schedule_module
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


def run_fill(config_path, beam_data=None, start_time=None, verbose=False):
    """Simulate one fill.

    config_path: the YAML configuration.
    beam_data: the frame of logging variables passed to LumiModel.initialize (measured data, for a replay);
               by default, constant beam parameters from the config (initial.synthetic_beam_data).
    start_time: start of the synthetic time axis (default: now, UTC).
    verbose: the model's verbose printing during the fill.

    Returns (model, results): the LumiModel after the fill, and the results table (LumiModel.dump_to_df).
    """
    model = LumiModel(config_path=str(config_path))
    if beam_data is None:
        beam_data = synthetic_beam_data(model, start_time)
    model.initialize(beam_data, bbb_or_avg="avg")
    model.verbose = verbose

    processes = process_settings(model.config)
    include_coupling = processes["coupling"]
    include_extraBU = processes["extra_blowup"]
    include_CC_noise = processes["crab_cavity_noise"]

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

        # --- beam evolution; the rates use the start-of-step emittances
        ex0_B1_coupled = model.current_emitx_B1
        ey0_B1_coupled = model.current_emity_B1
        ex0_B2_coupled = model.current_emitx_B2
        ey0_B2_coupled = model.current_emity_B2

        ex0_B1_uncoupled = model.current_emitx_B1_uncoupled
        ey0_B1_uncoupled = model.current_emity_B1_uncoupled
        ex0_B2_uncoupled = model.current_emitx_B2_uncoupled
        ey0_B2_uncoupled = model.current_emity_B2_uncoupled

        if model.use_emittance_data_x:
            model.use_data(bunch_family="coll", current_time_step=model.current_time, use_emittance_x=True,
                           use_intensity=False, use_bl=True)
            model.ex_extra = 0.0
            model.ex_extra_B1 = 0.0
            model.ex_extra_B2 = 0.0

        if model.use_emittance_data_y:
            model.use_data(bunch_family="coll", current_time_step=model.current_time, use_emittance_y=True,
                           use_intensity=False, use_bl=True)
            model.ey_extra = 0.0
            model.ey_extra_B1 = 0.0
            model.ey_extra_B2 = 0.0

        model.IBS_model(emitx_B1_for_growth_rates=ex0_B1_coupled, emitx_B1_apply_IBS=ex0_B1_uncoupled,
                        emity_B1_for_growth_rates=ey0_B1_coupled, emity_B1_apply_IBS=ey0_B1_uncoupled,
                        emitx_B2_for_growth_rates=ex0_B2_coupled, emitx_B2_apply_IBS=ex0_B2_uncoupled,
                        emity_B2_for_growth_rates=ey0_B2_coupled, emity_B2_apply_IBS=ey0_B2_uncoupled)

        # vertical: SR only (the IBS result for ey is not used)
        model.SR_model(emity_B1_apply_SR=ey0_B1_uncoupled, emity_B2_apply_SR=ey0_B2_uncoupled)

        model.Elastic_scattering_model()

        if include_coupling:
            model.Coupling_model(emitx_B1=ex0_B1_uncoupled, emity_B1=ey0_B1_uncoupled,
                                 emitx_B2=ex0_B2_uncoupled, emity_B2=ey0_B2_uncoupled)

        if not model.use_emittance_data_x:
            model.current_emitx_B1_uncoupled = model.current_emitx_B1_IBS + model.dexdt1 * model.dt_step
            model.current_emitx_B2_uncoupled = model.current_emitx_B2_IBS + model.dexdt2 * model.dt_step

            model.current_emitx_B1 = model.current_emitx_B1_uncoupled - model.dexy1 * model.Cfactor
            model.current_emitx_B2 = model.current_emitx_B2_uncoupled - model.dexy2 * model.Cfactor

        if not model.use_emittance_data_y:
            model.current_emity_B1_uncoupled = model.current_emity_B1_IBS_SR + model.deydt1 * model.dt_step
            model.current_emity_B2_uncoupled = model.current_emity_B2_IBS_SR + model.deydt2 * model.dt_step

            model.current_emity_B1 = model.current_emity_B1_uncoupled + model.dexy1 * model.Cfactor
            model.current_emity_B2 = model.current_emity_B2_uncoupled + model.dexy2 * model.Cfactor

        model.current_bl_s_B1 = model.current_bl_s_B1_IBS
        model.current_bl_s_B2 = model.current_bl_s_B2_IBS

        if include_extraBU and (not model.use_emittance_data_x) and (not model.use_emittance_data_y):
            model.ExtraBU_model()

        if include_CC_noise and model.include_cc:
            model.CCnoise_model()

        model.Boff_losses_model()

        # --- luminosity and levelling: the shared IP1/5 beta* and crossing, mapped to each IP's planes
        if model.ATLAS_crossing == "V":
            model.current_betax_ip1, model.current_betay_ip1 = sorted([model.current_betax, model.current_betay])
            model.current_xing_ip1_y, model.current_xing_ip1_x = model.current_xing, 0.0
        else:
            model.current_betay_ip1, model.current_betax_ip1 = sorted([model.current_betax, model.current_betay])
            model.current_xing_ip1_x, model.current_xing_ip1_y = model.current_xing, 0.0

        if model.CMS_crossing == "H":
            model.current_betax_ip5, model.current_betay_ip5 = sorted([model.current_betax, model.current_betay],
                                                                      reverse=True)
            model.current_xing_ip5_x, model.current_xing_ip5_y = model.current_xing, 0.0
        else:
            model.current_betay_ip5, model.current_betax_ip5 = sorted([model.current_betax, model.current_betay],
                                                                      reverse=True)
            model.current_xing_ip5_y, model.current_xing_ip5_x = model.current_xing, 0.0

        model.current_lumi_ATLAS, model.current_lumi_CMS = model.compute_CMS_ATLAS_lumi()

        if model.include_lhcb:
            model.current_lumi_LHCB = model.Lumi_integrals(model.number_of_bunches_coll_ip8,
                                                           betax=model.current_betax_ip8,
                                                           betay=model.current_betay_ip8,
                                                           x=model.current_on_sep8_x,
                                                           px=model.current_xing_ip8_x / 2.,
                                                           y=model.current_on_sep8_y,
                                                           py=model.current_xing_ip8_y / 2.,
                                                           verbose=False)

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
            if (model.current_lumi_LHCB > model.level_lumi_ip8) or (
                    model.current_lumi_LHCB < model.level_lumi_ip8
                    - model.lumi_tol_percentage_ip8 / 100.0 * model.level_lumi_ip8):
                model.level_ip8_by_orthogonal_separation()

        model.current_lumi_ATLAS, model.current_lumi_CMS = model.compute_CMS_ATLAS_lumi()
        model.current_pu_ATLAS = model.cmp_pileup(model.current_lumi_ATLAS)
        model.current_pu_CMS = model.cmp_pileup(model.current_lumi_CMS)

        if model.include_lhcb:
            model.current_lumi_LHCB = model.Lumi_integrals(model.number_of_bunches_coll_ip8,
                                                           betax=model.current_betax_ip8,
                                                           betay=model.current_betay_ip8,
                                                           x=model.current_on_sep8_x,
                                                           px=model.current_xing_ip8_x/2.,
                                                           y=model.current_on_sep8_y,
                                                           py=model.current_xing_ip8_y/2., verbose=False)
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
