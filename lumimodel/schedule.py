"""Scenario choices that change over the fill: the cryo step (luminosity target), the crab-cavity ramp and the
switch of the IBS lookup table. Each threshold is a config value with today's number as the default.

Optional config section (shown with the defaults):

    schedule:
      cryo_step_lumi: 2.5e+38            # target during the cryo step [Hz/m^2]; applied if the final target is >= this
      cryo_step_hold_min: 10             # hold at cryo_step_lumi until this time [min]
      cryo_step_ramp_end_min: 20         # then ramp linearly, reaching the final target at this time [min]
      crab_ramp_min_target_lumi: 4.0e+38 # crab ramp only if the final target is above this [Hz/m^2]
      crab_ramp_end_min: 20              # crab angle ramps linearly from 0, reaching the full angle at this time [min]
      ibs_table_switch: true             # switch the IBS lookup table when beta* reaches ibs_table_switch_beta_m
      ibs_table_switch_beta_m: 0.15
"""
from dataclasses import dataclass

import numpy as np

DEFAULTS = {
    "cryo_step_lumi": 2.5e38,
    "cryo_step_hold_min": 10,
    "cryo_step_ramp_end_min": 20,
    "crab_ramp_min_target_lumi": 4e+38,
    "crab_ramp_end_min": 20,
    "ibs_table_switch": True,
    "ibs_table_switch_beta_m": 0.15,
}


def settings(config):
    """The schedule settings: the config's optional 'schedule' section on top of the defaults."""
    given = (config or {}).get("schedule") or {}
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown schedule settings: {unknown}; known: {sorted(DEFAULTS)}")
    return {**DEFAULTS, **given}


@dataclass
class Schedule:
    """Per-step values, one entry per time step."""
    cryo_step: bool              # the luminosity target follows lumi_target
    crab_ramp: bool
    level_lumi_final: float      # the final IP1/5 luminosity target
    lumi_target: np.ndarray      # IP1/5 luminosity target per step (used if cryo_step)
    crab_angle: np.ndarray       # half crab angle per step [rad]
    time_s: np.ndarray


def build(model, settings):
    """The schedule for the fill of an initialized LumiModel (after initialize(), which sets the targets)."""
    if model.level_lumi_ip1 < settings["cryo_step_lumi"]:
        flag_cryo_step = False
        flag_crab_ramp = False
    else:
        flag_cryo_step = True
        flag_crab_ramp = True

    level_lumi_final = model.level_lumi_ip1
    if level_lumi_final <= settings["crab_ramp_min_target_lumi"]:
        flag_crab_ramp = False

    time_s = np.arange(0, model.steps)*model.dt_step

    # cryo step: hold at cryo_step_lumi, then ramp linearly to the final target
    if flag_cryo_step:
        hold_s = settings["cryo_step_hold_min"]*60
        cryo_lumi = np.array([level_lumi_final for i in time_s])

        x = np.array([hold_s, settings["cryo_step_ramp_end_min"]*60])
        y = np.array([settings["cryo_step_lumi"], level_lumi_final])

        slope, intercept = np.polyfit(x, y, 1)

        def linear_function(x):
            return slope * x + intercept

        for counter, mytime in enumerate(time_s):
            if mytime <= hold_s:
                cryo_lumi[counter] = settings["cryo_step_lumi"]
            else:
                if linear_function(mytime) <= level_lumi_final:
                    cryo_lumi[counter] = linear_function(mytime)
                else:
                    continue
    else:
        cryo_lumi = np.array([model.level_lumi_ip1 for i in time_s])

    # crab ramp: from 0 to the full crab angle (ccx_ip1 in the config)
    if flag_crab_ramp and model.include_cc:
        target = model.ccx_ip1
        crab_angle = np.array([target for i in time_s])
        x = np.array([0, settings["crab_ramp_end_min"]*60])
        y = np.array([0, target])

        slope, intercept = np.polyfit(x, y, 1)

        def linear_function(x):
            return slope * x + intercept

        for counter, mytime in enumerate(time_s):
            if linear_function(mytime) >= target:
                crab_angle[counter] = linear_function(mytime)
            else:
                continue
    else:
        # NB: without the ramp the crab angle is 0 for the whole fill (today's behaviour)
        crab_angle = np.array([0 for i in time_s])

    return Schedule(cryo_step=flag_cryo_step, crab_ramp=flag_crab_ramp, level_lumi_final=level_lumi_final,
                    lumi_target=cryo_lumi, crab_angle=crab_angle, time_s=time_s)


def plot(schedule):
    """The luminosity target and crab angle over the first 30 min (the figures example_hllhc.py used to draw)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(schedule.time_s/60.0, schedule.lumi_target/1e38)
    ax[0].set_ylabel("Luminosity [$10^{34}$ Hz/cm$^2$]")
    ax[1].plot(schedule.time_s/60.0, schedule.crab_angle*1e6)
    ax[1].set_ylabel("Half Crab angle [urad]")
    ax[1].set_xlabel("Time [min]")
    ax[1].set_xlim(0, 30)
    for a in ax:
        a.grid()
    return fig, ax
