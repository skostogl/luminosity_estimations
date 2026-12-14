"""The ring: revolution frequency, circumference, RF harmonic, slip factor, energy loss per turn, and the
synchrotron-radiation damping times used when the config gives none.

Optional config section (shown with the defaults, the LHC values the model has always used):

    machine:
      frev_Hz: 11245.5
      circumference_m: 26658.8832
      harmonic: 35640
      slip_factor: 0.0003481167216
      U0_GeV: 5.945310143e-06          # energy loss per turn (protons at 7 TeV)
"""
from dataclasses import dataclass, field, fields, replace

import numpy as np


@dataclass(frozen=True)
class Machine:
    frev_Hz: float
    circumference_m: float
    harmonic: int
    slip_factor: float
    U0_GeV: float
    # proton SR damping times [h] (transverse, longitudinal) per beam energy [GeV]; used only for protons when
    # IBS_SR.tauSRxy_hours / tauSRl_hours are not given
    proton_sr_damping_hours: dict = field(default_factory=dict, compare=False)

    def sr_damping_times_s(self, energy_GeV, species):
        """(transverse, longitudinal) damping times [s] from the table, or (None, None) if the table has no entry.
        Only for protons: for another species the config must give the damping times."""
        if not species.is_proton:
            raise ValueError(f"No synchrotron-radiation damping times for {species.name}: "
                             "set IBS_SR.tauSRxy_hours and IBS_SR.tauSRl_hours in the config")
        for energy, (tau_xy_h, tau_l_h) in self.proton_sr_damping_hours.items():
            if np.isclose(energy_GeV, energy):
                return tau_xy_h*3600.0, tau_l_h*3600.0
        return None, None


LHC = Machine(
    frev_Hz=11245.5,
    circumference_m=26658.8832,
    harmonic=35640,
    slip_factor=0.0003481167216,
    U0_GeV=5.945310143e-06,
    proton_sr_damping_hours={
        6500.0: (64.7, 32.35),
        6800.0: (56.5, 28.25),
        7000.0: (51.8, 25.9),
        450.0: (194970.7772, 97485.38859),
    },
)

SETTINGS = [f.name for f in fields(Machine) if f.name != "proton_sr_damping_hours"]


def from_config(config, species):
    given = (config or {}).get("machine") or {}
    unknown = sorted(set(given) - set(SETTINGS))
    if unknown:
        raise ValueError(f"Unknown machine settings: {unknown}; known: {SETTINGS}")
    if not species.is_proton and "U0_GeV" not in given:
        raise ValueError(f"machine.U0_GeV must be given for {species.name} (the default is for protons at 7 TeV)")
    return replace(LHC, **given)
