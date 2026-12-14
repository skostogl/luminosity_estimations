"""The particle species of a beam: charge, mass and the Lorentz factor from the energy.

The energy in the config (energy_GeV) is the energy per charge, as the LHC quotes it (6.8 Z TeV for ions), so
gamma = energy_GeV * charge / mass_GeV, with mass_GeV the mass of the whole particle.

Optional config section; leaving it out means protons:

    species: proton
or
    species:
      name: Pb208
      charge: 82
      mass_GeV: 193.6872729
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Species:
    name: str
    charge: int        # Z
    mass_GeV: float    # rest mass of the whole particle

    def gamma(self, energy_per_charge_GeV):
        return energy_per_charge_GeV * self.charge / self.mass_GeV

    @property
    def is_proton(self):
        return self.name == "proton"


# NB: 0.93828 is the value the model has always used for gamma. The luminosity integrals (Particle) use
# 0.93827208816 GeV; the difference (8e-8 relative) is a known item, kept for identical results.
PROTON = Species(name="proton", charge=1, mass_GeV=0.93828)

PRESETS = {"proton": PROTON}


def from_config(config):
    given = (config or {}).get("species")
    if given is None:
        return PROTON
    if isinstance(given, str):
        if given not in PRESETS:
            raise ValueError(f"Unknown species {given!r}; known: {sorted(PRESETS)}, or give name, charge, mass_GeV")
        return PRESETS[given]
    unknown = sorted(set(given) - {"name", "charge", "mass_GeV"})
    if unknown:
        raise ValueError(f"Unknown species settings: {unknown}; known: ['charge', 'mass_GeV', 'name']")
    base = PRESETS.get(given.get("name"))
    if base is None and not {"name", "charge", "mass_GeV"} <= set(given):
        raise ValueError("A species that is not a preset needs name, charge and mass_GeV")
    fields = {"name": base.name, "charge": base.charge, "mass_GeV": base.mass_GeV} if base else {}
    fields.update(given)
    return Species(name=str(fields["name"]), charge=int(fields["charge"]), mass_GeV=float(fields["mass_GeV"]))
