"""The state of each beam during the fill.

LumiModel keeps one BeamState per beam in model.beams = [b1, b2]. The old attribute names (current_inten_B1,
current_emitx_B2_uncoupled, ...) are properties that read and write these fields, so existing code and scripts
work unchanged.
"""
from dataclasses import dataclass


@dataclass
class BeamState:
    """Values are per bunch (arrays) or averaged (scalars), as the model was initialized."""
    intensity: object = None           # protons per bunch
    emitx: object = None               # normalized emittance [um], with coupling
    emity: object = None
    emitx_uncoupled: object = None     # normalized emittance [um], without coupling
    emity_uncoupled: object = None
    bl_s: object = None                # bunch length (4 sigma) [s]


# old attribute name (with {beam} = 1 or 2) -> BeamState field
LEGACY_NAMES = {
    "current_inten_B{beam}": "intensity",
    "current_emitx_B{beam}": "emitx",
    "current_emity_B{beam}": "emity",
    "current_emitx_B{beam}_uncoupled": "emitx_uncoupled",
    "current_emity_B{beam}_uncoupled": "emity_uncoupled",
    "current_bl_s_B{beam}": "bl_s",
}


def _beam_property(index, name):
    def get(model):
        return getattr(model.beams[index], name)

    def set_(model, value):
        setattr(model.beams[index], name, value)

    return property(get, set_, doc=f"model.beams[{index}].{name}")


def add_legacy_properties(cls):
    """Class decorator: the old per-beam attribute names as properties on model.beams."""
    for pattern, name in LEGACY_NAMES.items():
        for index in (0, 1):
            setattr(cls, pattern.format(beam=index + 1), _beam_property(index, name))
    return cls
