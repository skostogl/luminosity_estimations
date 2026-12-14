"""Beam evolution over one time step: the physics processes as plain functions, combined by evolve_beams() in a fixed
order (today's order). The growth rates use the start-of-step emittances.

The physics itself is in the LumiModel methods (IBS_model, SR_model, ...); these functions only say which values
each process gets and how the results are combined.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class StartOfStep:
    """Emittances at the start of the step, with coupling (for the growth rates) and without (to apply them)."""
    ex_B1: object
    ey_B1: object
    ex_B2: object
    ey_B2: object
    ex_B1_uncoupled: object
    ey_B1_uncoupled: object
    ex_B2_uncoupled: object
    ey_B2_uncoupled: object

    @classmethod
    def of(cls, model):
        return cls(model.current_emitx_B1, model.current_emity_B1, model.current_emitx_B2, model.current_emity_B2,
                   model.current_emitx_B1_uncoupled, model.current_emity_B1_uncoupled,
                   model.current_emitx_B2_uncoupled, model.current_emity_B2_uncoupled)


def measured_emittances(model):
    """With use_emittance_data_x/y, take this step's emittance (and bunch length) from the data, and no extra
    blow-up in that plane."""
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


def ibs(model, start):
    """IBS (with radiation damping in x and z): sets current_emitx_B*_IBS and current_bl_s_B*_IBS."""
    model.IBS_model(emitx_B1_for_growth_rates=start.ex_B1, emitx_B1_apply_IBS=start.ex_B1_uncoupled,
                    emity_B1_for_growth_rates=start.ey_B1, emity_B1_apply_IBS=start.ey_B1_uncoupled,
                    emitx_B2_for_growth_rates=start.ex_B2, emitx_B2_apply_IBS=start.ex_B2_uncoupled,
                    emity_B2_for_growth_rates=start.ey_B2, emity_B2_apply_IBS=start.ey_B2_uncoupled)


def vertical_radiation(model, start):
    """Vertical: SR damping only (the IBS result for ey is not used): sets current_emity_B*_IBS_SR."""
    model.SR_model(emity_B1_apply_SR=start.ey_B1_uncoupled, emity_B2_apply_SR=start.ey_B2_uncoupled)


def elastic_scattering(model):
    model.Elastic_scattering_model()


def coupling(model, start):
    model.Coupling_model(emitx_B1=start.ex_B1_uncoupled, emity_B1=start.ey_B1_uncoupled,
                         emitx_B2=start.ex_B2_uncoupled, emity_B2=start.ey_B2_uncoupled)


def combine_emittances(model):
    """New emittances: IBS/SR result + elastic scattering, then the coupling transfer between the planes; new
    bunch length from IBS. Planes with measured emittances are left as the data set them."""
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


def extra_blowup(model):
    """Extra emittance growth (ex_extra, ey_extra); only without measured emittances."""
    if (not model.use_emittance_data_x) and (not model.use_emittance_data_y):
        model.ExtraBU_model()


def crab_cavity_noise(model):
    if model.include_cc:
        model.CCnoise_model()


def burn_off(model):
    """Intensity loss from the luminosity of the previous step in every IP (see ip.burn_off_luminosity)."""
    model.Boff_losses_model()


def evolve_beams(model, settings):
    """One time step of beam evolution. settings: the 'processes' config section (simulation.process_settings)."""
    start = StartOfStep.of(model)
    measured_emittances(model)
    ibs(model, start)
    vertical_radiation(model, start)
    elastic_scattering(model)
    if settings["coupling"]:
        coupling(model, start)
    combine_emittances(model)
    if settings["extra_blowup"]:
        extra_blowup(model)
    if settings["crab_cavity_noise"]:
        crab_cavity_noise(model)
    burn_off(model)
