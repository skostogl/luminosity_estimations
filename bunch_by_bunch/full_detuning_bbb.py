"""Bunch-by-bunch full-detuning phase modulation at every time step, from LHC-RFOP-tools (full_detuning_injection/precalculation).

Same physics as FullDetuningCollision.generate_full_detuning_modulation of that package, for the bunch intensities and lengths
of the current step:
    slot-by-slot RF beam current  I_i = N_i * u(bunch length_i, mu)    (binomial line density, 400 MHz component)
    phase modulation              phi(slot) = - f_detuning * cumsum(I - <I>) / <I> * (10 * 2 pi / omega_rf)
                                   with f_detuning = - 0.5 * omega_rf * (R/Q) / V_antenna * <I>
                                  (= 10 pi (R/Q) / V_antenna * cumsum(I - <I>), linear in the intensities, 1/V_antenna)
The RF beam current is linear in the bunch intensity, so the unit-intensity current u is computed once (cached) per bunch length
instead of integrating every slot at every step; the result is identical to the package (checked in the notebook/tests).

The package is used as it is (its folder is added to sys.path); nothing of it is modified.
"""
import sys
from pathlib import Path

import numpy as np


class FullDetuningDelays:
    def __init__(self, beam1_pattern, beam2_pattern, rfop_dir, voltage_total=16e6, n_cavities=8, mu=1.0,
                 r_over_q=45.0, reference="mean"):
        """
        beam1_pattern, beam2_pattern: filling of the whole ring, 3564 slots, 1 = filled.
        rfop_dir: folder 'full_detuning_injection' of LHC-RFOP-tools (contains the package 'precalculation').
        voltage_total: total 400 MHz RF voltage [V]; the antenna voltage per cavity is voltage_total / n_cavities.
        reference: 'mean' removes the mean phase of the filled bunches of each beam (the beam phase loop locks the average to the
                   reference, so only the modulation along the train matters), 'raw' keeps the output of the package.
        """
        sys.path.insert(0, str(Path(rfop_dir).resolve()))
        from precalculation import beam_current, phase_modulation
        from precalculation.full_detuning_sequence import FullDetuningCollision

        self._beam_current, self._phase_modulation = beam_current, phase_modulation
        self.omega_rf = FullDetuningCollision.omega_rf
        self.patterns = {1: np.asarray(beam1_pattern, dtype=int), 2: np.asarray(beam2_pattern, dtype=int)}
        self.v_antenna = voltage_total / n_cavities
        self.mu, self.r_over_q, self.reference = mu, r_over_q, reference
        self._unit_current = {}

    def unit_current(self, bunch_length):
        """|RF beam current| of one bunch of intensity 1 and the given 4-sigma length [s] (cached)."""
        key = round(float(bunch_length), 15)
        if key not in self._unit_current:
            # integrate at a realistic intensity (the integrals of the package use absolute tolerances, so a unit intensity is
            # integrated less accurately), the current is exactly linear in the intensity
            n_ref = 1e11
            self._unit_current[key] = np.abs(self._beam_current.single_slot_rf_beam_current(
                key, n_ref, self.mu, self.omega_rf, 0, 10)) / n_ref
        return self._unit_current[key]

    def phase_modulation_rad(self, beam, intensity_slots, bunch_length_slots):
        """Phase modulation [rad] of every slot of the ring for per-slot intensities and bunch lengths (arrays of 3564)."""
        pattern = self.patterns[beam]
        current = np.zeros(len(pattern))
        for bl in np.unique(np.round(bunch_length_slots[pattern == 1], 15)):
            sel = (pattern == 1) & (np.round(bunch_length_slots, 15) == bl)
            current[sel] = intensity_slots[sel] * self.unit_current(bl)
        return self._phase_modulation.full_detuning_phase_modulation(
            current, self.v_antenna, self.omega_rf, sampling_ratio=10, r_over_q=self.r_over_q, correction_factor=1)

    def delays_s(self, beam, slots, intensity, bunch_length):
        """Delay [s] of the bunches in `slots` (intensities and 4-sigma lengths given for those bunches).

        The bunches of the beam that are not in `slots` (not modeled) get the average intensity and bunch length of the ones that are.
        """
        pattern = self.patterns[beam]
        n_slots = len(pattern)
        inten = np.where(pattern == 1, np.mean(intensity), 0.0)
        bl = np.where(pattern == 1, np.mean(bunch_length), np.mean(bunch_length))
        inten[slots] = intensity
        bl[slots] = bunch_length
        phase = self.phase_modulation_rad(beam, inten, bl)
        if self.reference == "mean":
            phase = phase - np.mean(phase[pattern == 1])
        return phase[slots] / self.omega_rf


def rf_bunch_length_factor(q=0.6):
    """(4-sigma length defined from the FWHM, as the package wants it) / (4 rms of the bunch) for a q-Gaussian profile.

    q-Gaussian f(x) ~ [1 - (1-q) beta x^2]^(1/(1-q)): rms^2 = 1/(beta (5-3q)), half maximum at x^2 = (1 - 2^(q-1)) / ((1-q) beta),
    so FWHM/rms = 2 sqrt((1 - 2^(q-1)) (5-3q) / (1-q)); the package turns the 4-sigma input into a FWHM with the Gaussian ratio 2 sqrt(2 ln 2).
    q = 1 (Gaussian) gives 1. q = 0.6 gives 1.1821, i.e. 1.015 ns rms-based <-> 1.2 ns FWHM-based.
    """
    gauss = 2.0 * np.sqrt(2.0 * np.log(2.0))
    if abs(q - 1.0) < 1e-9:
        return 1.0
    return 2.0 * np.sqrt((1.0 - 2.0 ** (q - 1.0)) * (5.0 - 3.0 * q) / (1.0 - q)) / gauss
