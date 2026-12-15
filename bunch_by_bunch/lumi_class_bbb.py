"""Bunch-by-bunch version of LumiModel.

The only change with respect to lumi_class.LumiModel is the luminosity integral: Lumi_integrals returns an *array*, one
value per colliding bunch, instead of one value for an average bunch. Everything else in the model (IBS, synchrotron
radiation, burn-off, leveling, ...) already works element-wise on per-bunch arrays.

Convention: the returned array is  number_of_bunches * L_i  (L_i = luminosity of bunch pair i alone), so that
  np.mean(current_lumi_ATLAS)  = total luminosity of the ring   (used by the leveling),
  current_lumi_ATLAS / nb      = luminosity of each bunch        (used by the pileup, burn-off, elastic scattering).

Each bunch pair i has an arrival delay on B1 and on B2: bunch_delay_b1_s[i], bunch_delay_b2_s[i] [s] (if only bunch_delay_s is
set, it is used for both beams). They become the crab cavity phases
  phase_B1 = +2 pi f_crab dt1,  phase_B2 = -2 pi f_crab dt2     (see bbb_lumi.py for the sign convention).
With equal delays on both beams and both beams crabbed the offsets cancel to first order; the offset is ~ theta_crab c (dt1 - dt2).

Sampled mode (speed): the leveling asks for the average luminosity many times in a row. With use_sample = True and
leveling_sample = m > 0, only m randomly chosen bunches (fixed seed) are computed in IP1/5 (and m pairs in IP8) and the others get
their average, so that np.mean is the sample mean. Outside the leveling (use_sample = False) all bunches are computed.

IP8: set ip8_pairs = (i, j) (see filling_scheme_lhc.ip8_pairs): B1 bunch i collides with B2 bunch j. The IP8 luminosity
array has one entry per pair, = number_of_bunches_coll_ip8 * L_pair (same convention as IP1/5, with number_of_bunches_coll_ip8 =
number of pairs), and the burn-off of each bunch includes the IP8 luminosity of the pair it belongs to. No crab cavities in IP8.
"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.constants import c as clight

import lumi_class
import bbb_lumi


class LumiModelBBB(lumi_class.LumiModel):
    bunch_delay_s = None     # array, one delay [s] per colliding bunch, same order as idx_b1_coll_ip15, used for both beams
    bunch_delay_b1_s = None  # delay of the B1 bunch of every pair [s] (overrides bunch_delay_s for B1)
    bunch_delay_b2_s = None  # delay of the B2 bunch of every pair [s] (overrides bunch_delay_s for B2)
    n_workers = 8
    leveling_sample = 0   # number of bunches (pairs in IP8) used in the sampled mode; 0 = always all bunches
    use_sample = False    # switch the sampled mode on / off
    ip8_pairs = None      # (i, j): index arrays, B1 bunch i collides in IP8 with B2 bunch j (indices in the IP1/5 bunch arrays)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool = None
        self.timing = dict(calls=0, integrals=0, seconds=0.0)

    def _sample(self, n, tag):
        """Indices of the sampled bunches (fixed seed, sorted), or None when the sampled mode is off or n is small."""
        m = self.leveling_sample
        if not (self.use_sample and m and m < n):
            return None
        cache = self.__dict__.setdefault("_sample_cache", {})
        if (tag, n, m) not in cache:
            cache[(tag, n, m)] = np.sort(np.random.default_rng(0).choice(n, size=m, replace=False))
        return cache[(tag, n, m)]

    def _map(self, kws):
        if len(kws) == 1 or self.n_workers <= 1:
            return [bbb_lumi.luminosity_from_kwargs(k) for k in kws]
        if self._pool is None:
            # 'fork': the example script has no __main__ guard, 'spawn' (default on macOS) would re-run it in every worker
            self._pool = ProcessPoolExecutor(max_workers=self.n_workers, mp_context=multiprocessing.get_context("fork"))
        chunk = max(1, len(kws) // (4 * self.n_workers))
        return list(self._pool.map(bbb_lumi.luminosity_from_kwargs, kws, chunksize=chunk))

    def Lumi_integrals(self, number_of_bunches, betax=0, betay=0, x=0, px=0, y=0, py=0, ccx=0, ccy=0, ccrf=400e6,
                       verbose=False, emit=None, flag="lumi"):
        dt1 = self.bunch_delay_b1_s if self.bunch_delay_b1_s is not None else self.bunch_delay_s
        dt2 = self.bunch_delay_b2_s if self.bunch_delay_b2_s is not None else self.bunch_delay_s
        if dt1 is None or dt2 is None or flag != "lumi":
            return super().Lumi_integrals(number_of_bunches, betax=betax, betay=betay, x=x, px=px, y=y, py=py, ccx=ccx,
                                          ccy=ccy, ccrf=ccrf, verbose=verbose, emit=emit, flag=flag)
        n = len(dt1)
        if len(np.atleast_1d(self.current_inten_B1)) != n or len(dt2) != n:
            raise NotImplementedError("the bunch arrays do not have one entry per colliding bunch of IP1/5")
        is_ip8 = (self.ip8_pairs is not None and number_of_bunches == len(self.ip8_pairs[0]) and number_of_bunches != n)
        if number_of_bunches != n and not is_ip8:
            raise NotImplementedError("number_of_bunches matches neither the bunches of IP1/5 nor the IP8 pairs")
        if is_ip8:
            return self._lumi_ip8(number_of_bunches, betax, betay, x, px, y, py, emit)

        ccvx = ccx * self.En * 1e9 / (2.0 * np.pi) / ccrf * clight  # same as LumiModel.Lumi_integrals with R12 = 1
        ccvy = ccy * self.En * 1e9 / (2.0 * np.pi) / ccrf * clight
        self.ccvx, self.ccvy = ccvx, ccvy
        w = 2.0 * np.pi * ccrf
        E = self.En * 1e9

        if emit is None:
            ex1, ex2, ey1, ey2 = self.current_emitx_B1, self.current_emitx_B2, self.current_emity_B1, self.current_emity_B2
        else:
            ex1 = ex2 = ey1 = ey2 = np.full(n, emit)

        kws = []
        sample = self._sample(n, "ip15")
        for i in (range(n) if sample is None else sample):
            ph1, ph2 = w * dt1[i], -w * dt2[i]
            kws.append(dict(
                f=self.frev, nb=1, N1=self.current_inten_B1[i], N2=self.current_inten_B2[i],
                x_1=x, x_2=-x, y_1=y, y_2=-y, px_1=px, px_2=-px, py_1=py, py_2=-py,
                energy_tot1=E, energy_tot2=E,
                epsilon_x1=ex1[i], epsilon_x2=ex2[i], epsilon_y1=ey1[i], epsilon_y2=ey2[i],
                sigma_z1=self.current_bl_s_B1[i] / 4.0 * clight, sigma_z2=self.current_bl_s_B2[i] / 4.0 * clight,
                beta_x1=betax, beta_x2=betax, beta_y1=betay, beta_y2=betay,
                CC_V_x_1=self.cc_b1_fraction * ccvx, CC_f_x_1=ccrf, CC_phase_x_1=ph1,
                CC_V_x_2=-self.cc_b2_fraction * ccvx, CC_f_x_2=ccrf, CC_phase_x_2=ph2,
                CC_V_y_1=self.cc_b1_fraction * ccvy, CC_f_y_1=ccrf, CC_phase_y_1=ph1,
                CC_V_y_2=-self.cc_b2_fraction * ccvy, CC_f_y_2=ccrf, CC_phase_y_2=ph2,
                R12_1=1, R22_1=0, R34_1=1, R44_1=0, R12_2=1, R22_2=0, R34_2=1, R44_2=0,
                sigma_integration=3,
            ))
        t0 = time.time()
        L = np.array(self._map(kws))
        self.timing["calls"] += 1
        self.timing["integrals"] += len(kws)
        self.timing["seconds"] += time.time() - t0
        if sample is not None:
            full = np.full(n, L.mean())
            full[sample] = L
            L = full
        return number_of_bunches * L

    def _lumi_ip8(self, number_of_bunches, betax, betay, x, px, y, py, emit=None):
        """number_of_bunches * L_pair for every IP8 collision pair (B1 bunch i, B2 bunch j). No crab cavities, no delay."""
        i, j = self.ip8_pairs
        E = self.En * 1e9
        kws = []
        sample = self._sample(len(i), "ip8")
        pairs = list(zip(i, j)) if sample is None else [(i[k], j[k]) for k in sample]
        for a, b in pairs:
            e1 = (self.current_emitx_B1[a], self.current_emity_B1[a])
            e2 = (self.current_emitx_B2[b], self.current_emity_B2[b])
            if emit is not None:
                e1 = e2 = (emit, emit)
            kws.append(dict(
                f=self.frev, nb=1, N1=self.current_inten_B1[a], N2=self.current_inten_B2[b],
                x_1=x, x_2=-x, y_1=y, y_2=-y, px_1=px, px_2=-px, py_1=py, py_2=-py,
                energy_tot1=E, energy_tot2=E,
                epsilon_x1=e1[0], epsilon_x2=e2[0], epsilon_y1=e1[1], epsilon_y2=e2[1],
                sigma_z1=self.current_bl_s_B1[a] / 4.0 * clight, sigma_z2=self.current_bl_s_B2[b] / 4.0 * clight,
                beta_x1=betax, beta_x2=betax, beta_y1=betay, beta_y2=betay,
                R12_1=1, R22_1=0, R34_1=1, R44_1=0, R12_2=1, R22_2=0, R34_2=1, R44_2=0,
                sigma_integration=3,
            ))
        t0 = time.time()
        L = np.array(self._map(kws))
        self.timing["calls"] += 1
        self.timing["integrals"] += len(kws)
        self.timing["seconds"] += time.time() - t0
        if sample is not None:
            full = np.full(len(i), L.mean())
            full[sample] = L
            L = full
        return number_of_bunches * L

    def Boff_losses_model(self, verbose=False):
        """Burn-off with the luminosity of each bunch: IP1 + IP5 (same slot in B1 and B2) and, if on, the IP8 pair it belongs to."""
        n = self.number_of_bunches_coll_ip15
        lumi15 = self.current_lumi_ATLAS / n + self.current_lumi_CMS / n
        lumi_b1, lumi_b2 = np.array(lumi15, dtype=float), np.array(lumi15, dtype=float)
        if self.include_lhcb and self.ip8_pairs is not None:
            i, j = self.ip8_pairs
            per_pair = np.asarray(self.current_lumi_LHCB) / self.number_of_bunches_coll_ip8
            lumi_b1[i] += per_pair
            lumi_b2[j] += per_pair
        tau1 = self.current_inten_B1 / (self.sigmaBOff_losses * lumi_b1)
        tau2 = self.current_inten_B2 / (self.sigmaBOff_losses * lumi_b2)
        self.current_inten_B1 = self.current_inten_B1 / (1.0 + self.dt_step / tau1)
        self.current_inten_B2 = self.current_inten_B2 / (1.0 + self.dt_step / tau2)
