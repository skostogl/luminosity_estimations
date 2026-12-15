"""Helpers of example_hllhc_bbb.py, the bunch-by-bunch version of example_hllhc.py.

example_hllhc_bbb.py follows example_hllhc.py step by step; everything that is specific to the bunch-by-bunch run (command-line
options and run files, filling scheme, bunch delays, initial intensity spread, output of the per-bunch results) lives here, so that
the lines of the script that differ from example_hllhc.py are short and marked with "BBB".

Model: lumi_class_bbb.LumiModelBBB (luminosity integral of every bunch pair). Optional: LHC-RFOP-tools for --delay-model detuning.
"""
import sys
import shutil
from pathlib import Path

import numpy as np
# fillingpatterns (bbFunctions) still uses the aliases removed in NumPy 2.0
for _old, _new in (("NaN", np.nan), ("Inf", np.inf)):
    if not hasattr(np, _old):
        setattr(np, _old, _new)
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # the script only saves figures, no window needed
import matplotlib.pyplot as plt
from scipy.constants import c as clight

import filling_scheme_lhc
import full_detuning_bbb

N_SLOTS = 3564


# ---------------------------------------------------------------------------------------------------------------------
# command line: the two arguments of example_hllhc.py plus the bunch-by-bunch options, optionally read from a run file
# ---------------------------------------------------------------------------------------------------------------------
def parse_bbb_args(parser):
    """Adds the bunch-by-bunch options to the parser of example_hllhc.py and parses the command line.
    `config` can also be a run file (YAML with lumi_config, filling_scheme, bunches, n_steps, output_dir, ...): its values become
    the defaults of the options, the command line still overrides them."""
    parser.add_argument("--bunches", default=None,
                        help="'full' = all bunches colliding in IP1/5, or a number N = test with N IP8 collision pairs (up to 2N bunches)")
    parser.add_argument("--full", action="store_true",
                        help="run the whole filling scheme (default: a single filled bunch, to measure the run time)")
    parser.add_argument("--nbunches-test", type=int, default=1,
                        help="number of filled bunches in the test mode (default 1)")
    parser.add_argument("--test-delay-ps", type=float, default=100.0,
                        help="delay of the bunch in the single-bunch test mode [ps]")
    parser.add_argument("--dt-max-ps", type=float, default=100.0,
                        help="the delay goes linearly from -dt_max to +dt_max over the filled bunches (see delay_profile_s)")
    parser.add_argument("--delay-model", choices=["detuning", "linear", "none"], default="none",
                        help="none (default): no delay at all, only the optional initial intensity spread; detuning (optional study): delays from the full-detuning phase modulation of LHC-RFOP-tools, recomputed at every step "
                             "with the bunch intensities of that step; linear: fixed linear profile, see delay_profile_s")
    parser.add_argument("--rfop-dir", type=Path, default=Path(__file__).resolve().parent / "LHC-RFOP-tools" / "full_detuning_injection",
                        help="folder full_detuning_injection of LHC-RFOP-tools (needed for --delay-model detuning)")
    parser.add_argument("--binomial-mu", type=float, default=2.0,
                        help="binomial parameter mu of the bunch line density in the detuning calculation (default 2, as given by the RF team; "
                             "it is the q = 0.6 q-Gaussian used for --q-profile; precalculation_example.py uses 1)")
    parser.add_argument("--rf-bunch-length-factor", type=float, default=None,
                        help="bunch length in the RF convention (4 sigma from the FWHM) / rms-based bunch length of the luminosity model, "
                             "applied to the bunch lengths given to the detuning calculation. Default: derived from a q-Gaussian "
                             "profile with --q-profile (q = 0.6: 1.015 ns rms-based <-> 1.2 ns FWHM-based, factor 1.1821)")
    parser.add_argument("--q-profile", type=float, default=0.6, help="q of the q-Gaussian bunch profile (only used for the factor above)")
    parser.add_argument("--delay-reference", choices=["mean", "raw"], default="mean",
                        help="mean: remove the mean phase of the filled bunches of each beam; raw: keep the output of the package")
    parser.add_argument("--cc-b1-fraction", type=float, default=None,
                        help="fraction of the crab angle on B1 (1 = crabbed, 0 = not crabbed); default: crab_cavities.cc_b1_fraction of the model config")
    parser.add_argument("--cc-b2-fraction", type=float, default=None,
                        help="fraction of the crab angle on B2 (1 = crabbed, 0 = not crabbed); default: crab_cavities.cc_b2_fraction of the model config")
    parser.add_argument("--filling-scheme", type=Path, default=None,
                        help="LPC filling scheme json (e.g. bunchArrays.json); default: the placeholder make_filling_scheme()")
    parser.add_argument("--n-steps", "--max-steps", dest="max_steps", type=int, default=None,
                        help="number of time steps to run (5 min each in the model; default: all steps of the model config)")
    parser.add_argument("--workers", type=int, default=8, help="processes for the luminosity integrals")
    parser.add_argument("--leveling-sample", type=int, default=0,
                        help="default 0: the leveling uses the average over ALL bunches (exact). Optional speed-up: N > 0 computes only N "
                             "bunches (IP8: pairs) in the leveling iterations; all bunches are always computed for the result of every step")
    parser.add_argument("--save-every", type=int, default=10,
                        help="save the results obtained so far to results_partial.parquet every N steps (0: never)")
    parser.add_argument("--initial-intensity-spread-rms", type=float, default=0.0,
                        help="relative bunch-to-bunch RMS spread of the initial intensity (0.03 = 3%%; default: 0)")
    parser.add_argument("--intensity-spread-seed", type=int, default=12345,
                        help="random seed used for the initial bunch-intensity spread")
    parser.add_argument("--stop-after-initialization", action="store_true",
                        help="save/plot the initialized bunch intensities and exit before the luminosity evolution")
    # run file: its values become the defaults, the command line still overrides them
    first, _ = parser.parse_known_args()
    run_file = None
    run_cfg = yaml.safe_load(open(first.config.expanduser()))
    if isinstance(run_cfg, dict) and "lumi_config" in run_cfg:
        run_file = first.config.expanduser().resolve()
        base = run_file.parent

        def path(value):
            return None if value is None else (base / Path(value).expanduser()).resolve()

        keys = {"filling_scheme": path, "output_dir": path, "rfop_dir": path, "n_steps": int, "bunches": str,
                "delay_model": str, "workers": int, "save_every": int, "binomial_mu": float, "q_profile": float,
                "delay_reference": str, "rf_bunch_length_factor": float, "test_delay_ps": float, "dt_max_ps": float,
                "cc_b1_fraction": float, "cc_b2_fraction": float, "leveling_sample": int,
                "initial_intensity_spread_rms": float, "intensity_spread_seed": int,
                "stop_after_initialization": bool}
        defaults = {("max_steps" if k == "n_steps" else k): conv(run_cfg[k]) for k, conv in keys.items() if run_cfg.get(k) is not None}
        unknown = set(run_cfg) - set(keys) - {"lumi_config"}
        if unknown:
            raise ValueError(f"unknown keys in the run file {run_file}: {sorted(unknown)}")
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.run_file = run_file
    if run_file is not None:
        args.config = path(run_cfg["lumi_config"])
    if args.bunches is not None:
        args.full = str(args.bunches).lower() == "full"
        if not args.full:
            args.nbunches_test = int(args.bunches)
    return args


def default_output_name(config_path, args):
    """Name of the default output folder: <config name>_bbb for the full filling scheme, <config name>_bbb_test otherwise."""
    return config_path.stem + ("_bbb" if args.full else "_bbb_test")


def save_run_info(args, config_path, output_dir):
    """Copies the run file and writes the effective runtime configuration (command line included) next to the results."""
    if args.run_file is not None:
        shutil.copy2(args.run_file, output_dir / args.run_file.name)
    # This is essential for seed scans because the copied run YAML contains only its defaults, while each HTCondor job
    # overrides the seed on the command line.
    effective_arguments = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    with open(output_dir / "effective_run_config.yaml", "w") as stream:
        yaml.safe_dump(
            {
                "command_line": list(sys.argv),
                "effective_arguments": effective_arguments,
            },
            stream,
            sort_keys=False,
        )
    print(f"Model config: {config_path}\nFilling scheme: {args.filling_scheme}\nBunches: {'full' if args.full else args.nbunches_test} | "
          f"steps: {args.max_steps if args.max_steps is not None else 'all'} | delay model: {args.delay_model}\nOutput folder: {output_dir}")


# ---------------------------------------------------------------------------------------------------------------------
# filling scheme, bunch delays, initial intensities
# ---------------------------------------------------------------------------------------------------------------------
def make_filling_scheme(n_filled=2760, batch=72, gap=8):
    """PLACEHOLDER filling scheme: array of 3564 slots, 1 = filled, 0 = empty. Replace with the real one."""
    scheme = np.zeros(N_SLOTS, dtype=int)
    slot, filled = 0, 0
    while filled < n_filled:
        n = min(batch, n_filled - filled)
        scheme[slot:slot + n] = 1
        slot += n + gap
        filled += n
    return scheme


def delay_profile_s(filling_scheme, dt_max_ps=100.0):
    """Arrival delay [s] of every filled bunch (same on B1 and B2), in the order of the filled slots.
    Linear from -dt_max to +dt_max over the filled bunches. Replace this function to change the profile."""
    n = int(np.sum(filling_scheme))
    return np.linspace(-dt_max_ps, dt_max_ps, n) * 1e-12


def initial_intensity_distribution(n_bunches, nominal, relative_rms, rng):
    """Positive Gaussian bunch intensities with the requested finite-sample mean and RMS."""
    if relative_rms < 0:
        raise ValueError("initial_intensity_spread_rms must be non-negative")
    if relative_rms == 0 or n_bunches == 1:
        return np.full(n_bunches, nominal, dtype=float)
    standardized = rng.normal(size=n_bunches)
    standardized -= standardized.mean()
    standardized /= np.sqrt(np.mean(standardized**2))
    intensities = nominal * (1.0 + relative_rms * standardized)
    if np.any(intensities <= 0):
        raise ValueError("The requested initial intensity spread generated non-positive bunch intensity")
    return intensities


class BunchByBunch:
    """Everything the bunch-by-bunch run needs around the model: which bunches are run, their delays and initial intensities,
    the IP8 pairs, and the per-bunch histories that are saved with the results."""

    def __init__(self, args, model, time_range):
        self.args = args
        self.n_periods = len(time_range)
        if args.rf_bunch_length_factor is None:
            args.rf_bunch_length_factor = full_detuning_bbb.rf_bunch_length_factor(args.q_profile)
        model.n_workers = args.workers
        if args.cc_b1_fraction is not None:
            model.cc_b1_fraction = args.cc_b1_fraction
        if args.cc_b2_fraction is not None:
            model.cc_b2_fraction = args.cc_b2_fraction
        print(f"Crab cavities: B1 fraction {model.cc_b1_fraction}, B2 fraction {model.cc_b2_fraction} (1 = crabbed, 0 = not crabbed)")

        self.lpc = None  # LPC filling scheme, needed for the IP8 collision pairs
        if args.filling_scheme is not None:
            # bunches colliding in IP1/5 = slots filled in both beams; the few bunches that do not collide there are not run
            self.lpc = filling_scheme_lhc.load_lpc_json(args.filling_scheme)
            self.filling_scheme = self.lpc["ip15"]
            print(f"Filling scheme {self.lpc['name']}: {self.lpc['beam1'].sum()} / {self.lpc['beam2'].sum()} bunches in B1 / B2, "
                  f"{self.filling_scheme.sum()} colliding in IP1/5")
        else:
            self.filling_scheme = make_filling_scheme()
        assert len(self.filling_scheme) == N_SLOTS
        self.delay_calc = None  # FullDetuningDelays, set in setup_model when --delay-model detuning

        delays_full_s = delay_profile_s(self.filling_scheme, dt_max_ps=0.0 if args.delay_model == "none" else args.dt_max_ps)
        self.n_full = int(np.sum(self.filling_scheme))

        if args.full:
            self.filling_run = self.filling_scheme.copy()
            self.delays_s = delays_full_s
        else:
            # test mode: keep only a few bunches (default: one) to measure the run time
            filled_slots = np.where(self.filling_scheme)[0]
            self.filling_run = np.zeros(N_SLOTS, dtype=int)
            if self.lpc is not None:
                # with IP8: run N IP8 collision pairs, i.e. the B1 bunch and its B2 partner (so up to 2N bunches)
                pi, pj = filling_scheme_lhc.ip8_pairs(self.lpc, filled_slots)
                pick = np.round(np.linspace(0, len(pi) - 1, args.nbunches_test)).astype(int)
                sel = np.unique(np.concatenate([pi[pick], pj[pick]]))
            else:
                sel = np.round(np.linspace(0, self.n_full - 1, args.nbunches_test)).astype(int)
            self.filling_run[filled_slots[sel]] = 1
            self.delays_s = delays_full_s[sel] if args.nbunches_test > 1 else np.full(len(sel), args.test_delay_ps * 1e-12)
            if args.delay_model == "none":
                self.delays_s = np.zeros(len(sel))

        self.idx_filled = np.where(self.filling_run)[0]
        self.n_run = len(self.idx_filled)
        print(f"Filling scheme: {self.n_full} filled slots, running with {self.n_run} bunch(es); delays from "
              f"{self.delays_s.min()*1e12:.0f} to {self.delays_s.max()*1e12:.0f} ps")

        rng = np.random.default_rng(args.intensity_spread_seed)
        self.initial_intensity_b1 = initial_intensity_distribution(
            self.n_run, model.init_intensity, args.initial_intensity_spread_rms, rng)
        self.initial_intensity_b2 = initial_intensity_distribution(
            self.n_run, model.init_intensity, args.initial_intensity_spread_rms, rng)

        self.delay_history = []   # delay of every bunch at every step
        self.offset_history = []  # displacement of the B1 and of the B2 bunch at the IP and their relative offset [um], every bunch, every step

    # -- data frame of the model: one array of 3564 slots per time step ------------------------------------------------
    def per_slot(self, value):
        # data arrays have one entry per slot of the ring; the model picks the filled ones with idx_b1/idx_b2
        return [np.where(self.filling_run > 0, value, 0.0) for i in range(self.n_periods)]

    def per_slot_bunch_values(self, values):
        """Map one value per simulated bunch to the corresponding RF slots."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_run,):
            raise ValueError(f"Expected {self.n_run} bunch values, got shape {values.shape}")
        slot_values = np.zeros(N_SLOTS, dtype=float)
        slot_values[self.idx_filled] = values
        return [slot_values.copy() for _ in range(self.n_periods)]

    # -- before model.initialize ----------------------------------------------------------------------------------------
    def setup_model(self, model):
        args, idx_filled, n_run, lpc = self.args, self.idx_filled, self.n_run, self.lpc
        # every filled bunch collides in IP1/5 with the bunch in the same slot of the other beam
        model.idx_b1 = idx_filled
        model.idx_b2 = idx_filled
        model.number_of_bunches = n_run
        if args.delay_model == "detuning":
            beam_patterns = (lpc["beam1"], lpc["beam2"]) if lpc is not None else (self.filling_scheme, self.filling_scheme)
            self.delay_calc = full_detuning_bbb.FullDetuningDelays(beam_patterns[0], beam_patterns[1], args.rfop_dir,
                                                                   voltage_total=model.VRF_V, mu=args.binomial_mu,
                                                                   reference=args.delay_reference)
            inten0 = np.full(n_run, model.init_intensity)
            bl0 = np.full(n_run, model.init_bunch_length_s * args.rf_bunch_length_factor)
            self.delays_b1_0 = self.delay_calc.delays_s(1, idx_filled, inten0, bl0)
            self.delays_b2_0 = self.delay_calc.delays_s(2, idx_filled, inten0, bl0)
            print(f"Full-detuning delays at the start (V = {model.VRF_V/1e6:.0f} MV, mu = {args.binomial_mu}, bunch length {model.init_bunch_length_s*args.rf_bunch_length_factor*1e9:.3f} ns in the RF convention): "
                  f"B1 {self.delays_b1_0.min()*1e12:.0f} .. {self.delays_b1_0.max()*1e12:.0f} ps, B2 {self.delays_b2_0.min()*1e12:.0f} .. {self.delays_b2_0.max()*1e12:.0f} ps")
        else:
            self.delays_b1_0 = self.delays_b2_0 = self.delays_s
        model.bunch_delay_b1_s, model.bunch_delay_b2_s = self.delays_b1_0, self.delays_b2_0
        model.bunch_delay_s = self.delays_s
        if lpc is not None:
            # IP8: pairs (B1 bunch i, B2 partner j) among the bunches that are run; the model needs their slots and their number
            ip8_i, ip8_j = filling_scheme_lhc.ip8_pairs(lpc, idx_filled)
            model.ip8_pairs = (ip8_i, ip8_j)
            model.idx_b1_coll_ip8 = idx_filled[ip8_i]
            model.idx_b2_coll_ip8 = idx_filled[ip8_j]
            model.number_of_bunches_coll_ip8 = len(ip8_i)
            # the IP8 luminosity cap (level_lumi_ip8) is a total: scale it with the number of pairs that are run
            n_ip8_full = len(filling_scheme_lhc.ip8_pairs(lpc, np.where(self.filling_scheme)[0])[0])
            model.level_lumi_ip8 = model.level_lumi_ip8 * len(ip8_i) / n_ip8_full
            print(f"IP8: {len(ip8_i)} collision pairs among the {n_run} bunches that are run (full ring: {n_ip8_full})")
            assert len(ip8_i) > 0 and len(ip8_i) != n_run, "need IP8 pairs, and a number different from the IP1/5 bunches"
        else:
            model.include_lhcb = False  # no filling scheme json: no IP8 pairs

    # -- after model.initialize -----------------------------------------------------------------------------------------
    def after_initialize(self, model):
        model.leveling_sample = self.args.leveling_sample
        # the IP1/5 luminosity pairs bunch i of B1 with bunch i of B2: this needs the same slots in both beams
        assert np.array_equal(model.idx_b1_coll_ip15, model.idx_b2_coll_ip15), "B1 and B2 colliding slots in IP1/5 differ"

    def stop_after_initialization(self, model, output_dir):
        """Saves and plots the initialized bunch intensities and exits (--stop-after-initialization)."""
        args, idx_filled = self.args, self.idx_filled
        # initialize_t0 transfers the first row of df_init to the actual arrays used by the simulation.
        model.current_time = 0
        model.initialize_t0(bunch_family="coll")
        initialized_b1 = np.asarray(model.current_inten_B1, dtype=float)
        initialized_b2 = np.asarray(model.current_inten_B2, dtype=float)
        nominal = float(model.init_intensity)

        def relative_rms(values):
            return float(np.std(values) / np.mean(values))

        print("\nInitialized bunch-intensity statistics:")
        for beam, values in (("B1", initialized_b1), ("B2", initialized_b2)):
            print(
                f"  {beam}: N={len(values)}, mean={np.mean(values):.6e}, "
                f"RMS/mean={100*relative_rms(values):.4f}%, "
                f"min={np.min(values):.6e}, max={np.max(values):.6e}"
            )

        intensity_table = pd.DataFrame({
            "rf_slot": idx_filled,
            "intensity_B1": initialized_b1,
            "intensity_B2": initialized_b2,
        })
        intensity_table.to_csv(output_dir / "initial_bunch_intensities.csv", index=False)
        np.savez(
            output_dir / "initial_bunch_intensities.npz",
            rf_slot=idx_filled,
            intensity_B1=initialized_b1,
            intensity_B2=initialized_b2,
            nominal_intensity=nominal,
            requested_relative_rms=args.initial_intensity_spread_rms,
            seed=args.intensity_spread_seed,
        )

        deviation_b1_percent = 100.0 * (initialized_b1 / nominal - 1.0)
        deviation_b2_percent = 100.0 * (initialized_b2 / nominal - 1.0)
        fig, ax = plt.subplots(figsize=(10, 7))
        bins = np.linspace(
            min(deviation_b1_percent.min(), deviation_b2_percent.min()),
            max(deviation_b1_percent.max(), deviation_b2_percent.max()),
            41,
        )
        ax.hist(deviation_b1_percent, bins=bins, color="tab:blue", alpha=0.58, label="B1")
        ax.hist(deviation_b2_percent, bins=bins, color="tab:red", alpha=0.58, label="B2")
        ax.axvline(0.0, color="black", lw=1.2, label="Mean")
        ax.set_xlabel("Bunch intensity deviation [%]")
        ax.set_ylabel("Number of bunches")
        absolute_rms = nominal * args.initial_intensity_spread_rms
        ax.text(
            0.025, 0.965,
            f"Mean = {nominal:.2e} ppb\n"
            f"RMS = {100*args.initial_intensity_spread_rms:.1f}% "
            f"= {absolute_rms:.2e} ppb",
            transform=ax.transAxes, va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="0.75", alpha=0.9),
        )
        ax.grid(alpha=0.25)
        ax.legend()
        figure_path = output_dir / "initial_bunch_intensity_histogram.png"
        fig.savefig(figure_path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {figure_path}")
        print("Stopping after initialization as requested; no luminosity-evolution step was run.")
        raise SystemExit(0)

    # -- inside the time loop -------------------------------------------------------------------------------------------
    def update_bunch_delays(self, model, step):
        """Arrival delay [s] of the B1 bunch and of the B2 bunch of every colliding pair at this time step.

        Called once per step, right after the burn-off, so the intensities are the ones used for the luminosity of this step.
        Returns (delay_b1, delay_b2), two arrays with one entry per bunch, in the order of the bunch arrays of the model
        (model.idx_b1_coll_ip15 / idx_b2_coll_ip15, i.e. the filled slots in increasing order).

        --delay-model detuning: the full-detuning phase modulation of each beam (LHC-RFOP-tools, precalculation) for the current
        intensities and bunch lengths of all bunches, divided by the 400 MHz angular frequency. Like precalculation_example.py, but at
        every step: the modulation is proportional to the bunch intensity and inversely proportional to the cavity voltage.
        --delay-model linear: the fixed profile of delay_profile_s on both beams.
        """
        if self.delay_calc is None:
            return self.delays_s, self.delays_s
        dt1 = self.delay_calc.delays_s(1, model.idx_b1_coll_ip15, model.current_inten_B1, model.current_bl_s_B1 * self.args.rf_bunch_length_factor)
        dt2 = self.delay_calc.delays_s(2, model.idx_b2_coll_ip15, model.current_inten_B2, model.current_bl_s_B2 * self.args.rf_bunch_length_factor)
        return dt1, dt2

    def update_delays(self, model, step):
        """Updates the phase (delay) of every bunch for this step, with the intensities of this step, and records the history."""
        n_bunches = model.number_of_bunches_coll_ip15
        # update the phase (delay) of every bunch for this step, with the intensities of this step
        dt_b1, dt_b2 = (np.asarray(x, dtype=float) for x in self.update_bunch_delays(model, step))
        assert dt_b1.shape == dt_b2.shape == (n_bunches,), f"update_bunch_delays must return two arrays of {n_bunches} delays"
        model.bunch_delay_b1_s, model.bunch_delay_b2_s = dt_b1, dt_b2
        self.delay_history.append(np.array([dt_b1, dt_b2]))

        # displacement of each bunch at the IP in the crossing plane, from the crab kick of its phase (same formula as the luminosity integral):
        # delta_i = (V/E) sin(phase_i) = crab_angle * c / omega * sin(omega * dt_i), omega = 2 pi 400 MHz (the crab frequency of the model)
        crab = model.ccx_ip1 + model.ccy_ip1
        omega_cc = 2.0 * np.pi * 400e6
        off1 = model.cc_b1_fraction * crab * clight / omega_cc * np.sin(omega_cc * dt_b1) * 1e6
        off2 = model.cc_b2_fraction * crab * clight / omega_cc * np.sin(omega_cc * dt_b2) * 1e6
        self.offset_history.append(np.array([off1, off2, off1 - off2]))

    def report_step(self, model, step, n_steps, step_start, start_time, output_dir):
        """Progress message of this step (also written to progress.txt) and, every --save-every steps, the partial results."""
        import time
        tm = model.timing
        done = step + 1
        elapsed = time.time() - start_time
        # rough: the first steps are the slowest (leveling), so this overestimates the remaining time
        message = (f"[{done}/{n_steps}] step {step}: {time.time()-step_start:.0f} s | elapsed {elapsed/60:.1f} min, "
                   f"remaining ~{elapsed/done*(n_steps-done)/60:.0f} min (rough) | mean PU {np.mean(model.current_pu_ATLAS):.1f}, "
                   f"beta* {model.current_betax:.3f} | integrals {tm['integrals']}")
        if not self.args.quiet:
            print(message, flush=True)
        (output_dir / "progress.txt").write_text(message + "\n")
        if self.args.save_every and done % self.args.save_every == 0:
            partial = model.dump_to_df().iloc[:done].copy()
            partial["bunch_delay_b1_s"] = [d[0] for d in self.delay_history]
            partial["bunch_delay_b2_s"] = [d[1] for d in self.delay_history]
            partial.to_parquet(output_dir / "results_partial.parquet")

    # -- after the time loop --------------------------------------------------------------------------------------------
    def results(self, model, n_steps):
        """Results of the steps that were run, with the per-bunch delays and IP offsets added."""
        results = model.dump_to_df().iloc[:n_steps].copy()
        results["bunch_delay_b1_s"] = [d[0] for d in self.delay_history[:n_steps]]
        results["bunch_delay_b2_s"] = [d[1] for d in self.delay_history[:n_steps]]
        results["ip15_offset_b1_um"] = [o[0] for o in self.offset_history[:n_steps]]
        results["ip15_offset_b2_um"] = [o[1] for o in self.offset_history[:n_steps]]
        results["ip15_offset_rel_um"] = [o[2] for o in self.offset_history[:n_steps]]
        return results

    def save_arrays(self, output_dir):
        np.save(output_dir / "filling_scheme_run.npy", self.filling_run)
        np.save(output_dir / "bunch_delay_initial_s.npy", np.array([self.delays_b1_0, self.delays_b2_0]))  # (2, bunches)
        np.save(output_dir / "bunch_delay_history_s.npy", np.array(self.delay_history))                    # (steps, 2, bunches)
        np.save(output_dir / "ip15_offset_history_um.npy", np.array(self.offset_history))                  # (steps, [B1, B2, B1-B2], bunches)
