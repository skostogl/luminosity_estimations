# Luminosity estimations

Install once, from the repository folder; the code is then importable from any
folder:

```bash
pip install -e .              # numpy, scipy, pandas, numba, pyyaml, matplotlib, pyarrow
pip install -e ".[filling]"   # + fillingpatterns, for compute_filling_scheme: true
pip install -e ".[xsuite]"    # + xtrack and xibs, for SR/IBS from a collider model
```

Run an HL-LHC luminosity estimate by passing the YAML configuration file:

```bash
python3 example_hllhc.py config_2041.yaml
```

Results are written to `outputs/config_2041/`. The output folder contains a
copy of the configuration, `results.parquet`, and the generated plots.

To select a different folder:

```bash
python3 example_hllhc.py config_2041.yaml --output-dir /path/to/results
```

After `pip install -e .` the same run is also `lumimodel run config_2041.yaml`, and
from Python:

```python
from lumimodel import run_fill
model, results = run_fill("config_2041.yaml")   # results: one row per time step
```

The code is in the `lumimodel` package:

| Module | Content |
|---|---|
| `simulation.py` | `run_fill()`: the fill loop, one time step after the other |
| `processes.py` | beam evolution in one step: IBS, SR, elastic scattering, coupling, blow-up, crab noise, burn-off |
| `ip.py` | the IPs: IP1/5 pair with shared beta* and crossing, IP8; burn-off sums over the IPs |
| `schedule.py` | cryo step, crab-cavity ramp, IBS lookup-table switch |
| `initial.py` | starting beam data from the config (or measured data for a replay) |
| `species.py`, `machine.py`, `state.py` | particle species, ring constants, state of each beam |
| `model.py` | `LumiModel`: the physics of each process, optics, levelling, results |
| `luminosity/integrals.py` | luminosity integrals and luminous-region profiles |
| `outputs.py`, `plotting.py` | `results.parquet`, plots, performance numbers |

The old module names `lumi_class`, `lumi_integrals` and `useful_tools` still
work. Two optional config sections hold the scenario choices that used to be
fixed in `example_hllhc.py`; leaving them out keeps today's values:

```yaml
schedule:
  cryo_step_lumi: 2.5e+38            # target during the cryo step; applied if the final target is >= this
  cryo_step_hold_min: 10
  cryo_step_ramp_end_min: 20
  crab_ramp_min_target_lumi: 4.0e+38 # crab ramp only if the final target is above this
  crab_ramp_end_min: 20
  ibs_table_switch: true             # switch the IBS lookup table at beta* = ibs_table_switch_beta_m
  ibs_table_switch_beta_m: 0.15
processes:
  coupling: true
  extra_blowup: true
  crab_cavity_noise: true
```

The particle species and the ring constants (until now hard-coded for protons in
the LHC) are also optional sections, with today's values as defaults:

```yaml
species: proton                    # or {name: ..., charge: ..., mass_GeV: ...}
machine:
  frev_Hz: 11245.5
  circumference_m: 26658.8832
  harmonic: 35640
  slip_factor: 0.0003481167216
  U0_GeV: 5.945310143e-06          # energy loss per turn, protons at 7 TeV
```

For a species other than protons, `machine.U0_GeV` and the damping times
(`IBS_SR.tauSRxy_hours`, `tauSRl_hours`) must be given: the built-in values are
for protons. The luminosity integrals still use the proton mass, so ion
luminosities are not trustworthy yet.

## Per-bunch mode

By default the model follows one averaged bunch. With

```yaml
filling_scheme:
  bunch_by_bunch: true
  idx_b1: [0, 894, 1788]      # filled slots of each beam (0..3563)
  idx_b2: [0, 894, 1788]
```

it follows every filled bunch of each beam. The head-on pairs in each IP come
from the filled slots (`lumimodel/filling.py`, same slot conventions as
`fillingpatterns`: IP8 pairs B1 slot i with B2 slot i - 894). The luminosity
is computed per colliding pair, and each bunch loses intensity (burn-off) and
gains emittance (elastic scattering) from its own collisions only. In the
averaged mode every bunch gets the averaged IP8 burn-off.

Each pair's luminosity is scaled to the whole machine with
`number_of_bunches_coll_ip15` / `_ip8`, as in the averaged mode, so the IP
luminosity, and the levelling, use the mean over the pairs. A few bunches can
therefore stand for a full machine. To simulate the full filling scheme, list
every filled slot and set the bunch counts to match. With identical bunches
that all collide in the same IPs, the per-bunch mode gives the averaged-mode
results (checked by the tests).

The cost grows with the number of pairs: every luminosity evaluation runs one
integral per pair (about 2 ms each). A full 2748-bunch fill of
`config_2041` takes about 4-5 hours in one process. To integrate the pairs in
several processes, set

```yaml
filling_scheme:
  workers: 8                  # default 1
```

or pass `--workers 8` on the command line. The results are identical; on an
8-core machine the full-scheme fill runs about 5 times faster (roughly an hour).

Outputs: `results.parquet` and the plots 1-5 use the mean over the bunches
(pairs), in the averaged-mode layout; `results_per_bunch.parquet` has one value
per bunch (beam columns, ordered by slot) or per pair (IP columns, ordered by
B1 slot); `bunches.parquet` gives each bunch's slot and pair positions;
`per_bunch.png` shows intensity, emittance and luminosity per bunch.

## Speed

The luminosity integrals hand scipy compiled integrands (`scipy.LowLevelCallable`)
instead of Python functions. The results are identical and a fill runs several
times faster. Numba caches its compiled functions in `__pycache__/`, so only the
first run after a change compiles them. To compare against the previous
Python integrands, set `LUMI_COMPILED_INTEGRANDS=0`:

```bash
LUMI_COMPILED_INTEGRANDS=0 python3 example_hllhc.py config_2041.yaml
```

## Tests

```bash
python3 -m unittest discover -s tests -v              # quick checks, about a minute
RUN_SLOW=1 python3 -m unittest discover -s tests -v   # also whole fills, ~10 minutes
```

The slow tests run 20 steps of `config_2041`, `config_2030`, `config_2041_nocc`
and a flat-optics variant, and require `results.parquet` to match
`tests/golden/` exactly (except the wall-clock `time`). They also run 2 steps of
every config in the repository. A change that is meant to change the results
regenerates the golden files with `python3 tests/make_golden.py` and records in
its commit message what moved and by how much.

## Peak luminosity scans

`scan_peak_lumi.py` evaluates the luminosity integrator of `lumi_class.LumiModel`
at a fixed beam state (no time evolution, no levelling) to compare optics,
crossing angles and crab cavity settings:

```bash
python3 scan_peak_lumi.py --config config_2036.yaml
```

Intensity, emittance, bunch length and number of bunches come from the
configuration unless given with `--intensity`, `--emittance-um`,
`--bunch-length-s` and `--bunches`. The crossing angle and crab cavities are in
the horizontal plane. By default the crossing angle follows a constant
long-range separation (`--lr-sep-sigma`, 10 sigma); `--xing-urad` fixes it
instead. The crab angle (`--crab-urad`, -190 urad) is capped at the crossing
angle unless `--no-crab-clip` is given. `python3 scan_peak_lumi.py --help`
lists the scan ranges and the remaining options.

Results are written to `outputs/peak_lumi_scan_<config name>/`:

- `peak_lumi_vs_sigmax*.png`, `scan.csv`: luminosity vs sigma*_x, one curve per
  sigma*_y (HL-LHC, HL-LHC without crab, LHC reference)
- `peak_lumi_vs_betax*.png`, `scan_beta.csv`: luminosity vs beta*_x, one curve per
  beta*_x/beta*_y, with the effective Piwinski angle
- `peak_lumi_vs_betax_betay<N>cm.png`, `scan_fixed_betay.csv`: luminosity and
  angles vs beta*_x at fixed beta*_y (both beams crabbed, B1 only, no crab)
- `peak_lumi_map_betax_xing_betay<N>cm*.png`, `scan_map_betax_xing.csv`:
  luminosity vs beta*_x and half crossing angle at fixed beta*_y, with
  long-range separation and Piwinski angle contours
- `peak_lumi_map*.png`, `scan_map.csv`: luminosity vs beta*_x/beta*_y and half
  crossing angle at constant long-range separation
- `scan_parameters.json`: the beam parameters and scan ranges used
