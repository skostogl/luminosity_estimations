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
python3 -m unittest discover -s tests -v              # quick checks, a few seconds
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
