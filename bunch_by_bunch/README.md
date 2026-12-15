# Bunch-by-bunch version

`example_hllhc_bbb.py` (this folder; it imports `lumi_class`, `useful_tools`, ... from the parent folder) is `example_hllhc.py` with the luminosity of every bunch pair computed separately
(`lumi_class_bbb.LumiModelBBB`, `initialize(..., bbb_or_avg="bbb")`). The lines that differ from `example_hllhc.py` are
marked with `BBB`; everything bunch-by-bunch specific (options, filling scheme, bunch delays, initial intensity spread,
per-bunch results) is in `bbb_tools.py`.

```bash
# run from the main folder (the lookup tables are found relative to the working directory, as for example_hllhc.py)
# short test: 6 IP8 collision pairs, 2 time steps, 3% rms spread of the initial bunch intensities
python3 bunch_by_bunch/example_hllhc_bbb.py config_2032.yaml --bunches 6 --n-steps 2 --delay-model none \
    --filling-scheme <LPC filling scheme json> --initial-intensity-spread-rms 0.03

# or with a run file (see bbb_run_intensity_spread_example.yaml); command-line options override its values
python3 bunch_by_bunch/example_hllhc_bbb.py bunch_by_bunch/bbb_run_intensity_spread_example.yaml
```

Useful options: `--bunches full|N`, `--n-steps`, `--delay-model none|linear|detuning`, `--cc-b1-fraction`,
`--cc-b2-fraction`, `--initial-intensity-spread-rms`, `--intensity-spread-seed`, `--stop-after-initialization`,
`--workers`. Without `--filling-scheme` a placeholder scheme is used and IP8 is switched off.
The default is `--delay-model none`: no bunch delays, so the example only studies the bunch-by-bunch spread of the initial
intensity (`--initial-intensity-spread-rms`). The RF full-detuning study is optional: `--delay-model detuning` needs the
LHC-RFOP-tools (`full_detuning_injection`), which are not part of this repository (`--rfop-dir`); `--delay-model linear` uses a
fixed linear delay profile.

The output folder contains `results.parquet` (every per-bunch quantity is an array with one entry per bunch),
`bunch_delay_*`/`ip15_offset_*` histories and the evolution plots with the bunch-by-bunch spread.

