# Fleet repair analysis · v16.1

## Reproduce the analysis

Extract the ZIP and run the commands below from the `code` directory. The runner prepares the cohorts, creates the study splits, fits the models, runs the resampling analyses and writes numerical results. The full run includes repeated model fits and a local multiprocess Flower experiment. Allow substantial time and disk space for the working directory.

1. Download the SCANIA Component X training files. Place `train_tte.csv`, `train_specifications.csv` and `train_operational_readouts.csv` in `data/scania/`. [SCANIA Component X](https://doi.org/10.5878/jvb5-d390)
2. Place `data_Q4_2025.zip`, `data_Q1_2026.zip` and `data_Q2_2026.zip` in `data/backblaze/`. Keep the quarterly archives zipped. [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)
3. Install the locked Python environment and start the run.

```sh
uv sync --locked --extra flower
uv run --locked --extra flower python scripts/reproduce_paper.py --work ../fleet-run
```

An existing `Desktop/ress/data` workspace, including a OneDrive Desktop, is detected automatically. Use its `scania` and `backblaze` folders when present. For files stored elsewhere, set `scania_raw` and `backblaze_raw` in `config.local.toml` to their directory paths.

Choose an empty working directory outside the extracted code. Run the same command again to resume after the last completed stage. Use `--list` to print the numbered stages or `--stop-after N` to run through stage N. Input and source checksums are generated locally.

## Find the results

| Analysis | Location under the working directory |
| --- | --- |
| Capture contrasts, quota curves, ranking and fallback comparisons, fleet intervals, design calibration and Flower execution | `results/tables/` |
| Supplement A.1 development feature and list-size comparison | `results/tables/drive_development_features.csv` |
| Supplement G.4 calibration on the selected drive list | `results/tables/drive_list_calibration.json` |
| Development truck capture with full inputs, configuration only and their paired difference | `scania_prepared/eval/dryrun/K10_timing/results.json` |
| Supplement C multiplicity bounds and E.5 calendar sensitivities | `results/tables/supplement_c_family_bounds.csv` and `results/tables/calendar_sensitivity.json` |
| Table 3 truck ranking arms and paired contrasts | `scania_prepared/eval/results_eval/` |
| Table 3 design-cluster uncertainty | `code/lib/design_resampling/out/` |
| Table 6 log-normal and Weibull fits for both populations | `results/model_form/` |
| Additional sensitivity, resampling and validation outputs | The corresponding analysis folder under `code/lib/`, in `out/` |

Supplement A.1 reports the 2% within-fold list for each development feature set. The original list calculation applied 2% of the full cohort in each fold, selecting about 10% overall. The feature comparison script keeps that calculation as a diagnostic alongside the within-fold list. The evaluation analysis uses the smaller feature set.

The drive-list calibration forms the 2% list again in each of 1,000 fixed-model draws (resampled within data center, seed 3). The represented-model drive ranking uses 200 draws.

Once the first four stages finish, run `uv run jupyter lab ../fleet-run/code/notebooks` from the extracted code directory. The working copies of the notebooks use the prepared data from that run. Notebooks 01 and 02 use the public datasets. Notebooks 03 and 04 use synthetic examples.
