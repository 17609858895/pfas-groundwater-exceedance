# Release adaptations

The numerical learners, target definitions, thresholds, seeds, cross-validation settings, and scoring rules are copied from the study scripts. This release adds only the following portability/orchestration changes:

- The repository root is inferred from each script's relative location. Required output directories are created before use.
- `prepare_data.py` stages files the reader has downloaded from the original providers. It does not download anything, accepts only the required named archive entries, and refuses to overwrite existing files.
- `07b_national_maps_fast.py --ensemble censored` uses the 11-member censored library and writes `_sl2` summaries and `maps_sl2`. Its default uses the 15-member coherent library and writes the primary summaries and `maps`. Each run regenerates its selected full-resolution maps.
- `10_ucmr5_validation.py` accepts `--map-directory` and `--suffix` to evaluate each ensemble separately. The original output-table labels are retained because the figure builders consume them; their scientific meaning is explained in the README.
- `summarize_benchmarks.py` extracts the same eight-setting AUC-regret and relative-Brier calculations from the numerical figure builder, so that the summary can be produced without plotting.
- `plot_style.py` makes the required project style and eight-color palette self-contained. The original local installation-path dependency is removed.
- Figure 1 uses an ordinary vector workflow in place of the decorative illustration. Quantitative panel calculations are retained. Figure compilation, Word formatting, citation fields, and document-control scripts are outside this code-only release.
- `run.py` exposes an explicit stage list and a dry-run mode. Nothing starts a complete research run implicitly.
- Stages `recalibration`, `location-shift`, `threshold-maps`, `single-index` and `shift-external` run scripts 14–18 copied from the study. They create their output directories before use; the two external stages read the staged UCMR 5 and Census files only in their `evaluate` steps. `15_threshold_hotspots.py` caches the full-data coherent ensemble with `cloudpickle`, which is added to `requirements.txt`.

The code was checked with Python 3.12.3 and the versions in `requirements.txt`. Syntax, import, synthetic model/interval checks, and command-line entry points were tested. The full nested benchmark, national raster predictions, and external evaluation were not rerun when preparing the public release; scripts 14–18 were added on 2026-11-20 with the same checks. Downloading the original inputs and running the listed stages is required to reproduce empirical outputs.
