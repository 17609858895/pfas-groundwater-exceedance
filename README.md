# Concentration-specific PFAS exceedance in U.S. groundwater

Core analysis code for *Occurrence maps rank, concentrations calibrate: national PFAS benchmark exceedance in U.S. groundwater*.

The repository contains the well-level analysis, censored-concentration learners, nested comparisons, threshold-coherent ensemble, adjusted-association analyses, national prediction, and public-water-system evaluation. It includes the quantitative figure builders. Raw data, fitted models, result arrays, manuscript files, and the decorative workflow illustration are not included.

## Environment and quick checks

The recorded analysis environment was Python 3.12.3. Exact installed package versions are in `requirements.txt`. A fresh environment can be created with:

```bash
python -m venv .venv
# Activate the environment using the command appropriate to your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --list
python run.py --stage build binary --dry-run
```

The software checks use small synthetic fixtures to check concentration bounds, score eligibility, finite Tobit probabilities, convex weights, and decreasing rearrangement. They do not reproduce the study's empirical results. The release was syntax-checked and these checks were run without retraining the study or copying its raw data into the repository.

## Obtain the public inputs

Download the inputs from their original providers. Some USGS downloads may require normal browser access. No credentials or download bypasses are supplied.

1. **USGS groundwater release:** [doi:10.5066/P93RXTKJ](https://doi.org/10.5066/P93RXTKJ), accompanying [Tokranov et al., Science (2024)](https://doi.org/10.1126/science.ado6638). Obtain `env.csv`, `env_mdls.csv`, `wells.csv`, and the national model archive containing the training predictors, original occurrence grids, and public/domestic-depth covariates. The analysis uses released well identifiers; it does not recover withheld well coordinates.
2. **EPA UCMR 5:** use the [official occurrence-data page](https://www.epa.gov/dwucmr/occurrence-data-unregulated-contaminant-monitoring-rule) and its occurrence-data text-file ZIP. The study used the release associated with the **July 2026 Data Summary**. The EPA web page describes the final dataset's release as August 2026; this differs from the summary document's month. The required text files are `UCMR5_All.txt`, `UCMR5_AddtlDataElem.txt`, and `UCMR5_ZIPCodes.txt`.
3. **Census ZCTA points:** obtain the [2020 national ZCTA Gazetteer ZIP](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_zcta_national.zip), containing `2020_Gaz_zcta_national.txt`.

The input ZIP fingerprints used for the analysis are SHA-256 `313c88a247ab41c7e0c5da9487241a96f1cb03418c79db50261d6e4e74158f2a` for the EPA UCMR 5 archive (13,531,598 bytes) and `335402fb16b41303a3760f8956d2af005bbd6919b8dc6f4a96048af0005957a6` for the Census archive (998,037 bytes). These identify the inputs independently of the summary month or subsequent provider updates.

The preparation command stages only explicitly supplied downloads. It refuses to overwrite existing files and performs no network requests:

```bash
python scripts/prepare_data.py --usgs-directory /path/to/usgs-csvs --model-archive /path/to/national_pfas_gw.zip --ucmr5-archive /path/to/ucmr5-occurrence-data.zip --zcta-archive /path/to/2020_Gaz_zcta_national.zip
```

The model archive is kept as `national_pfas_gw.zip`. Its training table is placed in `data_extracted/training_data.csv`; the preparation script accepts an archive containing either that CSV or the equivalent workbook. National rasters are read directly from the ZIP by stage `rasters`. All downloaded/prepared data and results are excluded by `.gitignore`.

## Run the analyses

Stages are explicit; invoking `run.py` without a stage does not start training. Run from the repository root. The following order reconstructs the two ensembles and their comparison:

```bash
python run.py --stage build
python run.py --stage binary baselines ensembles associations checks
python run.py --stage rasters
python run.py --stage maps-censored external-censored
python run.py --stage maps-coherent external-coherent
python run.py --stage interpretation comparison
python run.py --stage recalibration location-shift
python run.py --stage threshold-maps single-index shift-external
python run.py --stage figures
```

Nested model comparisons and full national grids are computationally intensive. The scripts retain the study's process/thread settings; review those settings for your hardware before the full run. Tree-based results can vary with package/platform differences despite fixed seeds. The pinned environment records the evaluated local environment, rather than a claim of bitwise agreement on every platform.

`run.py --list` maps stage names to their script entry points. Individual benchmark scripts also accept target names such as `Q_reg`, `PFOA`, `PFOS`, and `sum_det`; the ensemble script additionally supports its documented target/split specification. Results are written under `results/` and `tables/`, and figures under `figures/`.

The original `07_national_maps.py` is retained as the slower full-grid censored-ensemble engine. The stage runner instead uses `07b_national_maps_fast.py` for both ensembles, with separate `maps_sl2`/`maps` and `_sl2`/unsuffixed summaries. Each map run regenerates its own maps to avoid reusing the other ensemble's surface. The external script accepts matching map-directory and output-suffix arguments. These portability adaptations are described in [docs/adaptations.md](docs/adaptations.md).

## Ranking and probability scale

Five stages separate the spatial ranking carried by an occurrence score from the benchmark-specific probability scale:

- `recalibration` (`14_occurrence_recalibration.py`): occurrence classifiers fitted to the published binary response are recalibrated at every concentration threshold on the outer folds of the ensemble comparison (`results/occ_recal_*`).
- `location-shift` (`17_location_shift.py`): network-grouped out-of-fold occurrence scores are calibrated at 10–15 thresholds per target, and the calibration intercepts and slopes are related to the logarithm of the threshold with network-cluster bootstrap intervals (`results/location_shift_*`).
- `threshold-maps` (`15_threshold_hotspots.py`): the coherent ensemble refitted to all wells is evaluated at five quotient thresholds on every second row and column of the public-depth grid, with rank correlations, top-decile overlap and the upper-decile quotient (`results/maps/threshold_*`, `results/threshold_*`). The fitted model is cached in `results/models/` with `cloudpickle`.
- `single-index` (`16_single_index_external.py`): an occurrence classifier refitted to all wells is mapped nationally and calibrated to `Q >= 1` with well concentrations only; the `evaluate` step scores it with the UCMR 5 cohort (`results/single_index_*`).
- `shift-external` (`18_shift_external.py`): the `Q >= 1` well calibration is shifted along the threshold axis and evaluated against UCMR 5 outcomes at `Q >= 1`, `2.5` and `5`, with direct well calibration and the coherent-ensemble lattice for comparison (`results/shift_external*`).

Run `recalibration` after `ensembles`, `threshold-maps` after `rasters`, and the two external stages after `external-coherent`, `external-censored` and `threshold-maps`.

## Outcome and interpretation boundaries

- The principal quotient is `Q = max(PFOA/4, PFOS/4, PFHxS/10, PFNA/10)` with concentrations in ng/L. It represents four concentration benchmarks and excludes HFPO-DA and the mixture hazard index. A separate broader binary flag happens to coincide with `Q >= 1` in the analyzed observations.
- A threshold outcome is resolved positive when its lower concentration bound is at least the threshold, resolved negative when its upper bound is below it, and otherwise unresolved. The discrete threshold-averaged Brier score uses resolved observations, equal weight per threshold, and no inverse-censoring weights.
- The detected-PFAS-sum response is an auxiliary surrogate. It is not a censoring interval for the true total concentration and does not implement chemical-list-specific sum standards.
- The censored library uses direct interval likelihoods for Tobit/AFT learners and geometric-midpoint approximations for partially resolved intervals in survival learners. The hybrid's signed constraints apply to its tree residual, not its unrestricted linear backbone.
- Network-grouped validation withholds released monitoring-network labels. It is not geographic distance-buffer validation. The separate exploratory binary stacks choose their members using the corresponding aggregate outer-fold ranking.
- The coherent ensemble is ordered on a specified threshold grid. Per-threshold members use their nearest fitted threshold for extra queries; rearrangement operates on the fitted/query union. It is not a smooth, globally calibrated continuous concentration distribution.
- The adjusted urban, source-distance, and age contrasts are observational. Their standard errors treat wells as independent; they do not account for monitoring-network clustering.
- External positivity means any reported sample from any eligible facility reached a four-compound benchmark. `GW, untreated` is retained as a legacy output-table key; eligibility actually means groundwater-only facilities **without a reported selected PFAS-capable treatment code**. It is not proof of untreated water. ZIP service areas are not source-well coordinates, and sample maxima are not regulatory running-annual-average compliance determinations.
- The external data were examined during development and model selection. The comparison is retrospective. Shared-event and independent-facility count calculations are scenarios, not guaranteed statistical bounds.
- National summaries use a seeded 5% Bernoulli sample of valid cells; the principal Q maps use the full nominal 1-km grid. Population calculations allocate groundwater users by general population density and are scenarios, not measured numbers of exposed consumers. The 107.0/37.3 million category totals follow [Johnson et al. (2022)](https://doi.org/10.1016/j.scitotenv.2021.150618).

## Figures and licensing

The portable plotting helpers contain the project palette and all required local style functions. The figure builders follow the layout of the initial release; the panels added to the article's Figures 2, 6 and 8 plot the CSV outputs of the stages listed under *Ranking and probability scale*. No user-specific skill installation or absolute path is needed. Quantitative figure data come from the analyses above. Figure 1's decorative image is replaced by a simple vector workflow; this does not change its data panels. No manuscript-authoring scripts, private contact details, external-library code copies, model pickles, or generated figures are distributed.

The MIT license applies to this repository's code/documentation only. Cite the original USGS, EPA, Census, and scientific sources and follow their terms for downloaded data. No third-party data are relicensed by this repository.
