# Wearable freezing-of-gait detection scored as a device would deliver it

Training and evaluation code for the Article
*Why accurate freezing-of-gait detectors rarely cue in time: analysis of seven wearable datasets*
(Wu et al., submitted to The Lancet Digital Health).

The detectors are trained on seven public datasets. The recordings are not redistributed here.
This page says where to download each dataset, how to point the code at it, which script to run, and what each saved file in `data/` contains.

## Layout

| Folder | Contents |
|---|---|
| `code/common/` | recording loaders, feature extraction, the alarm rule and the measures shared by every analysis |
| `code/training/` | the detectors, each fitted with leave-one-subject-out validation |
| `code/evaluation/` | statistics on the fitted detectors: confidence intervals, tests, per-patient thresholds, burden, sensor sites, activity context |
| `data/` | the output we obtained from these scripts: run logs (`.log`), result tables (`.txt`) and result arrays (`.npz`) |

## 1. Install

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

`torch` and `momentfm` are needed only for the pretrained-model and deep-learning arms. `pyarrow` is needed only for `fog_freeliving.py`. `run_kaggle_winner.py` needs TensorFlow in its own environment.

## 2. Download the recordings

| Cohort | Source | Variable | The variable points to |
|---|---|---|---|
| Daphnet | Bächlin et al. 2010, UCI Machine Learning Repository, "Daphnet Freezing of Gait" | `FOG_DAPHNET` | the folder `dataset_fog_release/dataset`, which holds `S01R01.txt` and the other recordings |
| Turning-in-place | Ribeiro de Souza et al. 2022, figshare 14984667 | `FOG_TURNING` | the folder `IMU`, which holds `SUB01_1.txt` and the other recordings |
| FoG-STAR | Borzì et al. 2025, Zenodo 17838806 | `FOG_FOGSTAR` | the file `sensor_data.csv` |
| Zhang | Zhang et al. 2022, Mendeley Data 10.17632/r8gmbtv7w2.3 | `FOG_ZHANG` | the folder `Filtered Data`, which holds one folder per participant (`001`, `002`, ...) with `task_*.txt` files |
| tdcsFOG and deFOG | Salomon et al. 2024, Zenodo 10959560 (the Kaggle tlvmc competition release) | `FOG_KAGGLE` | the folder `Competition Dataset`, which holds `tdcsfog_metadata.csv`, `defog_metadata.csv` and `train/tdcsfog`, `train/defog` |
| WearGait-PD | Synapse syn52540892 (registration required) | `FOG_WEARGAIT` | the folder holding the per-task CSV recordings (`NLS002_SelfPace.csv`, ...) |

Two analyses need more files from the tdcsFOG and deFOG release, in the same `Competition Dataset` folder.
The contest scripts read `public/`, `private/`, `official solution.csv` and the two `overlapping ... test files.txt` lists.
`fog_freeliving.py` reads `unlabeled/*.parquet`.

WearGait-PD is downloaded with your own Synapse account. Keep the access token in your shell and never in this repository.

## 3. Point the code at the recordings

```bash
export FOG_DAPHNET=/path/to/daphnet/dataset_fog_release/dataset
export FOG_TURNING=/path/to/figshare_14984667/IMU
export FOG_FOGSTAR=/path/to/fogstar/sensor_data.csv
export FOG_ZHANG="/path/to/zhang/Filtered Data"
export FOG_KAGGLE="/path/to/tlvmc/Competition Dataset"
export FOG_WEARGAIT=/path/to/weargait-pd/csv
export FOG_CODE=/path/to/this/repository/data
```

`FOG_CODE` is the folder where the stage scripts write their results and where the pretrained-model embeddings are read from. Set it to this repository's `data/` folder.
The defaults written in the scripts are the paths of the workstation the analysis was run on. They will not exist on your machine, so set all seven variables.

A script can be started from any folder. It finds the other code folders and `data/` from its own location.

## 4. Run

Each script trains with leave-one-subject-out validation and writes its result into `data/`, replacing the copy stored here.
Scripts that print their result are redirected into the file named in the last column.

### Six single-accelerometer cohorts

| Analysis | Command | Writes into `data/` |
|---|---|---|
| Magnitude features against per-axis features, one cohort | `python code/training/fog_stageK.py daphnet > data/stageK.log` | `stageK_results.npz`, `stageK.log` |
| The same on all six cohorts | `python code/training/fog_stageK6.py > data/stageK6.log` | `stageK6_results.npz`, `stageK6.log` |
| Bootstrap confidence intervals and tests (Table 2, appendix S6) | `python code/evaluation/fog_stats.py > data/stats_axis.log` | `stats_axis.npz`, `stats_axis.log` |
| Per-patient thresholds and calibration length (Figure 3, appendix S7) | `python code/evaluation/fog_personal_fa.py` | `personal_fa.npz`, `personal_fa.log` |
| Window-level and onset-aligned AUROC (Table 2, appendix S8) | `python code/evaluation/fog_auroc.py > data/auroc_ci.log`, then `python code/evaluation/fog_fairauc.py` | `auroc_ci.npz`, `auroc_ci.log`, `fairauc.npz` |
| Reported against delivered, per cohort (Figure 1) | `python code/evaluation/fog_newpaper_results.py` | `newpaper.npz` |
| Detector latency per episode (Figure 6) | `python code/evaluation/fog_button_cache.py` | `button_cache.npz` |
| Pre-onset training target (appendix S12) | `python code/training/fog_predict_sixcohort.py daphnet turning fogstar zhang tdcsfog defog` | `predict_six_<cohort>.txt`, `predict_six_<cohort>.npz` |
| Detection by freezing type, tdcsFOG and deFOG (appendix S13) | `python code/evaluation/fog_context_fogtype.py` | `context_fogtype.txt`, `context_fogtype.npz` |
| Free-living ambulation exposure (appendix S10) | `python code/evaluation/fog_freeliving.py > data/freeliving.log` | `freeliving.log` |

### Pretrained model and deep-learning arms

These arms read one embedding file per cohort, `<cohort>_anticip_emb_small.npz`, from `FOG_CODE`.
`extract_anticip_multi.py` writes the files for Zhang, tdcsFOG and deFOG into the folder it is started from:

```bash
cd data
python ../code/common/extract_anticip_multi.py zhang tdcsfog defog
```

The embedding files for Daphnet, Turning-in-place and FoG-STAR, the base and large embeddings of Daphnet, and `oof_predictions_6cohort.npz` (read by `fog_auroc.py`) were produced earlier in the project and are not included in this repository.

| Analysis | Command | Writes into `data/` |
|---|---|---|
| Decision heads on frozen embeddings | `python code/training/fog_stageB.py > data/stageB.log` | `stageB_results.npz`, `stageB.log` |
| Gait-arrest detector on raw recordings | `python code/training/fog_stageC.py > data/stageC.log` | `stageC_results.npz`, `stageC.log` |
| End-to-end detector | `python code/training/fog_stageE.py > data/stageE.log` | `stageE_results.npz`, `stageE.log` |
| Three encoder sizes (Figure 2B) | `python code/training/fog_stageF.py scale` | `stageF_scale.npz` |
| Nine model families (Figure 2A) | `python code/training/fog_stageG.py > data/stageG.log` | `stageG_results.npz`, `stageG.log` |

### Multimodal cohorts, Zhang and WearGait-PD

| Analysis | Command | Writes into `data/` |
|---|---|---|
| Zhang, all modalities, single-window model | `python code/training/fog_stageH.py > data/stageH.log` | `stageH_results.npz`, `stageH.log` |
| Zhang, multimodal detector | `python code/training/fog_multimodal.py` | `multimodal.npz` |
| WearGait-PD, multimodal detector | `python code/training/fog_multimodal_weargait.py` | `weargait_multimodal_res.npz` |
| Arms, confidence intervals and tests (Table 3, appendix S4) | `python code/evaluation/fog_multimodal_stats.py zhang > data/multimodal_stats.txt`, then `weargait` with `>>` | `multimodal_stats.txt` |
| Per-participant measures (Figure 2E, F) | `python code/evaluation/fog_multimodal_perpart.py` | `multimodal_perpart.npz` |
| Delivered measures at the false-alarm cap | `python code/evaluation/fog_endpoints.py > data/endpoints.txt` | `endpoints.txt` |
| Per-episode outcomes and device episode counts (Figures 4 to 6) | `python code/evaluation/fog_outcome_cache.py`, then `python code/evaluation/fog_burden_exact.py` | `outcome_cache.npz`, `burden_exact.txt` |
| Sensor sites, WearGait-PD (Table 4, Figure 5) | `python code/evaluation/fog_sensor_sites.py` | `sensor_sites.txt` |
| Persistence rule against confirmation time (Figure 4G, H) | `python code/evaluation/fog_persistence_check.py weargait > data/persistence_check_weargait.txt`, and the same with `zhang` | `persistence_check_weargait.txt`, `persistence_check_zhang.txt` |
| Detection by episode duration (Figure 4E, appendix S11) | `python code/evaluation/fog_duration_strata.py zhang > data/duration_strata.txt`, then `weargait` with `>>`; `python code/evaluation/fog_duration_caps.py weargait > data/duration_caps_weargait.txt`, and the same with `zhang` | `duration_strata.txt`, `duration_caps_weargait.txt`, `duration_caps_zhang.txt` |
| Pre-onset training target (appendix S12) | `python code/training/fog_predict_multimodal.py zhang`, and the same with `weargait` | `predict_zhang.txt`, `predict_zhang.npz`, `predict_weargait.txt`, `predict_weargait.npz` |
| Activity context and gyroscope turning, WearGait-PD (Figure 3E to H, appendix S14) | `python code/evaluation/fog_context_weargait.py`, then `python code/evaluation/fog_context_gyro.py` | `context_weargait.txt`, `context_gyro.txt`, `context_gyro.npz` |

The first run of each multimodal detector builds a feature file in `data/` (`multimodal_features.npz`, `weargait_multimodal.npz`). Add `--rebuild` to discard it.

### Contest-winning detector (appendix S15)

```bash
python code/training/run_kaggle_winner.py                 # the winner's released models; needs TensorFlow
python code/training/fog_kaggle_winner.py --winner data/kaggle_winner_predictions.npz
python code/evaluation/fog_kaggle_winner_table.py         # writes data/kaggle_winner_table.txt and .npz
```

`run_kaggle_winner.py` runs the notebook and weights released with Zenodo 10959560. Its per-sample predictions are 7 MB and are not stored here. `fog_kaggle_winner.py` without `--winner` scores the per-axis detector alone and writes `kaggle_test_peraxis.txt`. The table script writes `kaggle_winner_table.txt` and `kaggle_winner_table.npz`.

## 5. Options

- **deFOG is loaded as released** (27 participants with enough freezing, 1250 episodes). Setting `FOG_DEFOG_MASK=1` applies the Valid/Task mask and changes the sample. Leave it unset to reproduce the Article.
- **Feature standardisation in the multimodal cohorts** has two regimes. `FOG_BASELINE=all` is the default and the one used in the Article: each participant's features are standardised on the full recording. `FOG_BASELINE=prefix` uses the first `FOG_BASELINE_S` seconds of freeze-free recording.
- **False-alarm cap.** `fog_endpoints.py` takes the cap as its argument, in false alarms per hour (default 8).

## 6. Checking the saved output without the recordings

```bash
python code/evaluation/fog_sixcohort_numbers.py     # prints the six-cohort numbers quoted in the text
python code/evaluation/fog_personal_fa.py           # recomputes the per-patient threshold analysis from data/stats_axis.npz
```

The `.txt` and `.log` files are plain text. The `.npz` files open with `numpy.load(path, allow_pickle=True)`.

## Licence

MIT. If you use this code, please cite the Article.
