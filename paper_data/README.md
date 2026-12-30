# Figure data

Run `python scripts/reproduce_paper.py` from the repository root. The script checks the SHA-256 digest of each data file and writes PDF panels under `results/paper/`. The filenames follow the manuscripts. The JSAC and WCM hardware studies use separate measurements and different sets of waveforms.

## JSAC · Train Once, Deploy Broadly

| Figure | Data in `jsac/` | Interpretation |
| --- | --- | --- |
| 2 | `uma_moments.npz` | Six uncentered second-moment matrices for one UMa realization at 10 dB. Each OFDM/DUP pair shares the color scale. |
| 3 | `trace_summary.csv` | Seven waveform means with the saved slope, intercept, and coefficient of determination. |
| 4(a), 4(c) | `hessian.csv`, `q_profiles.csv` | Spatial vulnerability and normalized channel profiles. The full simulator reads the same values from `decoder_profiles/artifacts.npz`. |
| 4(b) | `locality.csv` | The plot uses the rows marked `exact` for both networks. The ViT values at normalized radii 0.125 and 0.25 are 76.9% and 86.1%. The `gn` rows are a separate Gauss–Newton diagnostic. |
| 5 | `error_histograms.csv` | Standardized error densities for OFDM, DFT-S-OFDM, and DUP. |
| 7(a), 7(b) | `points_*.csv.gz`, `psnr_*.csv`, `awgn_*.csv` with suffixes `zf0` and `mmse10` | Displayed simulation points, fitted curves, pointwise 95% intervals, and AWGN references. The simulation scatter files retain only the displayed ESNR windows. |
| 7(c) | `points_ota.csv`, `psnr_ota.csv`, `awgn_ota.csv` | Seven waveforms with 100 retained observations each. |
| 8 | `dither_conditioning.csv` | DUP minus UP in the controlled 2 × 2 MIMO experiment. |

The simulation uses 24 Kodak inputs, eight TR 38.901 environments, and 15, 30, and 60 kHz subcarrier spacing. The original fits average image-specific curves equally. The files `by_overall.csv`, `by_scs.csv`, and `by_channel.csv` contain paired contrasts at matched effective SNR. The separate `fixed_power.csv` summarizes a fixed-power comparison without ESNR selection. The summary files do not contain all per-trial simulation records.

## WCM · Waveforms as an Operating System

| Figure | Data in `wcm/` | Interpretation |
| --- | --- | --- |
| 2(a) | `symbol-distribution/` | Histogram centers, densities, and excess kurtosis for CIFAR, ImageNet, and Kodak. |
| 2(b) | `papr/artifacts.npz` | PAPR observations for ImageNet and 16-QAM under three waveform mappings. |
| 2(c) | `waveform-distribution/`, `gaussianity.csv` | Histograms for real-valued time samples. The OFDM, DFT-S-OFDM, and spreading excess kurtoses are 0.685, 2.927, and 0.018. |
| 4(a), 4(b) | `points.csv.gz`, `psnr.csv`, `nmse.csv`, `values_at_10db.csv` | Two tasks × five waveforms × 12 setups × 100 observations. The AWGN reference is in [configs/ota](../configs/ota/awgn_baseline_combined_analogdeepcmc_pack9.csv). |

The WCM data use integer setup IDs. The numerical export excludes timestamps, locations, device settings, and captured IQ samples. For each metric the analysis fits one cubic per setup and waveform and averages the setup curves equally.

## Refit the OTA curves

`python scripts/refit_ota.py` recomputes the JSAC and WCM hardware fits and pointwise confidence intervals with 2,000 bootstrap replicates. It compares all 2,057 rows of fitted curves with the bundled references at an absolute tolerance of 1e-7 dB and writes the new tables under `results/paper/refit/`. It does not resample simulated trials or acquire new measurements.

