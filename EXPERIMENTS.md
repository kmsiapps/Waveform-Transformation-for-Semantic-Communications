# Experiments

## Figure reproduction

Start with the [README](README.md). The Python packages in `requirements.txt` support figure reproduction, refitting the OTA data, and the four quick test modules. Use the optional steps below only if you need model outputs or new simulated measurements.

## Optional inference checkpoints

Extract `Inference-weights.zip` at the repository root in a clean copy of the code. The archive provides the following files.

| Model | Local directory | Contents |
| --- | --- | --- |
| Image codec | `logs/imgnt_0dB_o25/`, `logs/imgnt_10dB_o25/`, `logs/imgnt_20dB_o25/` | A configuration and an inference state dictionary for each SNR |
| AnalogDeepCMC | `results/studies/magazine_new/csi_analogdeepcmc/snapshots/` | Delay-domain CSI checkpoint with 32 complex symbols per source |

With PyTorch installed in the plotting environment, run `python scripts/check_weights.py`. It verifies the exported checkpoint checksums and runs all four codecs on synthetic inputs. This was tested on CPU with PyTorch 2.9.1 and 2.2.1. The export excludes optimizer state, training logs, and training data. The separate ViT model used in the locality analysis is represented by its saved statistics.

## One simulated transmission

Use an environment with PyTorch, TensorFlow, and Sionna 1.x, and extract the inference archive. Run

```bash
python scripts/demo_link.py
```

The demo passes one synthetic RGB gradient through the 10 dB image codec, a 2 × 2 TDL-A link, and ZF or MMSE equalization. It prints ESNR and PSNR for OFDM and DUP. It needs no image dataset or GPU. A single frame checks the pipeline and cannot estimate a performance gain.

The research environment used Python 3.10.13, PyTorch 2.2.1, TensorFlow 2.14.1, TensorFlow Probability 0.22.1, Sionna 1.2.1, NumPy 1.26.4, SciPy 1.11.4, scikit-image 0.22.0, pandas 2.0.3, Pillow 9.4.0, Matplotlib 3.10.9, PyYAML 6.0, and tqdm 4.65.0. These are observed versions. Sionna 1.2.1 declares a newer SciPy requirement than this historical environment used. Keep this environment separate from the plotting environment.

## JSAC benchmark

The revised setup is [jsac_minor.yaml](configs/paper/jsac_minor.yaml). It enables carrier-frequency-offset refinement and diagonal gain correction for MMSE. The MMSE input SNR sweep for the 0 dB model spans 0–16 dB. The earlier `jsac_multi_image.yaml` configuration supports comparisons with the previous implementation.

The full launcher expects four visible CUDA GPUs, at least 20 GiB free disk space, the three image checkpoints, and 24 prepared 256 × 256 RGB PNGs under `kodak_images/` named `01.png` through `24.png`. Use the same crop for each image to compare numbers. The original crops are omitted. The input checks can be run separately.

```bash
python scripts/run_jsac_multi_image.py validate --config configs/paper/jsac_minor.yaml
```

The batch launcher is `bash scripts/launch_jsac_multi_image.sh configs/paper/jsac_minor.yaml`. Use a clean output directory for each new study. The complete 967,680-reconstruction sweep has not been rerun with this distribution. Dither conditioning, exact Hessian locality, and fixed-power evaluations are separate studies. The bundled replot command uses their saved results.

## WCM and hardware

- `scripts/run_magazine.py generate` computes a new set of statistics. On Linux, set `SEMANTIC_SYMBOL_ROOT` to a directory containing `cifar_10dB_o25|sym_cifar.npy`, `imgnt_10dB_o25|sym_imgnt.npy`, and `imgnt_10dB_o25|sym_kodak.npy`. These files are external. Sampling and waveform generation can differ from the retained paper runs.
- [AnalogDeepCMC configuration](configs/csi_analogdeepcmc/deepmimo_i3_waveform_multi_delay_k32_final_pack9.yaml) describes the CSI simulation. Generating fresh inputs requires the corresponding DeepMIMO scenario and data preparation. The CSI checkpoint alone does not provide the dataset.
- `scripts/usrp_tx_host.py`, `scripts/usrp_rx_host.py`, and `scripts/usrp_rx_server.py` contain the hardware workflow. New captures require a compatible radio setup, UHD, a prepared payload bundle, and explicit device addresses. The model server defaults to loopback. Hardware operation has not been tested in this distribution.
- `scripts/aggregate_magazine_ota.py` processes original acquisition directories. Use `scripts/refit_ota.py` for the retained measurements included here.

