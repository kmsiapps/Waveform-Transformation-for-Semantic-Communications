# Waveform Transformation for Semantic Communications

This repository accompanies two papers by Hanju Yoo, Minjae Ko, Songkuk Kim, Chan-Byoung Chae, and Robert W. Heath, Jr.

- **[Train Once, Deploy Broadly: Waveform Transformation for AWGN-Trained Semantic Communications](https://kmsiapps.github.io/papers/train-once-deploy-broadly/)**  
  To appear in *IEEE Journal on Selected Areas in Communications* (JSAC).
- **[Waveforms as an Operating System: A Signal-Channel Abstraction for AI-RAN](https://kmsiapps.github.io/papers/waveforms-as-operating-system/)**  
  To appear in *IEEE Wireless Communications* (WCM). [arXiv](https://arxiv.org/abs/2612.23545)

## Overview

An image codec trained on additive white Gaussian noise can produce different reconstruction quality on two links with the same effective SNR. We study how the waveform shapes the errors that reach the decoder. Our proposed transform combines phase dithering (D), unitary spreading (U), and symbol permutation (P) before OFDM modulation. The receiver reverses these operations after equalization.

The JSAC study compares image reconstruction under ZF and MMSE equalization. The WCM study also examines transmit-signal statistics and over-the-air CSI feedback.

## Reproduce the figures

Run the following commands from the repository root in a fresh Python 3.10 environment. The plotting code runs on a CPU with the included data. It requires no checkpoints, image datasets, GPU, or radio hardware.

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_paper.py
```

| Paper | Output | Contents |
| --- | --- | --- |
| JSAC | `results/paper/jsac/` | 10 panels for Figs. 2–5, 7, and 8 |
| WCM | `results/paper/wcm/` | 5 panels for Figs. 2 and 4 |

The script redraws the quantitative panels from saved statistics and measurements. The architecture diagrams and testbed photographs are omitted. See [the data guide](paper_data/README.md) for the inputs behind each panel and the scope of the simulations.

To refit the over-the-air curves from the 700 JSAC and 12,000 WCM observations and check the estimates and 95% confidence intervals against the saved values, run

```bash
python scripts/refit_ota.py
```

## Code and experiments

[Download the inference weights](https://github.com/kmsiapps/Waveform-Transformation-for-Semantic-Communications/releases/download/v1.0.0/Inference-weights.zip) (117 MiB) to run the three image codecs and the CSI feedback model. See [the experiment notes](EXPERIMENTS.md) for setup and a single-frame CPU demo.

- [Waveforms](semantic_otfs/waveforms/) implements the transforms, resource mapping, and OFDM framing. The `raw` preset denotes conventional OFDM.
- [Channel models](semantic_otfs/channels/) and [receiver](semantic_otfs/receiver.py) implement propagation, synchronization, and equalization.
- [Models](models/) contains the image and CSI codecs. [Experiment notes](EXPERIMENTS.md) describe optional inference weights, simulation inputs, and the USRP setup.

To check the waveform and channel implementations with synthetic inputs, run

```bash
python -m unittest tests.unit.test_payload_waveforms tests.unit.test_framed_waveform tests.unit.test_channels tests.unit.test_metrics
```

## Citation

Please cite the paper relevant to your work. Both entries are available in [BibTeX format](citations.bib).

```bibtex
@article{yoo2026trainonce,
  author  = {Yoo, Hanju and Ko, Minjae and Kim, Songkuk and Chae, Chan-Byoung and Heath, Jr., Robert W.},
  title   = {Train Once, Deploy Broadly: Waveform Transformation for {AWGN}-Trained Semantic Communications},
  journal = {IEEE Journal on Selected Areas in Communications},
  year    = {2026},
  note    = {To appear}
}

@article{yoo2026waveos,
  author  = {Yoo, Hanju and Ko, Minjae and Kim, Songkuk and Chae, Chan-Byoung and Heath, Jr., Robert W.},
  title   = {Waveforms as an Operating System: A Signal-Channel Abstraction for {AI-RAN}},
  journal = {IEEE Wireless Communications},
  year    = {2026},
  note    = {To appear},
  eprint  = {2612.23545},
  archivePrefix = {arXiv}
}
```

## Third-party materials

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for model and data sources. The optional model weights are distributed separately from the source tree.

