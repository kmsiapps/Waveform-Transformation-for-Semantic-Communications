# Third-party materials and research references

## Architectures

- The compact image codec in [models/SemELIC](models/SemELIC/) uses a convolutional encoder and decoder with residual blocks. Related work includes [ELIC](https://arxiv.org/abs/2203.10886) and [CompressAI](https://github.com/InterDigitalInc/CompressAI). The research implementation used CompressAI convolution helpers. This distribution implements the small checkpoint architecture with PyTorch layers.
- [AnalogDeepCMC](models/csi_analogdeepcmc/) implements the model described by Mashhadi, Yang, and Gündüz in [CNN-based Analog CSI Feedback in FDD MIMO-OFDM Systems](https://arxiv.org/abs/1910.10428).
- [ADJSCC-CsiNet+](models/csi_adjscc/) follows the architecture described in [arXiv:2203.16005](https://arxiv.org/abs/2203.16005).
- The ViT locality results use the authors' earlier semantic communication model. See [Symbol Distributions in Semantic Communications](https://github.com/kmsiapps/Symbol-Distributions-in-Semantic-Communications). The ViT implementation and its weights are outside this source distribution.

## Inputs and dependencies

The figure data contain numerical summaries and selected measurement values. Original Kodak, CIFAR-10, ImageNet, and DeepMIMO data, original semantic-symbol arrays, hardware capture bundles, testbed photographs, and the papers are excluded. Obtain external inputs from their respective providers and review their terms. Optional inference weights are separate from the code.

The project uses external software including PyTorch, TensorFlow, Sionna, DeepMIMO, NumPy, SciPy, pandas, Matplotlib, Pillow, PyYAML, tqdm, and scikit-image. Hardware and optional baseline experiments may also require UHD and BPG tools. These packages and tools remain subject to their own licenses.

