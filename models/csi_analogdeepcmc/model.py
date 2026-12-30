"""AnalogDeepCMC from Mashhadi, Yang, and Gunduz, ICASSP 2020.

The paper uses a fully convolutional encoder, pairs real-valued features into
complex feedback symbols, normalizes their power, and reconstructs CSI with a
fully convolutional decoder.  The feedback channel remains replaceable so the
same checkpoint can be trained over AWGN and evaluated with this repository's
waveform benchmark.

For a 256 x 32 input, the architecture shown in the paper downsamples by
8, 2, and 2, yielding an 8 x 1 feature grid. Its illustrated four-feature-map
configuration produces 16 complex symbols, which is the default here. The
paper explicitly varies the number of features/downsampling factors with
feedback overhead, so other compatible symbol counts remain configurable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from models.csi_adjscc.model import complex_awgn, nmse, power_normalize


@dataclass(frozen=True)
class AnalogDeepCMCConfig:
    num_subcarriers: int = 256
    num_tx_antennas: int = 32
    feedback_symbols: int = 16
    input_clip: float = 3.0
    input_scaling: str = "clipped_minmax"
    hidden_channels: int = 256
    residual_blocks: int = 2
    csi_domain: str = "frequency_spatial"
    adaptive_snr: bool = False

    def __post_init__(self) -> None:
        if self.num_subcarriers != 256 or self.num_tx_antennas != 32:
            raise ValueError("the paper configuration expects 256x32 CSI")
        if self.feedback_symbols <= 0:
            raise ValueError("feedback_symbols must be positive")
        if self.input_clip <= 0:
            raise ValueError("input_clip must be positive")
        if self.input_scaling not in {"clipped_minmax", "rms"}:
            raise ValueError(
                "input_scaling must be 'clipped_minmax' or 'rms'"
            )
        if self.hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if self.residual_blocks < 0:
            raise ValueError("residual_blocks must be non-negative")
        if self.csi_domain not in {"frequency_spatial", "delay_spatial"}:
            raise ValueError(
                "csi_domain must be 'frequency_spatial' or 'delay_spatial'"
            )
        if self.adaptive_snr:
            raise ValueError("AnalogDeepCMC does not use SNR-adaptive modules")
        if (2 * self.feedback_symbols) % self.latent_area:
            raise ValueError(
                "2 * feedback_symbols must be divisible by the 8x1 latent area"
            )

    @property
    def latent_height(self) -> int:
        return self.num_subcarriers // 32

    @property
    def latent_width(self) -> int:
        return self.num_tx_antennas // 32

    @property
    def latent_area(self) -> int:
        return self.latent_height * self.latent_width

    @property
    def feature_channels(self) -> int:
        return 2 * self.feedback_symbols // self.latent_area

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return self.feature_channels, self.latent_height, self.latent_width

    def to_dict(self) -> dict:
        return asdict(self)


class ConvBNPReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )


class ConvTransposeBNPReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
    ):
        super().__init__(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                output_padding=stride - 1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )


class ResidualBlock(nn.Module):
    """Two 5x5 Conv-BN-PReLU layers and the paper's identity shortcut."""

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNPReLU(channels, channels, 5),
            ConvBNPReLU(channels, channels, 5),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class FeatureEncoder(nn.Sequential):
    """Paper encoder: 9x9/down8, 5x5/down2, and 5x5/down2."""

    def __init__(self, config: AnalogDeepCMCConfig):
        super().__init__(
            ConvBNPReLU(2, config.hidden_channels, 9, stride=8),
            ConvBNPReLU(
                config.hidden_channels, config.hidden_channels, 5, stride=2
            ),
            ConvBNPReLU(
                config.hidden_channels,
                config.feature_channels,
                5,
                stride=2,
            ),
        )


class FeatureDecoder(nn.Module):
    """Paper decoder with two residual blocks and an outer identity shortcut."""

    def __init__(self, config: AnalogDeepCMCConfig):
        super().__init__()
        channels = config.hidden_channels
        self.initial = ConvTransposeBNPReLU(
            config.feature_channels, channels, 5, stride=2
        )
        self.residual = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(config.residual_blocks)]
        )
        self.upsample = ConvTransposeBNPReLU(channels, channels, 5, stride=2)
        self.final = nn.ConvTranspose2d(
            channels,
            2,
            9,
            stride=8,
            padding=4,
            output_padding=7,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.initial(x)
        x = x + self.residual(x)
        return self.final(self.upsample(x))


def features_to_symbols(features: Tensor) -> Tensor:
    """Pair consecutive real feature values into complex channel symbols."""

    flattened = features.flatten(1)
    if flattened.shape[1] % 2:
        raise ValueError("the number of real-valued features must be even")
    paired = flattened.reshape(flattened.shape[0], -1, 2)
    return torch.complex(paired[..., 0], paired[..., 1])


def symbols_to_features(symbols: Tensor, shape: tuple[int, int, int]) -> Tensor:
    flattened = torch.view_as_real(symbols).flatten(1)
    expected = shape[0] * shape[1] * shape[2]
    if flattened.shape[1] != expected:
        raise ValueError(
            f"expected {expected // 2} complex symbols, got {symbols.shape[1]}"
        )
    return flattened.reshape(symbols.shape[0], *shape)


class AnalogDeepCMC(nn.Module):
    """Fully convolutional analog CSI feedback model with a replaceable link."""

    architecture_name = "analog_deepcmc"
    paper_reference = "arXiv:1910.10428"

    def __init__(self, config: AnalogDeepCMCConfig | None = None):
        super().__init__()
        self.config = config or AnalogDeepCMCConfig()
        self.encoder = FeatureEncoder(self.config)
        self.decoder = FeatureDecoder(self.config)

    def to_model_domain(self, csi: Tensor) -> Tensor:
        """Convert DeepMIMO frequency-spatial CSI to the configured CNN domain."""

        if self.config.csi_domain == "delay_spatial":
            return torch.fft.ifft(csi, dim=-2, norm="ortho")
        return csi

    def from_model_domain(self, csi: Tensor) -> Tensor:
        """Return reconstructed CSI to the frequency-spatial benchmark domain."""

        if self.config.csi_domain == "delay_spatial":
            return torch.fft.fft(csi, dim=-2, norm="ortho")
        return csi

    def normalize_csi(self, csi: Tensor) -> tuple[Tensor, Tensor]:
        if not torch.is_complex(csi):
            raise TypeError("CSI input must be complex")
        expected = (self.config.num_subcarriers, self.config.num_tx_antennas)
        if csi.shape[-2:] != expected:
            raise ValueError(
                f"expected CSI [...,{expected[0]},{expected[1]}], got {csi.shape}"
            )
        model_domain_csi = self.to_model_domain(csi)
        rms = (
            model_domain_csi.abs()
            .square()
            .mean(dim=(-2, -1), keepdim=True)
            .sqrt()
            .clamp_min(1e-8)
        )
        unit = model_domain_csi / rms
        stacked = torch.stack((unit.real, unit.imag), dim=1)
        if self.config.input_scaling == "rms":
            return stacked, rms
        normalized = (stacked / self.config.input_clip + 1.0) * 0.5
        return normalized.clamp(0.0, 1.0), rms

    def denormalize_csi(self, normalized: Tensor, rms: Tensor) -> Tensor:
        if self.config.input_scaling == "rms":
            stacked = normalized
        else:
            stacked = (normalized * 2.0 - 1.0) * self.config.input_clip
        model_domain_csi = torch.complex(stacked[:, 0], stacked[:, 1]) * rms
        return self.from_model_domain(model_domain_csi)

    def encode_normalized(self, normalized: Tensor, snr_db=None) -> Tensor:
        del snr_db
        features = self.encoder(normalized)
        if tuple(features.shape[1:]) != self.config.latent_shape:
            raise RuntimeError(
                f"encoder produced {tuple(features.shape[1:])}, "
                f"expected {self.config.latent_shape}"
            )
        return power_normalize(features_to_symbols(features))

    def decode_normalized(self, symbols: Tensor, snr_db=None) -> Tensor:
        del snr_db
        return self.decoder(symbols_to_features(symbols, self.config.latent_shape))

    def encode_csi(self, csi: Tensor, snr_db=None) -> tuple[Tensor, Tensor]:
        normalized, rms = self.normalize_csi(csi)
        return self.encode_normalized(normalized), rms

    def decode_symbols(self, symbols: Tensor, rms: Tensor, snr_db=None) -> Tensor:
        return self.denormalize_csi(self.decode_normalized(symbols), rms)

    def forward(
        self,
        csi: Tensor,
        snr_db: Tensor | float,
        channel_fn=complex_awgn,
    ) -> Tensor:
        symbols, rms = self.encode_csi(csi)
        received = channel_fn(symbols, snr_db) if channel_fn is not None else symbols
        return self.decode_symbols(received, rms)


__all__ = [
    "AnalogDeepCMC",
    "AnalogDeepCMCConfig",
    "complex_awgn",
    "features_to_symbols",
    "nmse",
    "symbols_to_features",
]
