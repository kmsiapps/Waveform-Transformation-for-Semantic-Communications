"""PyTorch implementation of ADJSCC-CsiNet+ (arXiv:2203.16005v2).

The spatial-frequency analysis/synthesis transforms and the CsiNet+ core
follow the layer dimensions shown in the paper.  The feedback channel is kept
as a separate differentiable operation so the same encoder/decoder can be used
with either training-time AWGN or the repository's waveform benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CSIModelConfig:
    num_subcarriers: int = 256
    num_tx_antennas: int = 32
    transformed_subcarriers: int = 32
    feedback_symbols: int = 32
    adaptive_snr: bool = True
    input_clip: float = 3.0
    refine_blocks: int = 5

    def __post_init__(self) -> None:
        if self.num_subcarriers != 256:
            raise ValueError("the paper ATN/STN currently requires 256 subcarriers")
        if self.num_tx_antennas != 32 or self.transformed_subcarriers != 32:
            raise ValueError("the paper CsiNet+ core requires a 32x32 transform grid")
        if self.feedback_symbols <= 0:
            raise ValueError("feedback_symbols must be positive")
        if self.input_clip <= 0:
            raise ValueError("input_clip must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


def _snr_column(snr_db: Tensor | float, batch_size: int, device, dtype) -> Tensor:
    value = torch.as_tensor(snr_db, device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.expand(batch_size)
    value = value.reshape(batch_size, -1)
    if value.shape[1] != 1:
        raise ValueError("one SNR value is required per sample")
    return value


class FeatureAttention(nn.Module):
    """SNR-conditioned channel attention used by the paper's AF modules."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, int(channels) // int(reduction))
        self.fc1 = nn.Linear(int(channels) + 1, hidden)
        self.fc2 = nn.Linear(hidden, int(channels))

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        if x.ndim == 2:
            pooled = x
        elif x.ndim == 4:
            pooled = x.mean(dim=(-2, -1))
        else:
            raise ValueError(f"AF module expects [B,F] or [B,C,H,W], got {x.shape}")
        snr = _snr_column(snr_db, x.shape[0], x.device, x.dtype)
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(torch.cat((pooled, snr), dim=1)))))
        if x.ndim == 4:
            scale = scale[:, :, None, None]
        return x * scale


class ConvBNActivation(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, activation: str):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        if activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.3, inplace=True)
        elif activation == "prelu":
            self.activation = nn.PReLU(out_channels)
        elif activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"unsupported activation {activation!r}")

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.bn(self.conv(x)))


class AnalysisTransform(nn.Module):
    """256x32x2 -> 32x32x2 ATN from Fig. 5(a) of the paper."""

    def __init__(self, adaptive_snr: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(2, 16, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(16), nn.PReLU(16)),
                nn.Sequential(nn.Conv2d(16, 16, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(16), nn.PReLU(16)),
            ]
        )
        self.attention = nn.ModuleList([FeatureAttention(16), FeatureAttention(16)]) if adaptive_snr else None
        self.final = nn.Sequential(
            nn.Conv2d(16, 2, 3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(2),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if self.attention is not None:
                x = self.attention[index](x, snr_db)
        return self.final(x)


class SynthesisTransform(nn.Module):
    """32x32x2 -> 256x32x2 STN from Fig. 5(b) of the paper."""

    def __init__(self, adaptive_snr: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.ConvTranspose2d(2, 16, 3, stride=(2, 1), padding=1, output_padding=(1, 0), bias=False), nn.BatchNorm2d(16), nn.PReLU(16)),
                nn.Sequential(nn.ConvTranspose2d(16, 16, 3, stride=(2, 1), padding=1, output_padding=(1, 0), bias=False), nn.BatchNorm2d(16), nn.PReLU(16)),
            ]
        )
        self.attention = nn.ModuleList([FeatureAttention(16), FeatureAttention(16)]) if adaptive_snr else None
        self.final = nn.Sequential(
            nn.ConvTranspose2d(16, 2, 3, stride=(2, 1), padding=1, output_padding=(1, 0), bias=False),
            nn.BatchNorm2d(2),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if self.attention is not None:
                x = self.attention[index](x, snr_db)
        return self.final(x)


class RefineNetBlock(nn.Module):
    """Modified CsiNet+ block: 7x7, 5x5, 3x3 and an identity shortcut."""

    def __init__(self, adaptive_snr: bool):
        super().__init__()
        self.direct = nn.Sequential(
            ConvBNActivation(2, 8, 7, "leaky_relu"),
            ConvBNActivation(8, 16, 5, "leaky_relu"),
            ConvBNActivation(16, 2, 3, "tanh"),
        )
        self.attention = FeatureAttention(2) if adaptive_snr else None

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        out = F.relu(x + self.direct(x))
        return self.attention(out, snr_db) if self.attention is not None else out


class CsiNetPlusEncoder(nn.Module):
    def __init__(self, feedback_symbols: int, adaptive_snr: bool):
        super().__init__()
        self.conv1 = ConvBNActivation(2, 2, 7, "leaky_relu")
        self.conv2 = ConvBNActivation(2, 2, 7, "leaky_relu")
        self.fc = nn.Linear(2 * 32 * 32, 2 * feedback_symbols)
        self.attention1 = FeatureAttention(2) if adaptive_snr else None
        self.attention2 = FeatureAttention(2) if adaptive_snr else None
        self.attention_fc = FeatureAttention(2 * feedback_symbols) if adaptive_snr else None

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        x = self.conv1(x)
        if self.attention1 is not None:
            x = self.attention1(x, snr_db)
        x = self.conv2(x)
        if self.attention2 is not None:
            x = self.attention2(x, snr_db)
        x = self.fc(x.flatten(1))
        return self.attention_fc(x, snr_db) if self.attention_fc is not None else x


class CsiNetPlusDecoder(nn.Module):
    def __init__(self, feedback_symbols: int, adaptive_snr: bool, refine_blocks: int):
        super().__init__()
        self.fc = nn.Linear(2 * feedback_symbols, 2 * 32 * 32)
        self.attention_fc = FeatureAttention(2 * 32 * 32) if adaptive_snr else None
        self.initial = ConvBNActivation(2, 2, 7, "sigmoid")
        self.refine = nn.ModuleList(
            [RefineNetBlock(adaptive_snr) for _ in range(int(refine_blocks))]
        )

    def forward(self, x: Tensor, snr_db: Tensor | float) -> Tensor:
        x = self.fc(x)
        if self.attention_fc is not None:
            x = self.attention_fc(x, snr_db)
        x = self.initial(x.reshape(-1, 2, 32, 32))
        for block in self.refine:
            x = block(x, snr_db)
        return x


def real_to_complex(x: Tensor) -> Tensor:
    if x.shape[-1] % 2:
        raise ValueError("real channel vector must have even length")
    paired = x.reshape(*x.shape[:-1], -1, 2)
    return torch.complex(paired[..., 0], paired[..., 1])


def complex_to_real(x: Tensor) -> Tensor:
    return torch.view_as_real(x).flatten(-2)


def power_normalize(symbols: Tensor, eps: float = 1e-8) -> Tensor:
    """Enforce unit average complex-symbol power for every sample."""

    power = symbols.abs().square().mean(dim=-1, keepdim=True)
    return symbols * torch.rsqrt(power.clamp_min(eps))


def complex_awgn(symbols: Tensor, snr_db: Tensor | float) -> Tensor:
    """Differentiable unit-power complex AWGN channel."""

    snr = _snr_column(snr_db, symbols.shape[0], symbols.device, symbols.real.dtype)
    noise_std = torch.sqrt(0.5 * torch.pow(10.0, -snr / 10.0))
    noise = torch.complex(torch.randn_like(symbols.real), torch.randn_like(symbols.real))
    return symbols + noise * noise_std


def nmse(reference: Tensor, estimate: Tensor, eps: float = 1e-12) -> Tensor:
    reference = reference.flatten(1)
    estimate = estimate.flatten(1)
    return (reference - estimate).abs().square().sum(1) / reference.abs().square().sum(1).clamp_min(eps)


class ADJSCCCsiNetPlus(nn.Module):
    """Paper architecture with a replaceable complex feedback channel."""

    architecture_name = "adjscc_csinet_plus"
    paper_reference = "arXiv:2203.16005v2"

    def __init__(self, config: CSIModelConfig | None = None):
        super().__init__()
        self.config = config or CSIModelConfig()
        self.analysis = AnalysisTransform(self.config.adaptive_snr)
        self.encoder = CsiNetPlusEncoder(self.config.feedback_symbols, self.config.adaptive_snr)
        self.decoder = CsiNetPlusDecoder(
            self.config.feedback_symbols,
            self.config.adaptive_snr,
            self.config.refine_blocks,
        )
        self.synthesis = SynthesisTransform(self.config.adaptive_snr)

    def normalize_csi(self, csi: Tensor) -> tuple[Tensor, Tensor]:
        """Map complex CSI to the paper's two-channel [0,1] representation."""

        if not torch.is_complex(csi):
            raise TypeError("CSI input must be complex")
        if csi.shape[-2:] != (self.config.num_subcarriers, self.config.num_tx_antennas):
            raise ValueError(
                f"expected CSI [...,256,32], got {tuple(csi.shape)}"
            )
        rms = csi.abs().square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
        unit = csi / rms
        stacked = torch.stack((unit.real, unit.imag), dim=1)
        normalized = (stacked / self.config.input_clip + 1.0) * 0.5
        return normalized.clamp(0.0, 1.0), rms

    def denormalize_csi(self, normalized: Tensor, rms: Tensor) -> Tensor:
        stacked = (normalized * 2.0 - 1.0) * self.config.input_clip
        return torch.complex(stacked[:, 0], stacked[:, 1]) * rms

    def encode_normalized(self, normalized: Tensor, snr_db: Tensor | float) -> Tensor:
        transformed = self.analysis(normalized, snr_db)
        return power_normalize(real_to_complex(self.encoder(transformed, snr_db)))

    def decode_normalized(self, symbols: Tensor, snr_db: Tensor | float) -> Tensor:
        transformed = self.decoder(complex_to_real(symbols), snr_db)
        return self.synthesis(transformed, snr_db)

    def encode_csi(self, csi: Tensor, snr_db: Tensor | float) -> tuple[Tensor, Tensor]:
        normalized, rms = self.normalize_csi(csi)
        return self.encode_normalized(normalized, snr_db), rms

    def decode_symbols(self, symbols: Tensor, rms: Tensor, snr_db: Tensor | float) -> Tensor:
        return self.denormalize_csi(self.decode_normalized(symbols, snr_db), rms)

    def forward(
        self,
        csi: Tensor,
        snr_db: Tensor | float,
        channel_fn=complex_awgn,
    ) -> Tensor:
        symbols, rms = self.encode_csi(csi, snr_db)
        received = channel_fn(symbols, snr_db) if channel_fn is not None else symbols
        return self.decode_symbols(received, rms, snr_db)
