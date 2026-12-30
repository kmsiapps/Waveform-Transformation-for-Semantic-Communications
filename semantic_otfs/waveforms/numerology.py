"""Fixed-grid OFDM numerology used by the paper experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class OFDMNumerology:
    """The paper's 72-subcarrier, 128-point grid at one NR SCS."""

    scs_khz: int = 15
    subcarriers: int = 72
    fft_size: int = 128

    def __post_init__(self):
        if self.scs_khz not in (15, 30, 60):
            raise ValueError("scs_khz must be 15, 30, or 60")
        if self.subcarriers > self.fft_size:
            raise ValueError("subcarriers cannot exceed fft_size")

    @property
    def ratio(self) -> float:
        return float(self.scs_khz) / 15.0

    @property
    def sampling_rate_hz(self) -> float:
        return float(self.scs_khz) * 1e3 * self.fft_size

    @property
    def normal_cp_len(self) -> int:
        return int(round((4.7e-6 / self.ratio) * self.sampling_rate_hz))

    @property
    def first_cp_len(self) -> int:
        return int(round((5.2e-6 / self.ratio) * self.sampling_rate_hz))

    @property
    def phase_noise_std_rad(self) -> float:
        return 1e-3 / math.sqrt(self.ratio)


@dataclass(frozen=True)
class FrameLayout:
    numerology: OFDMNumerology = OFDMNumerology()
    ports: int = 2
    frame_repetitions: int = 3
    pilot_power: int = 1
    reserve_last_slot: bool = True
    secondary_sync: bool = True

    symbols_per_slot: int = 7
    slots_per_subframe: int = 2
    subframes_per_repetition: int = 10

    def __post_init__(self):
        if self.ports <= 0 or 12 % self.ports != 0:
            raise ValueError("ports must be a positive divisor of 12")
        if self.pilot_power not in (1, 2, 4, 8):
            raise ValueError("pilot_power must be 1, 2, 4, or 8")

    @property
    def subframes(self) -> int:
        return self.subframes_per_repetition * self.frame_repetitions

    @property
    def slot_samples(self) -> int:
        n = self.numerology
        return int(
            n.first_cp_len
            + n.fft_size
            + (self.symbols_per_slot - 1) * (n.normal_cp_len + n.fft_size)
        )

    @property
    def frame_samples(self) -> int:
        return self.subframes * self.slots_per_subframe * self.slot_samples
