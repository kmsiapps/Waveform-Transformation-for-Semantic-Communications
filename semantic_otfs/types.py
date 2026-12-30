"""Small, explicit records passed between experiment stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TaskSample:
    sample_id: str
    model_input: Any
    target: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EncodedPayload:
    symbols: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TxFrame:
    samples: np.ndarray
    sample_rate_hz: float
    resource_grid: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChannelRealization:
    taps: np.ndarray | None = None
    delays_s: np.ndarray | None = None
    frequency_response: np.ndarray | None = None
    pathloss_db: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReceivedFrame:
    samples: np.ndarray
    channel_truth: ChannelRealization | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecoveredSymbols:
    symbols: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialContext:
    trial_id: int
    sample_id: str
    condition_id: str
    base_seed: int
    channel_seed: int
    noise_seed: int
    transform_seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialResult:
    trial_id: int
    condition_id: str
    sample_id: str
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)
