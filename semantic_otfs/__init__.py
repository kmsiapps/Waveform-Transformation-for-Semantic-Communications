"""Reusable building blocks for semantic waveform experiments.

The package deliberately keeps orchestration in plain functions.  Classes are
used only at extension boundaries (task, model, waveform, channel, transport,
receiver, and result storage).
"""

from .types import (
    ChannelRealization,
    EncodedPayload,
    ReceivedFrame,
    RecoveredSymbols,
    TaskSample,
    TrialContext,
    TrialResult,
    TxFrame,
)

__all__ = [
    "ChannelRealization",
    "EncodedPayload",
    "ReceivedFrame",
    "RecoveredSymbols",
    "TaskSample",
    "TrialContext",
    "TrialResult",
    "TxFrame",
]
