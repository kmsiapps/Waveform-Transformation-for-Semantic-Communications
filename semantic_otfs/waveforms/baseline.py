"""Direct semantic-symbol AWGN baseline."""

from __future__ import annotations

import numpy as np

from semantic_otfs.types import EncodedPayload, RecoveredSymbols, TxFrame
from semantic_otfs.waveforms.base import Waveform


class SemanticAWGNWaveform(Waveform):
    name = "AWGN"

    def transmit(self, payload: EncodedPayload, context) -> TxFrame:
        del context
        return TxFrame(
            samples=np.asarray(payload.symbols, dtype=np.complex64).reshape(-1),
            sample_rate_hz=1.0,
        )

    def receive(self, received, receiver, tx_frame, context) -> RecoveredSymbols:
        del receiver, tx_frame, context
        return RecoveredSymbols(
            symbols=np.asarray(received.samples, dtype=np.complex64).reshape(-1)
        )
