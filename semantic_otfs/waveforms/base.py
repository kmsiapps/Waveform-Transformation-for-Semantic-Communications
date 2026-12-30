"""Waveform boundary, including waveform-specific receive ordering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from semantic_otfs.types import EncodedPayload, ReceivedFrame, RecoveredSymbols, TrialContext, TxFrame


class Waveform(ABC):
    name: str

    @abstractmethod
    def transmit(self, payload: EncodedPayload, context: TrialContext) -> TxFrame:
        """Map semantic symbols to a time-domain transmit frame."""

    @abstractmethod
    def receive(
        self,
        received: ReceivedFrame,
        receiver,
        tx_frame: TxFrame,
        context: TrialContext,
    ) -> RecoveredSymbols:
        """Run waveform-specific demodulation using common receiver algorithms."""

    def transmit_batch(
        self,
        payloads: Sequence[EncodedPayload],
        contexts: Sequence[TrialContext],
    ) -> list[TxFrame]:
        return [
            self.transmit(payload, context)
            for payload, context in zip(payloads, contexts, strict=True)
        ]

    def receive_batch(
        self,
        received_batch: Sequence[ReceivedFrame],
        receiver,
        tx_frames: Sequence[TxFrame],
        contexts: Sequence[TrialContext],
    ) -> list[RecoveredSymbols]:
        return [
            self.receive(received, receiver, tx_frame, context)
            for received, tx_frame, context in zip(
                received_batch, tx_frames, contexts, strict=True
            )
        ]
