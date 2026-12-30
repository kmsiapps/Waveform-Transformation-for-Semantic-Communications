"""Signal transport boundary: simulation or physical SDR."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from semantic_otfs.types import ReceivedFrame, TrialContext, TxFrame


class Transport(ABC):
    name: str

    def open(self) -> None:
        pass

    @abstractmethod
    def transmit(self, frame: TxFrame, context: TrialContext) -> ReceivedFrame:
        """Deliver one time-domain frame."""

    def close(self) -> None:
        pass

    def transmit_batch(
        self,
        frames: Sequence[TxFrame],
        contexts: Sequence[TrialContext],
    ) -> list[ReceivedFrame]:
        return [
            self.transmit(frame, context)
            for frame, context in zip(frames, contexts, strict=True)
        ]
