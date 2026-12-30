"""Semantic model adapter boundary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from semantic_otfs.types import EncodedPayload, RecoveredSymbols


class ModelAdapter(ABC):
    name: str

    def load(self, device: str | None = None) -> None:
        del device

    @abstractmethod
    def encode(self, model_input: Any) -> EncodedPayload:
        """Convert a task input to complex semantic symbols."""

    @abstractmethod
    def decode(self, recovered: RecoveredSymbols, encoded_metadata: dict[str, Any]) -> Any:
        """Convert recovered semantic symbols to a task output."""

    def close(self) -> None:
        pass

    def encode_batch(self, model_inputs: Sequence[Any]) -> list[EncodedPayload]:
        return [self.encode(value) for value in model_inputs]

    def decode_batch(
        self,
        recovered_batch: Sequence[RecoveredSymbols],
        encoded_metadata_batch: Sequence[dict[str, Any]],
    ) -> list[Any]:
        return [
            self.decode(recovered, metadata)
            for recovered, metadata in zip(
                recovered_batch, encoded_metadata_batch, strict=True
            )
        ]
