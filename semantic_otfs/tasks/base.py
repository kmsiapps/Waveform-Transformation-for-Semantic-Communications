"""Task boundary: data meaning, post-processing, and evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

from semantic_otfs.types import EncodedPayload, RecoveredSymbols, TaskSample, TxFrame


class Task(ABC):
    name: str

    @abstractmethod
    def load_sample(self, sample_id: str) -> TaskSample:
        """Load one sample and its target."""

    def prepare_model_input(self, sample: TaskSample) -> Any:
        return sample.model_input

    def postprocess_output(self, output: Any, sample: TaskSample) -> Any:
        return output

    @abstractmethod
    def default_metrics(self) -> Iterable[str]:
        """Return metric names appropriate for the task."""

    @abstractmethod
    def evaluate(
        self,
        sample: TaskSample,
        output: Any,
        encoded: EncodedPayload,
        recovered: RecoveredSymbols,
        tx_frame: TxFrame,
        metric_names: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Evaluate one reconstructed task output."""
