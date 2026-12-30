"""Simulation channel boundary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from semantic_otfs.types import ChannelRealization, TrialContext, TxFrame


class Channel(ABC):
    name: str

    @abstractmethod
    def realize(
        self,
        tx_frame: TxFrame,
        context: TrialContext,
        rng: np.random.Generator,
    ) -> ChannelRealization:
        """Create one physical channel realization."""

    @abstractmethod
    def propagate(
        self,
        tx_frame: TxFrame,
        realization: ChannelRealization,
        context: TrialContext,
        noise_rng: np.random.Generator,
    ) -> np.ndarray:
        """Apply one realization and noise to time-domain samples."""

    def realize_batch(
        self,
        tx_frames: Sequence[TxFrame],
        contexts: Sequence[TrialContext],
        rngs: Sequence[np.random.Generator],
    ) -> list[ChannelRealization]:
        return [
            self.realize(frame, context, rng)
            for frame, context, rng in zip(tx_frames, contexts, rngs, strict=True)
        ]

    def propagate_batch(
        self,
        tx_frames: Sequence[TxFrame],
        realizations: Sequence[ChannelRealization],
        contexts: Sequence[TrialContext],
        noise_rngs: Sequence[np.random.Generator],
    ) -> list[np.ndarray]:
        return [
            self.propagate(frame, realization, context, noise_rng)
            for frame, realization, context, noise_rng in zip(
                tx_frames, realizations, contexts, noise_rngs, strict=True
            )
        ]
