"""Simulation transport backed by a Channel instance."""

from __future__ import annotations

import numpy as np

from semantic_otfs.channels.base import Channel
from semantic_otfs.transports.base import Transport
from semantic_otfs.types import ReceivedFrame, TrialContext, TxFrame


class SimulationTransport(Transport):
    name = "simulation"

    def __init__(self, channel: Channel):
        self.channel = channel

    def transmit(self, frame: TxFrame, context: TrialContext) -> ReceivedFrame:
        channel_rng = np.random.default_rng(context.channel_seed)
        noise_rng = np.random.default_rng(context.noise_seed)
        realization = self.channel.realize(frame, context, channel_rng)
        samples = self.channel.propagate(frame, realization, context, noise_rng)
        return ReceivedFrame(
            samples=np.asarray(samples, dtype=np.complex64),
            channel_truth=realization,
            metadata={"transport": self.name, "channel": self.channel.name},
        )

    def prime(self, frame: TxFrame, contexts, batch_size: int) -> None:
        """Pre-generate canonical channel batches for resume-stable pairing."""

        if not getattr(self.channel, "supports_batch_generation", False):
            return
        unique = {}
        for context in contexts:
            key = (float(frame.sample_rate_hz), int(context.channel_seed))
            unique.setdefault(key, context)
        values = list(unique.values())
        size = max(
            1,
            int(getattr(self.channel, "generation_batch_size", batch_size)),
        )
        for start in range(0, len(values), size):
            batch = values[start : start + size]
            frames = [frame] * len(batch)
            rngs = [np.random.default_rng(context.channel_seed) for context in batch]
            self.channel.realize_batch(frames, batch, rngs)

    def transmit_batch(self, frames, contexts) -> list[ReceivedFrame]:
        channel_rngs = [np.random.default_rng(context.channel_seed) for context in contexts]
        noise_rngs = [np.random.default_rng(context.noise_seed) for context in contexts]
        realizations = self.channel.realize_batch(frames, contexts, channel_rngs)
        samples = self.channel.propagate_batch(
            frames, realizations, contexts, noise_rngs
        )
        return [
            ReceivedFrame(
                samples=np.asarray(value, dtype=np.complex64),
                channel_truth=realization,
                metadata={"transport": self.name, "channel": self.channel.name},
            )
            for value, realization in zip(samples, realizations, strict=True)
        ]
