"""Common receiver algorithms exposed to waveform-specific receive flows."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from semantic_otfs.channels.impairments import add_frequency_selective_noise
from semantic_otfs.equalization import (
    equalize,
    equalize_batch,
    estimate_channel,
    estimate_channel_batch,
)
from semantic_otfs.synchronization import synchronize, synchronize_batch


class Receiver:
    """A small function bundle, not a hidden receive pipeline."""

    def __init__(
        self,
        synchronize_fn: Callable[..., Any] | None = None,
        compensate_cfo_fn: Callable[..., Any] | None = None,
        estimate_channel_fn: Callable[..., Any] | None = None,
        detect_fn: Callable[..., Any] | None = None,
        config: dict[str, Any] | None = None,
        layout=None,
        equalizer: str = "ZF",
        device: str = "numpy",
    ):
        self.synchronize_fn = synchronize_fn
        self.compensate_cfo_fn = compensate_cfo_fn
        self.estimate_channel_fn = estimate_channel_fn
        self.detect_fn = detect_fn
        self.config = dict(config or {})
        self.layout = layout
        self.equalizer = str(equalizer).upper()
        self.device = str(device)

    def synchronize(self, samples, **kwargs):
        if self.synchronize_fn is not None:
            return self.synchronize_fn(samples, **kwargs)
        if self.layout is None or "dmrs" not in kwargs:
            return samples
        return synchronize(
            samples,
            kwargs["sync_reference"],
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
            cfo_cp_skip=int(kwargs.get("cfo_cp_skip", 0)),
            cfo_refinement=bool(self.config.get("cfo_refinement", False)),
        )

    def synchronize_batch(self, samples, **kwargs):
        if self.synchronize_fn is not None:
            values = [self.synchronize(value, **kwargs) for value in samples]
            if values and isinstance(values[0], tuple):
                return (
                    np.stack([value[0] for value in values]),
                    [value[1] for value in values],
                )
            return np.stack(values)
        if self.layout is None or "dmrs" not in kwargs:
            return samples
        return synchronize_batch(
            samples,
            kwargs["sync_reference"],
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
            device=self.device,
            cfo_cp_skip=int(kwargs.get("cfo_cp_skip", 0)),
            cfo_refinement=bool(self.config.get("cfo_refinement", False)),
        )

    def compensate_cfo(self, samples, **kwargs):
        if self.compensate_cfo_fn is None:
            return samples
        return self.compensate_cfo_fn(samples, **kwargs)

    @property
    def has_resource_grid_noise(self) -> bool:
        return self.config.get("resource_grid_noise") is not None

    def add_resource_grid_noise(
        self, received_grid, transmitted_grid, context
    ):
        settings = self.config.get("resource_grid_noise")
        if settings is None:
            return received_grid
        if str(settings.get("kind", "")).lower() != "legacy_fsn":
            raise ValueError(f"unsupported resource-grid noise: {settings}")
        return add_frequency_selective_noise(
            received_grid,
            transmitted_grid,
            context.metadata["snr_db"],
            np.random.default_rng(context.noise_seed),
            settings["alpha"],
            settings["f0"],
        )

    def add_resource_grid_noise_batch(
        self, received_grids, transmitted_grids, contexts
    ):
        if not self.has_resource_grid_noise:
            return received_grids
        return np.stack(
            [
                self.add_resource_grid_noise(received, transmitted, context)
                for received, transmitted, context in zip(
                    received_grids, transmitted_grids, contexts, strict=True
                )
            ]
        )

    def estimate_channel(self, received_grid, **kwargs):
        if self.estimate_channel_fn is not None:
            return self.estimate_channel_fn(received_grid, **kwargs)
        if self.layout is None:
            return kwargs.get("channel_truth")
        return estimate_channel(
            received_grid,
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
        )

    def estimate_channel_batch(self, received_grids, **kwargs):
        if self.estimate_channel_fn is not None:
            return np.stack(
                [self.estimate_channel(value, **kwargs) for value in received_grids]
            )
        if self.layout is None:
            return kwargs.get("channel_truth")
        return estimate_channel_batch(
            received_grids,
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
        )

    def detect(self, received_grid, channel_estimate, **kwargs):
        if self.detect_fn is not None:
            return self.detect_fn(received_grid, channel_estimate, **kwargs)
        if self.layout is None:
            return received_grid
        return equalize(
            received_grid,
            channel_estimate,
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
            mode=self.equalizer,
            device=self.device,
        )

    def detect_batch(self, received_grids, channel_estimates, **kwargs):
        if self.detect_fn is not None:
            values = [
                self.detect(grid, channel, **kwargs)
                for grid, channel in zip(
                    received_grids, channel_estimates, strict=True
                )
            ]
            if values and isinstance(values[0], tuple):
                return (
                    np.stack([value[0] for value in values]),
                    [value[1] for value in values],
                )
            return np.stack(values)
        if self.layout is None:
            return received_grids
        return equalize_batch(
            received_grids,
            channel_estimates,
            kwargs["dmrs"],
            kwargs["dmrs_symbol"],
            self.layout,
            mode=self.equalizer,
            device=self.device,
        )
