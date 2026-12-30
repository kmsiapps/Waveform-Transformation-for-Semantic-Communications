"""Lightweight NumPy channels for smoke tests and baseline experiments."""

from __future__ import annotations

import numpy as np

from semantic_otfs.channels.base import Channel
from semantic_otfs.types import ChannelRealization, TrialContext, TxFrame


def add_awgn(samples: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.complex64)
    signal_power = float(np.mean(np.abs(samples) ** 2))
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    noise_std = np.sqrt(noise_power / 2.0)
    noise = (
        rng.normal(0.0, noise_std, size=samples.shape)
        + 1j * rng.normal(0.0, noise_std, size=samples.shape)
    ).astype(np.complex64)
    return (samples + noise).astype(np.complex64)


def apply_mimo_taps(samples: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Apply taps shaped ``[lag, rx, tx]`` to samples shaped ``[time, tx]``."""
    samples = np.asarray(samples, dtype=np.complex64)
    taps = np.asarray(taps, dtype=np.complex64)
    was_one_dimensional = samples.ndim == 1
    if was_one_dimensional:
        samples = samples[:, None]
    if samples.ndim != 2 or taps.ndim != 3:
        raise ValueError(f"expected samples [time,tx] and taps [lag,rx,tx], got {samples.shape}, {taps.shape}")
    if samples.shape[1] != taps.shape[2]:
        raise ValueError(f"transmit antenna mismatch: {samples.shape[1]} != {taps.shape[2]}")
    output = np.zeros((samples.shape[0] + taps.shape[0] - 1, taps.shape[1]), dtype=np.complex64)
    for rx_index in range(taps.shape[1]):
        for tx_index in range(taps.shape[2]):
            output[:, rx_index] += np.convolve(samples[:, tx_index], taps[:, rx_index, tx_index])
    if was_one_dimensional and output.shape[1] == 1:
        return output[:, 0]
    return output


def apply_mimo_taps_batch(
    samples: np.ndarray,
    taps: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """FFT-convolve ``[batch,time,tx]`` samples with ``[batch,lag,rx,tx]`` taps."""
    samples = np.asarray(samples, dtype=np.complex64)
    taps = np.asarray(taps, dtype=np.complex64)
    one_dimensional = samples.ndim == 2
    if samples.ndim == 2:
        samples = samples[:, :, None]
    if taps.ndim == 3:
        taps = np.broadcast_to(taps[None], (samples.shape[0], *taps.shape))
    if samples.ndim != 3 or taps.ndim != 4:
        raise ValueError(
            f"expected samples [batch,time,tx] and taps [batch,lag,rx,tx], "
            f"got {samples.shape}, {taps.shape}"
        )
    if samples.shape[0] != taps.shape[0] or samples.shape[2] != taps.shape[3]:
        raise ValueError("batch or transmit-antenna mismatch")
    output_size = samples.shape[1] + taps.shape[1] - 1

    use_torch = str(device).lower() != "numpy"
    try:
        import torch
    except ImportError:
        use_torch = False
    if use_torch:
        selected = (
            "cuda"
            if str(device).lower() == "auto" and torch.cuda.is_available()
            else ("cpu" if str(device).lower() == "auto" else str(device))
        )
        sample_tensor = torch.as_tensor(samples, device=selected)
        tap_tensor = torch.as_tensor(taps, device=selected)
        sample_spectrum = torch.fft.fft(sample_tensor, n=output_size, dim=1)
        tap_spectrum = torch.fft.fft(tap_tensor, n=output_size, dim=1)
        output_spectrum = torch.einsum("bft,bfrt->bfr", sample_spectrum, tap_spectrum)
        output = torch.fft.ifft(output_spectrum, n=output_size, dim=1)
        result = output.detach().cpu().numpy().astype(np.complex64)
        return result[..., 0] if one_dimensional and result.shape[-1] == 1 else result

    sample_spectrum = np.fft.fft(samples, n=output_size, axis=1)
    tap_spectrum = np.fft.fft(taps, n=output_size, axis=1)
    output_spectrum = np.einsum("bft,bfrt->bfr", sample_spectrum, tap_spectrum)
    result = np.fft.ifft(output_spectrum, n=output_size, axis=1).astype(np.complex64)
    return result[..., 0] if one_dimensional and result.shape[-1] == 1 else result


class AWGNChannel(Channel):
    name = "AWGN"

    def __init__(self, snr_db: float):
        self.snr_db = float(snr_db)

    def realize(self, tx_frame: TxFrame, context: TrialContext, rng: np.random.Generator):
        del tx_frame, context, rng
        return ChannelRealization(metadata={"kind": "AWGN", "snr_db": self.snr_db})

    def propagate(self, tx_frame, realization, context, noise_rng):
        del realization
        return add_awgn(
            tx_frame.samples,
            context.metadata.get("snr_db", self.snr_db),
            noise_rng,
        )


class TappedChannel(Channel):
    name = "tapped"

    def __init__(
        self,
        taps: np.ndarray,
        snr_db: float | None = None,
        device: str = "auto",
    ):
        taps = np.asarray(taps, dtype=np.complex64)
        if taps.ndim == 1:
            taps = taps[:, None, None]
        if taps.ndim != 3:
            raise ValueError("taps must be [lag], [lag,rx,tx]")
        self.taps = taps
        self.snr_db = None if snr_db is None else float(snr_db)
        self.device = str(device)

    def realize(self, tx_frame, context, rng):
        del tx_frame, context, rng
        return ChannelRealization(taps=self.taps.copy(), metadata={"kind": self.name, "snr_db": self.snr_db})

    def propagate(self, tx_frame, realization, context, noise_rng):
        del context
        output = apply_mimo_taps(tx_frame.samples, realization.taps)
        if self.snr_db is not None:
            output = add_awgn(output, self.snr_db, noise_rng)
        return output

    def propagate_batch(self, tx_frames, realizations, contexts, noise_rngs):
        del contexts
        shapes = {np.asarray(frame.samples).shape for frame in tx_frames}
        tap_shapes = {np.asarray(item.taps).shape for item in realizations}
        if len(shapes) != 1 or len(tap_shapes) != 1:
            return super().propagate_batch(
                tx_frames, realizations, [None] * len(tx_frames), noise_rngs
            )
        samples = np.stack([np.asarray(frame.samples) for frame in tx_frames])
        taps = np.stack([np.asarray(item.taps) for item in realizations])
        output = apply_mimo_taps_batch(samples, taps, device=self.device)
        if self.snr_db is not None:
            output = np.stack(
                [add_awgn(value, self.snr_db, rng) for value, rng in zip(output, noise_rngs, strict=True)]
            )
        return [value for value in output]
