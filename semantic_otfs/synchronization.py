"""Timing and carrier-frequency synchronization for the framed waveform."""

from __future__ import annotations

import numpy as np

from semantic_otfs.waveforms.framing import (
    demodulate,
    demodulate_batch,
    demodulate_dmrs_batch,
    demodulate_dmrs_candidates,
)
from semantic_otfs.waveforms.numerology import FrameLayout


def correlate(received: np.ndarray, reference: np.ndarray) -> np.ndarray:
    try:
        from scipy.signal import correlate as scipy_correlate
    except ImportError:
        return np.abs(np.correlate(received, reference, mode="valid"))
    return np.abs(scipy_correlate(received, reference, mode="valid", method="fft"))


def timing_synchronize(
    received: np.ndarray, reference: np.ndarray, layout: FrameLayout
):
    correlation = correlate(received[0], reference)
    n = layout.numerology
    reference_offset = n.fft_size * 5 + n.first_cp_len + n.normal_cp_len * 4
    maximum_start = int(received.shape[1] - layout.frame_samples)
    first_correlation_index = int(reference_offset)
    last_correlation_index = int(
        min(correlation.size - 1, reference_offset + maximum_start)
    )
    if maximum_start < 0 or first_correlation_index > last_correlation_index:
        raise RuntimeError(
            f"received buffer cannot contain a complete frame: "
            f"rx_len={received.shape[1]}, frame_len={layout.frame_samples}"
        )
    # The frame occupies almost the entire simulated receive buffer. Searching
    # the full correlation sequence admits repeated pilots inside the frame as
    # impossible start positions. Restrict the search to starts for which a
    # complete frame fits in the buffer.
    valid_correlation = correlation[
        first_correlation_index : last_correlation_index + 1
    ]
    start = int(np.argmax(valid_correlation))
    frame = received[:, start : start + layout.frame_samples].astype(np.complex64)
    return frame, {
        "sync_idx": start,
        "sync_peak": float(np.max(valid_correlation)),
        "sync_search_max_start": maximum_start,
    }


def dmrs_metric(
    resource_grid: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
) -> float:
    reference = dmrs.reshape(1, 1, 1, -1)
    metric = 0.0
    for transmitter in range(layout.ports):
        observed = resource_grid[
            :, :, :, dmrs_symbol, transmitter :: layout.ports
        ]
        correlation = np.sum(observed * np.conj(reference), axis=-1)
        observed_power = np.sum(np.abs(observed) ** 2, axis=-1) + 1e-12
        reference_power = float(np.sum(np.abs(dmrs) ** 2)) + 1e-12
        metric += float(
            np.sum(np.abs(correlation) ** 2 / (observed_power * reference_power))
        )
    return metric


def dmrs_metric_batch(
    resource_grids: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
) -> np.ndarray:
    """Return one normalized DMRS correlation metric per candidate grid."""

    if resource_grids.ndim == 6:
        resource_grids = resource_grids[..., dmrs_symbol, :]
    if resource_grids.ndim != 5:
        raise ValueError("resource grids must include batch, port, subframe, slot, subcarrier")
    reference = dmrs.reshape(1, 1, 1, 1, -1)
    metrics = np.zeros(resource_grids.shape[0], dtype=np.float64)
    reference_power = float(np.sum(np.abs(dmrs) ** 2)) + 1e-12
    for transmitter in range(layout.ports):
        observed = resource_grids[..., transmitter :: layout.ports]
        correlation = np.sum(observed * np.conj(reference), axis=-1)
        observed_power = np.sum(np.abs(observed) ** 2, axis=-1) + 1e-12
        metrics += np.sum(
            np.abs(correlation) ** 2 / (observed_power * reference_power),
            axis=(1, 2, 3),
        )
    return metrics


def refine_timing(
    received: np.ndarray,
    coarse_start: int,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
):
    radius = int(round(4 * layout.numerology.ratio))
    best_start = int(coarse_start)
    best_metric = -np.inf
    for delta in range(-radius, radius + 1):
        start = coarse_start + delta
        if start < 0 or start + layout.frame_samples > received.shape[1]:
            continue
        frame = received[:, start : start + layout.frame_samples]
        metric = dmrs_metric(demodulate(frame, layout), dmrs, dmrs_symbol, layout)
        if metric > best_metric:
            best_metric = metric
            best_start = start
    return received[:, best_start : best_start + layout.frame_samples].astype(
        np.complex64
    ), {"sync_idx": best_start, "timing_refine_metric": float(best_metric)}


def _validate_cfo_cp_skip(cp_skip: int, layout: FrameLayout) -> int:
    value = int(cp_skip)
    maximum = min(
        layout.numerology.first_cp_len,
        layout.numerology.normal_cp_len,
    )
    if value < 0 or value >= maximum:
        raise ValueError(f"cfo_cp_skip must be in [0, {maximum - 1}]")
    return value


def estimate_fractional_cfo(
    frame: np.ndarray,
    layout: FrameLayout,
    cp_skip: int = 0,
) -> float:
    n = layout.numerology
    cp_skip = _validate_cfo_cp_skip(cp_skip, layout)
    slots = layout.subframes * layout.slots_per_subframe
    shaped = frame.reshape(layout.ports, slots, -1)
    first_cp = shaped[..., cp_skip : n.first_cp_len]
    first_signal = shaped[
        ..., n.fft_size + cp_skip : n.fft_size + n.first_cp_len
    ]
    remaining = shaped[:, :, n.fft_size + n.first_cp_len :].reshape(
        layout.ports, slots * (layout.symbols_per_slot - 1), -1
    )
    normal_cp = remaining[..., cp_skip : n.normal_cp_len]
    normal_signal = remaining[..., -n.normal_cp_len + cp_skip :]
    phase = np.angle(
        np.sum(np.conj(normal_cp) * normal_signal)
        + np.sum(np.conj(first_cp) * first_signal)
    )
    return float(phase * n.sampling_rate_hz / (2 * np.pi * n.fft_size))


def compensate_frequency(
    frame: np.ndarray, frequency_hz: float, layout: FrameLayout
) -> np.ndarray:
    if abs(float(frequency_hz)) <= 0.0:
        return frame.astype(np.complex64)
    index = np.arange(frame.shape[-1], dtype=np.float64)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * float(frequency_hz)
        * index
        / layout.numerology.sampling_rate_hz
    ).astype(np.complex64)
    return (frame * phase.reshape(1, -1)).astype(np.complex64)


def estimate_residual_cfo(frame: np.ndarray, layout: FrameLayout) -> np.ndarray:
    """Estimate one residual CFO value per slot for a single frame."""

    frame = np.asarray(frame, dtype=np.complex64)
    if frame.ndim != 2:
        raise ValueError("frame must have shape [ports, time]")
    return estimate_residual_cfo_batch(frame[None, ...], layout)[0]


def estimate_residual_cfo_batch(
    frames: np.ndarray, layout: FrameLayout
) -> np.ndarray:
    """Estimate residual CFO for frames shaped ``[batch, ports, time]``."""

    frames = np.asarray(frames, dtype=np.complex64)
    if frames.ndim != 3:
        raise ValueError("frames must have shape [batch, ports, time]")
    slots = layout.subframes * layout.slots_per_subframe
    n = layout.numerology
    dmrs_time = frames.reshape(
        frames.shape[0], frames.shape[1], slots, layout.slot_samples
    )
    dmrs_time = dmrs_time[..., n.first_cp_len : n.first_cp_len + n.fft_size]
    if slots < 2:
        return np.zeros((frames.shape[0], slots), dtype=np.float32)
    phase = np.angle(
        np.sum(
            np.conj(dmrs_time[:, :, :-1]) * dmrs_time[:, :, 1:], axis=-1
        )
        .sum(axis=1)
    )
    frequency = (
        phase
        * n.sampling_rate_hz
        / (2 * np.pi * layout.slot_samples)
    )
    return np.concatenate([frequency, frequency[:, -1:]], axis=1).astype(np.float32)


def compensate_residual_cfo(
    frame: np.ndarray, frequency_hz: np.ndarray, layout: FrameLayout
) -> np.ndarray:
    slots = layout.subframes * layout.slots_per_subframe
    if frequency_hz.size != slots:
        raise ValueError("residual CFO vector length does not match slots")
    index = np.arange(layout.slot_samples, dtype=np.float64).reshape(1, 1, -1)
    frequency = frequency_hz.astype(np.float64).reshape(1, slots, 1)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * frequency
        * index
        / layout.numerology.sampling_rate_hz
    ).astype(np.complex64)
    shaped = frame.reshape(layout.ports, slots, layout.slot_samples) * phase
    return shaped.reshape(layout.ports, -1).astype(np.complex64)


def refine_cfo(
    frame: np.ndarray,
    coarse_hz: float,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
) -> tuple[float, dict]:
    search_range_hz = 250.0
    coarse_corrected = compensate_frequency(frame, coarse_hz, layout)
    coarse_residual = estimate_residual_cfo(coarse_corrected, layout)
    coarse_mean = float(np.mean(coarse_residual))
    center = coarse_hz + float(
        np.clip(coarse_mean, -search_range_hz, search_range_hz)
    )
    candidates = np.concatenate(
        [
            np.asarray([coarse_hz]),
            np.linspace(center - search_range_hz, center + search_range_hz, 21),
        ]
    )
    index = np.arange(frame.shape[-1], dtype=np.float64)
    phases = np.exp(
        -1j
        * 2.0
        * np.pi
        * candidates.reshape(-1, 1)
        * index.reshape(1, -1)
        / layout.numerology.sampling_rate_hz
    ).astype(np.complex64)
    corrected_batch = frame[None, ...] * phases[:, None, :]
    residual_batch = estimate_residual_cfo_batch(corrected_batch, layout)
    metrics = dmrs_metric_batch(
        demodulate_dmrs_batch(corrected_batch, layout), dmrs, dmrs_symbol, layout
    )

    best_hz = coarse_hz
    best_metric = -np.inf
    best_cost = np.inf
    best_mean = coarse_mean
    for candidate, residual, metric in zip(candidates, residual_batch, metrics):
        residual_mean = float(np.mean(residual))
        cost = abs(residual_mean) + 0.25 * float(np.std(residual))
        if cost < best_cost - 1e-6 or (
            abs(cost - best_cost) <= 1e-6 and metric > best_metric
        ):
            best_hz = float(candidate)
            best_metric = metric
            best_cost = cost
            best_mean = residual_mean
    return best_hz, {
        "ffo_refine_metric": float(best_metric),
        "ffo_residual_cost": float(best_cost),
        "ffo_residual_mean_hz": float(best_mean),
    }


def synchronize(
    received: np.ndarray,
    reference: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    cfo_cp_skip: int = 0,
    cfo_refinement: bool = False,
):
    _, coarse = timing_synchronize(received, reference, layout)
    frame, timing = refine_timing(
        received, coarse["sync_idx"], dmrs, dmrs_symbol, layout
    )
    coarse_cfo = estimate_fractional_cfo(frame, layout, cp_skip=cfo_cp_skip)
    # OTA defaults to CP-only estimation; paper simulations explicitly enable
    # the DMRS candidate refinement used for their original results.
    cfo, cfo_meta = (
        refine_cfo(frame, coarse_cfo, dmrs, dmrs_symbol, layout)
        if cfo_refinement else (coarse_cfo, {})
    )
    corrected = compensate_frequency(frame, cfo, layout)
    residual = estimate_residual_cfo(corrected, layout)
    corrected = compensate_residual_cfo(corrected, residual, layout)
    metadata = {
        **coarse,
        **timing,
        **cfo_meta,
        "cfo_refinement_enabled": bool(cfo_refinement),
        "cfo_cp_skip": int(cfo_cp_skip),
        "coarse_sync_idx": int(coarse["sync_idx"]),
        "ffo_hz_coarse": float(coarse_cfo),
        "ffo_hz": float(cfo),
        "residual_cfo_mean_hz": float(np.mean(residual)),
        "residual_cfo_std_hz": float(np.std(residual)),
    }
    return demodulate(corrected, layout), metadata


def _estimate_fractional_cfo_batch(
    frames: np.ndarray,
    layout: FrameLayout,
    cp_skip: int = 0,
) -> np.ndarray:
    n = layout.numerology
    cp_skip = _validate_cfo_cp_skip(cp_skip, layout)
    slots = layout.subframes * layout.slots_per_subframe
    shaped = frames.reshape(frames.shape[0], layout.ports, slots, -1)
    first_cp = shaped[..., cp_skip : n.first_cp_len]
    first_signal = shaped[
        ..., n.fft_size + cp_skip : n.fft_size + n.first_cp_len
    ]
    remaining = shaped[..., n.fft_size + n.first_cp_len :].reshape(
        frames.shape[0],
        layout.ports,
        slots * (layout.symbols_per_slot - 1),
        -1,
    )
    normal_cp = remaining[..., cp_skip : n.normal_cp_len]
    normal_signal = remaining[..., -n.normal_cp_len + cp_skip :]
    phase = np.angle(
        np.sum(np.conj(normal_cp) * normal_signal, axis=(1, 2, 3))
        + np.sum(np.conj(first_cp) * first_signal, axis=(1, 2, 3))
    )
    return phase * n.sampling_rate_hz / (2 * np.pi * n.fft_size)


def _compensate_frequency_batch(
    frames: np.ndarray, frequency_hz: np.ndarray, layout: FrameLayout
) -> np.ndarray:
    index = np.arange(frames.shape[-1], dtype=np.float64)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * np.asarray(frequency_hz, dtype=np.float64).reshape(-1, 1)
        * index.reshape(1, -1)
        / layout.numerology.sampling_rate_hz
    ).astype(np.complex64)
    return (frames * phase[:, None, :]).astype(np.complex64)


def _compensate_residual_cfo_batch(
    frames: np.ndarray, frequency_hz: np.ndarray, layout: FrameLayout
) -> np.ndarray:
    slots = layout.subframes * layout.slots_per_subframe
    index = np.arange(layout.slot_samples, dtype=np.float64).reshape(1, 1, -1)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * np.asarray(frequency_hz, dtype=np.float64).reshape(-1, slots, 1)
        * index
        / layout.numerology.sampling_rate_hz
    ).astype(np.complex64)
    shaped = frames.reshape(
        frames.shape[0], layout.ports, slots, layout.slot_samples
    )
    return (shaped * phase[:, None]).reshape(frames.shape).astype(np.complex64)


def _cfo_candidate_metrics_torch(
    frames: np.ndarray,
    candidates: np.ndarray,
    dmrs: np.ndarray,
    layout: FrameLayout,
    device: str,
) -> np.ndarray:
    """Evaluate CFO candidates from DMRS symbols without copying full frames."""

    import torch

    selected = (
        "cuda"
        if str(device).lower() == "auto" and torch.cuda.is_available()
        else str(device)
    )
    n = layout.numerology
    slots = layout.subframes * layout.slots_per_subframe
    values = torch.as_tensor(frames, device=selected)
    values = values.reshape(
        frames.shape[0], layout.ports, slots, layout.slot_samples
    )[..., n.first_cp_len : n.first_cp_len + n.fft_size]
    slot_start = torch.arange(slots, device=selected, dtype=torch.float32)
    sample = torch.arange(n.fft_size, device=selected, dtype=torch.float32)
    absolute_index = (
        slot_start[:, None] * float(layout.slot_samples)
        + float(n.first_cp_len)
        + sample[None, :]
    )
    frequency = torch.as_tensor(candidates, device=selected, dtype=torch.float32)
    phase = torch.exp(
        torch.complex(
            torch.zeros(
                (*frequency.shape, slots, n.fft_size),
                dtype=torch.float32,
                device=selected,
            ),
            -2.0
            * torch.pi
            * frequency[..., None, None]
            * absolute_index[None, None]
            / float(n.sampling_rate_hz),
        )
    )
    corrected = values[:, None] * phase[:, :, None]
    spectrum = torch.fft.fft(corrected, dim=-1, norm="ortho")
    half = n.subcarriers // 2
    grid = torch.cat(
        (spectrum[..., -half:], spectrum[..., 1 : half + 1]), dim=-1
    ).reshape(
        frames.shape[0],
        candidates.shape[1],
        layout.ports,
        layout.subframes,
        layout.slots_per_subframe,
        n.subcarriers,
    )
    reference = torch.as_tensor(dmrs, device=selected).reshape(1, 1, 1, 1, 1, -1)
    reference_power = torch.sum(torch.abs(reference) ** 2) + 1e-12
    metrics = torch.zeros(
        frames.shape[0], candidates.shape[1], device=selected, dtype=torch.float32
    )
    for transmitter in range(layout.ports):
        observed = grid[..., transmitter :: layout.ports]
        correlation = torch.sum(observed * torch.conj(reference), dim=-1)
        observed_power = torch.sum(torch.abs(observed) ** 2, dim=-1) + 1e-12
        metrics += torch.sum(
            torch.abs(correlation) ** 2
            / (observed_power * reference_power),
            dim=(2, 3, 4),
        )
    return metrics.detach().cpu().numpy().astype(np.float64)


def _refine_cfo_batch(frames, coarse_cfo, dmrs, dmrs_symbol, layout, device):
    """DMRS candidate refinement, shared by explicitly enabled simulations."""
    batch_size = frames.shape[0]
    coarse_corrected = _compensate_frequency_batch(frames, coarse_cfo, layout)
    coarse_residual = estimate_residual_cfo_batch(coarse_corrected, layout)
    coarse_mean = np.mean(coarse_residual, axis=1)
    search_range_hz = 250.0
    center = coarse_cfo + np.clip(
        coarse_mean, -search_range_hz, search_range_hz
    )
    candidates = np.concatenate(
        [
            coarse_cfo[:, None],
            center[:, None]
            + np.linspace(-search_range_hz, search_range_hz, 21)[None, :],
        ],
        axis=1,
    )
    use_torch = str(device).lower() != "numpy"
    if use_torch:
        # A frequency correction shifts every adjacent-slot phase estimate by
        # exactly the candidate frequency. Avoid materializing 22 corrected
        # copies of each 57,600-sample frame; only the DMRS symbols are sent to
        # the GPU for the tie-breaking correlation metric.
        raw_residual = estimate_residual_cfo_batch(frames, layout)
        residual_candidates = (
            raw_residual[:, None, :] - candidates[:, :, None]
        )
        candidate_metrics = _cfo_candidate_metrics_torch(
            frames, candidates, dmrs, layout, device
        )
    else:
        index = np.arange(frames.shape[-1], dtype=np.float64)
        phases = np.exp(
            -1j
            * 2.0
            * np.pi
            * candidates[..., None]
            * index.reshape(1, 1, -1)
            / layout.numerology.sampling_rate_hz
        ).astype(np.complex64)
        corrected_candidates = (frames[:, None] * phases[:, :, None]).reshape(
            -1, layout.ports, frames.shape[-1]
        )
        residual_candidates = estimate_residual_cfo_batch(
            corrected_candidates, layout
        ).reshape(batch_size, candidates.shape[1], -1)
        candidate_metrics = dmrs_metric_batch(
            demodulate_dmrs_batch(corrected_candidates, layout),
            dmrs,
            dmrs_symbol,
            layout,
        ).reshape(batch_size, candidates.shape[1])

    best_cfo = np.empty(batch_size, dtype=np.float64)
    cfo_metadata = []
    for owner in range(batch_size):
        best = 0
        best_metric = -np.inf
        best_cost = np.inf
        best_mean = float(coarse_mean[owner])
        for candidate_index in range(candidates.shape[1]):
            residual = residual_candidates[owner, candidate_index]
            residual_mean = float(np.mean(residual))
            cost = abs(residual_mean) + 0.25 * float(np.std(residual))
            metric = float(candidate_metrics[owner, candidate_index])
            if cost < best_cost - 1e-6 or (
                abs(cost - best_cost) <= 1e-6 and metric > best_metric
            ):
                best = candidate_index
                best_metric = metric
                best_cost = cost
                best_mean = residual_mean
        best_cfo[owner] = candidates[owner, best]
        cfo_metadata.append(
            {
                "ffo_refine_metric": best_metric,
                "ffo_residual_cost": best_cost,
                "ffo_residual_mean_hz": best_mean,
            }
        )

    return best_cfo, cfo_metadata


def synchronize_batch(
    received_batch: np.ndarray,
    reference: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    device: str = "numpy",
    cfo_cp_skip: int = 0,
    cfo_refinement: bool = False,
):
    """Synchronize ``[batch, ports, time]`` frames with batched FFT work."""

    received_batch = np.asarray(received_batch, dtype=np.complex64)
    if received_batch.ndim != 3:
        raise ValueError("received_batch must have shape [batch, ports, time]")
    batch_size = received_batch.shape[0]
    coarse_metadata = []
    coarse_starts = []
    for received in received_batch:
        _, metadata = timing_synchronize(received, reference, layout)
        coarse_metadata.append(metadata)
        coarse_starts.append(metadata["sync_idx"])

    radius = int(round(4 * layout.numerology.ratio))
    candidate_owners = []
    candidate_starts = []
    for owner, coarse_start in enumerate(coarse_starts):
        for delta in range(-radius, radius + 1):
            start = coarse_start + delta
            if start < 0 or start + layout.frame_samples > received_batch.shape[-1]:
                continue
            candidate_owners.append(owner)
            candidate_starts.append(start)
    timing_metrics = dmrs_metric_batch(
        demodulate_dmrs_candidates(
            received_batch, candidate_owners, candidate_starts, layout
        ),
        dmrs, dmrs_symbol, layout
    )
    frames = []
    timing_metadata = []
    owners = np.asarray(candidate_owners)
    starts = np.asarray(candidate_starts)
    for owner in range(batch_size):
        selected = np.flatnonzero(owners == owner)
        best = selected[int(np.argmax(timing_metrics[selected]))]
        start = int(starts[best])
        frames.append(
            received_batch[owner, :, start : start + layout.frame_samples]
        )
        timing_metadata.append(
            {"sync_idx": start, "timing_refine_metric": float(timing_metrics[best])}
        )
    frames = np.stack(frames).astype(np.complex64)

    coarse_cfo = _estimate_fractional_cfo_batch(
        frames, layout, cp_skip=cfo_cp_skip
    )
    if cfo_refinement:
        best_cfo, cfo_metadata = _refine_cfo_batch(
            frames, coarse_cfo, dmrs, dmrs_symbol, layout, device
        )
    else:
        best_cfo = coarse_cfo
        cfo_metadata = [{} for _ in range(batch_size)]
    corrected = _compensate_frequency_batch(frames, best_cfo, layout)
    residual = estimate_residual_cfo_batch(corrected, layout)
    corrected = _compensate_residual_cfo_batch(corrected, residual, layout)
    metadata = []
    for owner in range(batch_size):
        metadata.append(
            {
                **coarse_metadata[owner],
                **timing_metadata[owner],
                **cfo_metadata[owner],
                "cfo_refinement_enabled": bool(cfo_refinement),
                "cfo_cp_skip": int(cfo_cp_skip),
                "coarse_sync_idx": int(coarse_metadata[owner]["sync_idx"]),
                "ffo_hz_coarse": float(coarse_cfo[owner]),
                "ffo_hz": float(best_cfo[owner]),
                "residual_cfo_mean_hz": float(np.mean(residual[owner])),
                "residual_cfo_std_hz": float(np.std(residual[owner])),
            }
        )
    return demodulate_batch(corrected, layout), metadata
