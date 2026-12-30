"""Resource-grid construction and OFDM modulation without global settings."""

from __future__ import annotations

import numpy as np

from semantic_otfs.waveforms.numerology import FrameLayout


POWER = 1 / 64 / 1.3
POWER_NORMS = {
    1: 1.0,
    2: np.sqrt(10 ** (2 / 10)),
    4: np.sqrt(10 ** (6 / 10)),
    8: np.sqrt(10 ** (8 / 10)),
}
WOLA_WINDOW_LEN = 8


def zadoff_chu(length: int, root: int = 25) -> np.ndarray:
    index = np.arange(length)
    phase = -np.pi * root * index * (index + 1) / length
    return (np.cos(phase) + 1j * np.sin(phase)).astype(np.complex64)


def synchronization_sequence(length: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (2 * rng.integers(0, 2, size=length) - 1 + 0.0j).astype(np.complex64)


def build_resource_grid(layout: FrameLayout):
    n = layout.numerology
    shape = (
        layout.ports,
        layout.subframes,
        layout.slots_per_subframe,
        layout.symbols_per_slot,
        n.subcarriers,
    )
    resource = np.zeros(shape, dtype=np.complex64)
    data_mask = np.ones(shape, dtype=bool)
    resource[:, 0, 0, :, :] = 0
    if layout.reserve_last_slot:
        resource[:, -1, -1, :, :] = 0
    data_mask[:, 0, 0, :, :] = False
    if layout.reserve_last_slot:
        data_mask[:, -1, -1, :, :] = False

    pss = np.zeros(n.subcarriers, dtype=np.complex64)
    pss_start = n.subcarriers - 63 - ((n.subcarriers - 63) // 2)
    pss[pss_start : pss_start + 62] = zadoff_chu(62, 25)
    sss0 = np.zeros(n.subcarriers, dtype=np.complex64)
    sss1 = np.zeros(n.subcarriers, dtype=np.complex64)
    sss0[pss_start : pss_start + 62] = synchronization_sequence(62, 0)
    sss1[pss_start : pss_start + 62] = synchronization_sequence(62, 1)
    sync_subframes = (0, 5) if layout.secondary_sync else (0,)
    for subframe in sync_subframes:
        resource[:, subframe, 0, 6, :] = pss
        data_mask[:, subframe, 0, 6, :] = False
    resource[:, 0, 0, 5, :] = sss0
    data_mask[:, 0, 0, 5, :] = False
    if layout.secondary_sync:
        resource[:, 5, 0, 5, :] = sss1
        data_mask[:, 5, 0, 5, :] = False

    dmrs_symbol = 0
    dmrs = zadoff_chu(n.subcarriers // layout.ports, 1)
    for antenna in range(layout.ports):
        resource[antenna, :, :, dmrs_symbol, :] = 0
        data_mask[antenna, :, :, dmrs_symbol, :] = False
        resource[antenna, :, :, dmrs_symbol, antenna :: layout.ports] = dmrs.reshape(
            1, 1, -1
        )
    return resource, data_mask, dmrs, dmrs_symbol


def payload_indices(data_mask: np.ndarray) -> tuple[np.ndarray, ...]:
    # Preserve the paper code's sf/slot/symbol/subcarrier/antenna ordering.
    ordered = np.transpose(data_mask, (1, 2, 3, 4, 0))
    coordinates = np.argwhere(ordered)
    return (
        coordinates[:, 4],
        coordinates[:, 0],
        coordinates[:, 1],
        coordinates[:, 2],
        coordinates[:, 3],
    )


def insert_payload(
    resource_grid: np.ndarray,
    indices: tuple[np.ndarray, ...],
    payload: np.ndarray,
) -> np.ndarray:
    if payload.size > indices[0].size:
        raise ValueError("payload exceeds frame capacity")
    output = resource_grid.copy()
    selected = tuple(axis[: payload.size] for axis in indices)
    output[selected] = payload
    return output


def extract_payload(
    resource_grid: np.ndarray,
    indices: tuple[np.ndarray, ...],
    payload_length: int,
) -> np.ndarray:
    selected = tuple(axis[:payload_length] for axis in indices)
    return np.asarray(resource_grid[selected], dtype=np.complex64)


def apply_payload_block_offsets(
    resource_grid: np.ndarray,
    indices: tuple[np.ndarray, ...],
    block_size: int,
    offsets: np.ndarray,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Cyclically offset consecutive payload blocks on the resource grid.

    This operation is deliberately applied after waveform-specific transmit
    processing and before the physical resource mapping is exposed to the
    channel.  Applying the inverse before waveform-specific receive processing
    makes it a common resource-origin counterbalance for every waveform.
    """

    block_size = int(block_size)
    values = np.asarray(offsets, dtype=np.int64).reshape(-1)
    if block_size <= 0 or values.size == 0:
        raise ValueError("payload block offsets require a positive block size")
    payload_length = block_size * values.size
    if payload_length > indices[0].size:
        raise ValueError("offset payload blocks exceed frame capacity")
    output = np.asarray(resource_grid, dtype=np.complex64).copy()
    selected = tuple(axis[:payload_length] for axis in indices)
    payload = np.asarray(output[selected], dtype=np.complex64).reshape(
        values.size, block_size
    )
    direction = -1 if inverse else 1
    shifted = np.stack(
        [
            np.roll(block, direction * (int(offset) % block_size))
            for block, offset in zip(payload, values, strict=True)
        ]
    ).astype(np.complex64)
    output[selected] = shifted.reshape(-1)
    return output


def apply_resource_dft_spreading(
    resource_grid: np.ndarray,
    data_mask: np.ndarray,
    inverse: bool = False,
) -> np.ndarray:
    """Apply unitary DFT spreading within each data-bearing OFDM symbol.

    Pilot and synchronization resource elements are never mixed with payload
    data. Fully occupied symbols are handled in one batched FFT; the small
    fallback loop also supports partially occupied symbols.
    """

    output = np.asarray(resource_grid, dtype=np.complex64).copy()
    mask = np.asarray(data_mask, dtype=bool)
    if output.shape != mask.shape:
        raise ValueError("resource_grid and data_mask must have the same shape")
    transform = np.fft.ifft if inverse else np.fft.fft
    occupied = np.any(mask, axis=-1)
    full = np.all(mask, axis=-1)
    if np.any(full):
        output[full] = transform(output[full], axis=-1, norm="ortho").astype(
            np.complex64
        )
    for coordinate in np.argwhere(occupied & ~full):
        index = tuple(int(value) for value in coordinate)
        active = mask[index]
        values = output[index]
        values[active] = transform(values[active], norm="ortho").astype(
            np.complex64
        )
        output[index] = values
    return output


def _map_subcarriers(resource_grid: np.ndarray, fft_size: int) -> np.ndarray:
    output = np.zeros((*resource_grid.shape[:-1], fft_size), dtype=np.complex64)
    half = resource_grid.shape[-1] // 2
    output[..., 1 : half + 1] = resource_grid[..., half:]
    output[..., -half:] = resource_grid[..., :half]
    return output


def _serialize_cp(time_symbols: np.ndarray, layout: FrameLayout) -> np.ndarray:
    """Serialize OFDM symbols with the paper numerology's cyclic prefixes."""

    n = layout.numerology
    first = np.concatenate(
        [time_symbols[..., 0:1, -n.first_cp_len :], time_symbols[..., 0:1, :]],
        axis=-1,
    )
    normal = np.concatenate(
        [time_symbols[..., 1:, -n.normal_cp_len :], time_symbols[..., 1:, :]],
        axis=-1,
    )
    with_cp = np.concatenate(
        [
            first.reshape(
                layout.ports, layout.subframes, layout.slots_per_subframe, -1
            ),
            normal.reshape(
                layout.ports, layout.subframes, layout.slots_per_subframe, -1
            ),
        ],
        axis=-1,
    )
    return with_cp.reshape(layout.ports, -1).astype(np.complex64)


def _serialize_wola(
    time_symbols: np.ndarray,
    layout: FrameLayout,
    window_len: int = WOLA_WINDOW_LEN,
) -> np.ndarray:
    """Raised-cosine cyclic-suffix WOLA with nominal frame length."""

    n = layout.numerology
    window_len = int(window_len)
    if window_len <= 0 or window_len > min(n.first_cp_len, n.normal_cp_len):
        raise ValueError(
            f"WOLA window_len must be in [1, {min(n.first_cp_len, n.normal_cp_len)}]"
        )
    symbols = time_symbols.reshape(layout.ports, -1, n.fft_size)
    nominal_len = layout.frame_samples
    output = np.zeros((layout.ports, nominal_len + window_len), np.complex64)
    phase = (np.arange(window_len, dtype=np.float32) + 0.5) / window_len
    rise = np.sin(0.5 * np.pi * phase) ** 2
    fall = rise[::-1]
    cursor = 0
    for symbol_index in range(symbols.shape[1]):
        cp_len = (
            n.first_cp_len
            if symbol_index % layout.symbols_per_slot == 0
            else n.normal_cp_len
        )
        useful = symbols[:, symbol_index]
        extended = np.concatenate(
            [useful[:, -cp_len:], useful, useful[:, :window_len]], axis=-1
        )
        window = np.ones(extended.shape[-1], dtype=np.float32)
        window[:window_len] = rise
        window[-window_len:] = fall
        output[:, cursor : cursor + extended.shape[-1]] += extended * window
        cursor += cp_len + n.fft_size
    return output[:, :nominal_len]


def _fofdm_filter(layout: FrameLayout, filter_len: int = 129) -> np.ndarray:
    """Hann-windowed sinc prototype used by the Tx-f-OFDM baseline."""

    filter_len = int(filter_len)
    if filter_len < 3 or filter_len % 2 != 1:
        raise ValueError("f-OFDM filter_len must be odd and at least three")
    n = layout.numerology
    cutoff_hz = (n.subcarriers / 2.0 + 2.0) * n.scs_khz * 1e3
    normalized = cutoff_hz / n.sampling_rate_hz
    index = np.arange(filter_len, dtype=np.float64) - (filter_len - 1) / 2.0
    taps = 2.0 * normalized * np.sinc(2.0 * normalized * index)
    taps *= np.hanning(filter_len)
    taps /= np.sum(taps)
    return taps


def _filter_fofdm(
    samples: np.ndarray, layout: FrameLayout, filter_len: int = 129
) -> np.ndarray:
    """Filter, group-delay align, and energy-normalize one CP-OFDM burst."""

    taps = _fofdm_filter(layout, filter_len)
    delay = (len(taps) - 1) // 2
    output = np.empty_like(samples)
    for port in range(samples.shape[0]):
        full = np.convolve(samples[port], taps, mode="full")
        output[port] = full[delay : delay + samples.shape[1]]
    source_energy = float(np.sum(np.abs(samples) ** 2)) + 1e-20
    output_energy = float(np.sum(np.abs(output) ** 2)) + 1e-20
    output *= np.sqrt(source_energy / output_energy)
    return output.astype(np.complex64)


def modulate(
    resource_grid: np.ndarray,
    layout: FrameLayout,
    tx_shaping: str = "OFDM",
) -> np.ndarray:
    n = layout.numerology
    frequency = _map_subcarriers(resource_grid, n.fft_size)
    time = np.fft.ifft(frequency, axis=-1, norm="ortho").astype(np.complex64)
    raw = _serialize_cp(time, layout)
    shaping = str(tx_shaping).upper()
    if shaping == "OFDM":
        output = raw
    elif shaping == "WOLA":
        output = _serialize_wola(time, layout)
        output *= np.sqrt(
            (float(np.sum(np.abs(raw) ** 2)) + 1e-20)
            / (float(np.sum(np.abs(output) ** 2)) + 1e-20)
        )
    elif shaping == "FOFDM":
        output = _filter_fofdm(raw, layout)
    else:
        raise ValueError("tx_shaping must be OFDM, WOLA, or FOFDM")
    output *= np.sqrt(POWER) / POWER_NORMS[layout.pilot_power]
    return output.astype(np.complex64)


def demodulate(samples: np.ndarray, layout: FrameLayout) -> np.ndarray:
    """Demodulate one frame shaped ``[ports, time]``."""

    samples = np.asarray(samples, dtype=np.complex64)
    if samples.ndim != 2:
        raise ValueError("samples must have shape [ports, time]")
    return demodulate_batch(samples[None, ...], layout)[0]


def demodulate_batch(samples: np.ndarray, layout: FrameLayout) -> np.ndarray:
    """Demodulate frames shaped ``[batch, ports, time]`` in one FFT call."""

    n = layout.numerology
    samples = np.asarray(samples, dtype=np.complex64)
    if samples.ndim != 3:
        raise ValueError("samples must have shape [batch, ports, time]")
    batch, ports = samples.shape[:2]
    shaped = samples.reshape(
        batch, ports, layout.subframes * layout.slots_per_subframe, -1
    )
    shaped = shaped[..., n.first_cp_len - n.normal_cp_len :]
    shaped = shaped.reshape(
        batch,
        ports,
        layout.subframes * layout.slots_per_subframe * layout.symbols_per_slot,
        -1,
    )
    shaped = shaped[..., n.normal_cp_len :]
    frequency = np.fft.fft(shaped, axis=-1, norm="ortho").astype(np.complex64)
    frequency = frequency.reshape(
        batch,
        ports,
        layout.subframes,
        layout.slots_per_subframe,
        layout.symbols_per_slot,
        n.fft_size,
    )
    output = np.zeros((*frequency.shape[:-1], n.subcarriers), dtype=np.complex64)
    half = n.subcarriers // 2
    output[..., half:] = frequency[..., 1 : half + 1]
    output[..., :half] = frequency[..., -half:]
    return output


def demodulate_dmrs_batch(samples: np.ndarray, layout: FrameLayout) -> np.ndarray:
    """Demodulate only the first (DMRS) symbol of every slot.

    This avoids transforming the other six symbols during CFO candidate search.
    Input is ``[batch, ports, time]`` and output is
    ``[batch, ports, subframe, slot, subcarrier]``.
    """

    n = layout.numerology
    samples = np.asarray(samples, dtype=np.complex64)
    if samples.ndim != 3:
        raise ValueError("samples must have shape [batch, ports, time]")
    batch, ports = samples.shape[:2]
    slots = layout.subframes * layout.slots_per_subframe
    shaped = samples.reshape(batch, ports, slots, layout.slot_samples)
    symbol = shaped[..., n.first_cp_len : n.first_cp_len + n.fft_size]
    frequency = np.fft.fft(symbol, axis=-1, norm="ortho").astype(np.complex64)
    output = np.zeros((*frequency.shape[:-1], n.subcarriers), dtype=np.complex64)
    half = n.subcarriers // 2
    output[..., half:] = frequency[..., 1 : half + 1]
    output[..., :half] = frequency[..., -half:]
    return output.reshape(
        batch, ports, layout.subframes, layout.slots_per_subframe, n.subcarriers
    )


def demodulate_dmrs_candidates(
    received: np.ndarray,
    owners: list[int],
    starts: list[int],
    layout: FrameLayout,
) -> np.ndarray:
    """Gather only DMRS samples for candidate frame starts, then use the same FFT.

    Timing search needs one symbol per slot. Copying entire candidate frames
    would copy the other six symbols too, for every candidate timing offset.
    Keep the FFT precision, normalization and subcarrier order identical to
    ``demodulate_dmrs_batch`` so candidate rankings remain unchanged.
    """
    n = layout.numerology
    received = np.asarray(received, dtype=np.complex64)
    if received.ndim != 3 or len(owners) != len(starts) or not owners:
        raise ValueError("expected received [batch, ports, time] and paired candidates")
    slots = layout.subframes * layout.slots_per_subframe
    offsets = (
        np.arange(slots)[:, None] * layout.slot_samples
        + n.first_cp_len
        + np.arange(n.fft_size)[None, :]
    )
    symbols = np.stack([
        received[owner][:, start + offsets]
        for owner, start in zip(owners, starts, strict=True)
    ])
    frequency = np.fft.fft(symbols, axis=-1, norm="ortho").astype(np.complex64)
    output = np.zeros((*frequency.shape[:-1], n.subcarriers), dtype=np.complex64)
    half = n.subcarriers // 2
    output[..., half:] = frequency[..., 1 : half + 1]
    output[..., :half] = frequency[..., -half:]
    return output.reshape(
        len(owners), received.shape[1], layout.subframes,
        layout.slots_per_subframe, n.subcarriers,
    )


def sync_reference(
    resource_grid: np.ndarray,
    layout: FrameLayout,
    tx_shaping: str = "OFDM",
) -> np.ndarray:
    n = layout.numerology
    shaping = str(tx_shaping).upper()
    if shaping != "OFDM":
        frame = modulate(resource_grid, layout, tx_shaping=shaping)
        start = (
            n.first_cp_len
            + n.fft_size
            + 4 * (n.normal_cp_len + n.fft_size)
        )
        return frame[0, start : layout.slot_samples].astype(np.complex64)

    frequency = _map_subcarriers(resource_grid, n.fft_size)
    time = np.fft.ifft(frequency, axis=-1, norm="ortho").astype(np.complex64)
    normal = np.concatenate(
        [time[..., 1:, -n.normal_cp_len :], time[..., 1:, :]], axis=-1
    )
    normal *= np.sqrt(POWER) / POWER_NORMS[layout.pilot_power]
    return normal[0, 0, 0, 4:, :].reshape(-1).astype(np.complex64)
