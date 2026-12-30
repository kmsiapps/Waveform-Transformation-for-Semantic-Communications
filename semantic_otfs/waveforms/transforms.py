"""Canonical invertible symbol-domain transforms shared by every waveform."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


MODULATION_CODES = {"DFT_S_OFDM": 0, "OFDM": 1, "SFFT": 2}


def config_value(config: Any, key: str, default: Any = None) -> Any:
    """Read a waveform option from a dataclass/object or legacy dictionary."""
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def nearest_divisor_le_sqrt(n: int) -> int:
    root = int(np.sqrt(int(n)))
    for divisor in range(root, 0, -1):
        if int(n) % divisor == 0:
            return divisor
    return 1


def dd_to_tf(x_dd: np.ndarray) -> np.ndarray:
    return np.fft.fft(
        np.fft.ifft(x_dd, axis=1, norm="ortho"), axis=2, norm="ortho"
    )


def tf_to_dd(y_tf: np.ndarray) -> np.ndarray:
    return np.fft.ifft(
        np.fft.fft(y_tf, axis=1, norm="ortho"), axis=2, norm="ortho"
    )


def dither_seed(config: Any, base_seed: int) -> int:
    """Match both legacy framed-waveform and Magazine payload seed rules."""
    seed = int(base_seed) & 0xFFFFFFFF
    encoding_snr = config_value(config, "encoding_snr")
    pilot_power = config_value(config, "pilot_power")
    if encoding_snr is not None:
        seed ^= (int(encoding_snr) & 0xFF) << 1
    if pilot_power is not None:
        seed ^= (int(pilot_power) & 0xFF) << 9
    modulation = str(config_value(config, "baseband_mod", ""))
    seed ^= MODULATION_CODES.get(modulation, 7) << 16
    for character in str(config_value(config, "op_order", "")):
        seed = ((seed * 1315423911) ^ ord(character)) & 0xFFFFFFFF
    return seed


def dither_apply(x: np.ndarray, seed: int, inverse: bool = False) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=x.size).astype(np.float32)
    if inverse:
        theta = -theta
    return (x.reshape(-1) * np.exp(1j * theta)).astype(np.complex64).reshape(x.shape)


def interleave(
    symbols: np.ndarray, sequence: np.ndarray, decode: bool = False
) -> np.ndarray:
    if not decode:
        return symbols[sequence]
    undo = np.zeros_like(sequence)
    undo[sequence] = np.arange(sequence.size)
    return symbols[undo]


def interleave_payload_region(
    symbols: np.ndarray, sequence: np.ndarray, decode: bool = False
) -> np.ndarray:
    n_sequence = int(sequence.size)
    if symbols.size < n_sequence:
        raise ValueError("payload shorter than interleaver")
    head = interleave(symbols[:n_sequence], sequence, decode=decode)
    if symbols.size == n_sequence:
        return head.astype(np.complex64)
    return np.concatenate([head, symbols[n_sequence:]], axis=0).astype(np.complex64)


def apply_sorted_q(
    symbols: np.ndarray,
    q_sequence: np.ndarray,
    latent_side: int,
    latent_channels: int,
    decode: bool = False,
) -> np.ndarray:
    if q_sequence is None:
        raise ValueError("q_sequence is unavailable")
    expected = int(latent_side) * int(latent_side) * int(latent_channels)
    if int(symbols.size) < expected:
        raise ValueError(f"Q op expects at least {expected} symbols, got {symbols.size}")
    head = symbols[:expected]
    tail = symbols[expected:]
    grid = head.reshape(int(latent_side), int(latent_side), int(latent_channels))
    realimag = np.concatenate([grid.real, grid.imag], axis=-1).reshape(-1)
    permutation = np.asarray(q_sequence, dtype=np.int32)
    if realimag.size != permutation.size:
        raise ValueError(
            f"Q sequence length mismatch: {permutation.size} vs {realimag.size}"
        )
    if decode:
        undo = np.zeros_like(permutation)
        undo[permutation] = np.arange(permutation.size)
        realimag = realimag[undo]
    else:
        realimag = realimag[permutation]
    realimag = realimag.reshape(
        int(latent_side), int(latent_side), 2 * int(latent_channels)
    )
    output = realimag[..., : int(latent_channels)] + 1j * realimag[
        ..., int(latent_channels) :
    ]
    output = output.reshape(-1).astype(np.complex64)
    if tail.size == 0:
        return output
    return np.concatenate([output, tail.astype(np.complex64)], axis=0)


def reshape_for_u(
    iq_flat: np.ndarray,
    use_square_grid: bool,
    sqr_len: int | None = None,
    n_subcarriers: int = 72,
):
    if use_square_grid:
        sqr_len = (
            nearest_divisor_le_sqrt(iq_flat.size)
            if sqr_len is None
            else int(sqr_len)
        )
        return iq_flat.reshape(1, -1, sqr_len), int(sqr_len)
    return iq_flat.reshape(1, -1, int(n_subcarriers)), None


def apply_u(
    iq_flat: np.ndarray,
    config: Any,
    inverse: bool = False,
    sqr_len: int | None = None,
    n_subcarriers: int = 72,
):
    shaped, sqr_len = reshape_for_u(
        iq_flat,
        bool(config_value(config, "use_square_grid", False)),
        sqr_len=sqr_len,
        n_subcarriers=n_subcarriers,
    )
    modulation = str(config_value(config, "baseband_mod", "OFDM"))
    if modulation == "SFFT":
        output = tf_to_dd(shaped) if inverse else dd_to_tf(shaped)
    elif modulation == "DFT_S_OFDM":
        transform = np.fft.ifft if inverse else np.fft.fft
        output = transform(shaped, axis=-1, norm="ortho")
    else:
        output = shaped
    return output.reshape(-1).astype(np.complex64), sqr_len


def apply_transform_sequence(
    iq_flat: np.ndarray,
    config: Any,
    interleaving_sequence: np.ndarray | None,
    base_seed: int,
    q_sequence: dict[str, Any] | None = None,
    inverse: bool = False,
    sqr_len: int | None = None,
    n_subcarriers: int = 72,
):
    order = str(config_value(config, "op_order", "")).upper()
    operations = list(order if inverse else order[::-1])
    output = np.asarray(iq_flat, dtype=np.complex64)
    for operation in operations:
        if operation == "D":
            output = dither_apply(
                output, dither_seed(config, base_seed), inverse=inverse
            )
        elif operation == "P":
            if interleaving_sequence is None:
                raise ValueError("P op requires an interleaving sequence")
            output = interleave_payload_region(
                output, interleaving_sequence, decode=inverse
            )
        elif operation == "Q":
            if q_sequence is None:
                raise ValueError("Q op requires a sorted-Q sequence")
            output = apply_sorted_q(
                output,
                q_sequence["perm"],
                latent_side=q_sequence["latent_side"],
                latent_channels=q_sequence["latent_channels"],
                decode=inverse,
            )
        elif operation == "U":
            output, sqr_len = apply_u(
                output,
                config,
                inverse=inverse,
                sqr_len=sqr_len,
                n_subcarriers=n_subcarriers,
            )
        else:
            raise ValueError(f"unsupported op {operation!r}")
    return output.astype(np.complex64), sqr_len

