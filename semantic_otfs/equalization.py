"""Channel estimation and batched ZF/MMSE MIMO equalization."""

from __future__ import annotations

import numpy as np

from semantic_otfs.waveforms.numerology import FrameLayout


def estimate_channel(
    received_grid: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    frequency_smoothing: float = 1.2,
    time_smoothing: float = 0.8,
) -> np.ndarray:
    n = layout.numerology
    estimate = np.zeros(
        (
            layout.subframes,
            layout.slots_per_subframe,
            n.subcarriers,
            layout.ports,
            layout.ports,
        ),
        dtype=np.complex64,
    )
    full_index = np.arange(n.subcarriers, dtype=np.float32)
    pilot_grid = received_grid[:, :, :, dmrs_symbol, :]
    for receiver in range(layout.ports):
        for transmitter in range(layout.ports):
            pilot_index = np.arange(
                transmitter, n.subcarriers, layout.ports, dtype=np.int32
            )
            observed = pilot_grid[receiver][..., pilot_index] / dmrs.reshape(1, 1, -1)
            for subframe in range(layout.subframes):
                for slot in range(layout.slots_per_subframe):
                    values = observed[subframe, slot]
                    real = np.interp(full_index, pilot_index, values.real)
                    imag = np.interp(full_index, pilot_index, values.imag)
                    estimate[subframe, slot, :, receiver, transmitter] = real + 1j * imag

    try:
        from scipy.ndimage import gaussian_filter1d
    except ImportError:
        return estimate
    real = gaussian_filter1d(
        estimate.real, frequency_smoothing, axis=2, mode="nearest"
    )
    imag = gaussian_filter1d(
        estimate.imag, frequency_smoothing, axis=2, mode="nearest"
    )
    for axis in (0, 1):
        real = gaussian_filter1d(real, time_smoothing, axis=axis, mode="nearest")
        imag = gaussian_filter1d(imag, time_smoothing, axis=axis, mode="nearest")
    return (real + 1j * imag).astype(np.complex64)


def estimate_channel_batch(
    received_grids: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    frequency_smoothing: float = 1.2,
    time_smoothing: float = 0.8,
) -> np.ndarray:
    """Estimate channels for grids shaped ``[batch, rx, sf, slot, symbol, sc]``."""

    received_grids = np.asarray(received_grids, dtype=np.complex64)
    if received_grids.ndim != 6:
        raise ValueError("received_grids must include a leading batch dimension")
    batch_size = received_grids.shape[0]
    n = layout.numerology
    estimate = np.zeros(
        (
            batch_size,
            layout.subframes,
            layout.slots_per_subframe,
            n.subcarriers,
            layout.ports,
            layout.ports,
        ),
        dtype=np.complex64,
    )
    full_index = np.arange(n.subcarriers, dtype=np.float32)
    pilot_grid = received_grids[..., dmrs_symbol, :]
    for receiver in range(layout.ports):
        for transmitter in range(layout.ports):
            pilot_index = np.arange(
                transmitter, n.subcarriers, layout.ports, dtype=np.int32
            )
            observed = (
                np.take(pilot_grid[:, receiver], pilot_index, axis=-1)
                / dmrs.reshape(1, 1, 1, -1)
            )
            position = np.interp(
                full_index,
                pilot_index,
                np.arange(pilot_index.size, dtype=np.float32),
            )
            lower = np.floor(position).astype(np.int32)
            upper = np.ceil(position).astype(np.int32)
            weight = (position - lower).reshape(1, 1, 1, -1)
            estimate[..., receiver, transmitter] = (
                observed[..., lower] * (1.0 - weight)
                + observed[..., upper] * weight
            )

    try:
        from scipy.ndimage import gaussian_filter1d
    except ImportError:
        return estimate
    real = gaussian_filter1d(
        estimate.real, frequency_smoothing, axis=3, mode="nearest"
    )
    imag = gaussian_filter1d(
        estimate.imag, frequency_smoothing, axis=3, mode="nearest"
    )
    for axis in (1, 2):
        real = gaussian_filter1d(real, time_smoothing, axis=axis, mode="nearest")
        imag = gaussian_filter1d(imag, time_smoothing, axis=axis, mode="nearest")
    return (real + 1j * imag).astype(np.complex64)


def estimate_noise_variance(
    received_grid: np.ndarray,
    channel_estimate: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    floor: float = 1e-8,
) -> float:
    n = layout.numerology
    values = []
    for transmitter in range(layout.ports):
        pilot_index = np.arange(
            transmitter, n.subcarriers, layout.ports, dtype=np.int32
        )
        channel = np.take(
            channel_estimate[:, :, :, :, transmitter], pilot_index, axis=2
        )
        predicted = channel * dmrs.reshape(1, 1, -1, 1)
        observed = np.transpose(
            np.take(
                received_grid[:, :, :, dmrs_symbol, :], pilot_index, axis=-1
            ),
            (1, 2, 3, 0),
        )
        values.append(np.mean(np.abs(observed - predicted) ** 2))
    return float(max(float(np.mean(values)), float(floor)))


def equalizer_matrices(
    channel_estimate: np.ndarray,
    mode: str = "ZF",
    noise_variance: float = 0.0,
    floor: float = 1e-8,
    device: str = "numpy",
) -> np.ndarray:
    mode = str(mode).upper()
    if mode not in {"ZF", "MMSE"}:
        raise ValueError("equalizer mode must be ZF or MMSE")
    channel = np.asarray(channel_estimate, dtype=np.complex64)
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
        value = torch.as_tensor(channel, device=selected)
        if mode == "ZF":
            output = torch.linalg.pinv(value)
        else:
            hermitian = value.mH
            gram = hermitian @ value
            identity = torch.eye(
                gram.shape[-1], dtype=gram.dtype, device=gram.device
            )
            regularization = max(float(noise_variance), float(floor))
            output = torch.linalg.solve(gram + regularization * identity, hermitian)
        return output.detach().cpu().numpy().astype(np.complex64)

    if mode == "ZF":
        return np.linalg.pinv(channel).astype(np.complex64)
    hermitian = np.swapaxes(np.conj(channel), -1, -2)
    gram = hermitian @ channel
    identity = np.eye(gram.shape[-1], dtype=np.complex64)
    regularization = np.complex64(max(float(noise_variance), float(floor)))
    return np.linalg.solve(gram + regularization * identity, hermitian).astype(np.complex64)


def apply_equalizer(
    received_grid: np.ndarray,
    matrices: np.ndarray,
    device: str = "numpy",
) -> np.ndarray:
    received = np.asarray(received_grid, dtype=np.complex64)
    matrices = np.asarray(matrices, dtype=np.complex64)
    # [rx,sf,slot,symbol,sc] -> [sf,slot,sc,rx,symbol]
    ordered = np.transpose(received, (1, 2, 4, 0, 3))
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
        output = torch.matmul(
            torch.as_tensor(matrices, device=selected),
            torch.as_tensor(ordered, device=selected),
        ).detach().cpu().numpy()
    else:
        output = np.matmul(matrices, ordered)
    return np.transpose(output, (3, 0, 1, 4, 2)).astype(np.complex64)


def apply_equalizer_batch(
    received_grids: np.ndarray,
    matrices: np.ndarray,
    device: str = "numpy",
) -> np.ndarray:
    received = np.asarray(received_grids, dtype=np.complex64)
    matrices = np.asarray(matrices, dtype=np.complex64)
    ordered = np.transpose(received, (0, 2, 3, 5, 1, 4))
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
        output = torch.matmul(
            torch.as_tensor(matrices, device=selected),
            torch.as_tensor(ordered, device=selected),
        ).detach().cpu().numpy()
    else:
        output = np.matmul(matrices, ordered)
    return np.transpose(output, (0, 4, 1, 2, 5, 3)).astype(np.complex64)


def equalize(
    received_grid: np.ndarray,
    channel_estimate: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    mode: str = "ZF",
    device: str = "numpy",
):
    noise = (
        0.0
        if str(mode).upper() == "ZF"
        else estimate_noise_variance(
            received_grid, channel_estimate, dmrs, dmrs_symbol, layout
        )
    )
    matrices = equalizer_matrices(
        channel_estimate,
        mode=mode,
        noise_variance=noise,
        device=device,
    )
    return apply_equalizer(received_grid, matrices, device=device), {
        "mode": str(mode).upper(),
        "noise_variance": float(noise),
        "matrices": matrices,
    }


def equalize_batch(
    received_grids: np.ndarray,
    channel_estimates: np.ndarray,
    dmrs: np.ndarray,
    dmrs_symbol: int,
    layout: FrameLayout,
    mode: str = "ZF",
    device: str = "numpy",
):
    mode = str(mode).upper()
    if mode == "ZF":
        noise = np.zeros(received_grids.shape[0], dtype=np.float64)
        matrices = equalizer_matrices(
            channel_estimates, mode="ZF", device=device
        )
    else:
        noise = np.asarray(
            [
                estimate_noise_variance(grid, channel, dmrs, dmrs_symbol, layout)
                for grid, channel in zip(
                    received_grids, channel_estimates, strict=True
                )
            ]
        )
        matrices = np.stack(
            [
                equalizer_matrices(
                    channel,
                    mode=mode,
                    noise_variance=value,
                    device=device,
                )
                for channel, value in zip(channel_estimates, noise, strict=True)
            ]
        )
    equalized = apply_equalizer_batch(received_grids, matrices, device=device)
    metadata = [
        {"mode": mode, "noise_variance": float(noise[index]), "matrices": matrices[index]}
        for index in range(received_grids.shape[0])
    ]
    return equalized, metadata
