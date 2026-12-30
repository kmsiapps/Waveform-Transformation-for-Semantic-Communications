"""3GPP TR 38.901 TDL/CDL adapters for the NumPy waveform simulator.

The installed Sionna 1.x implementation generates standardized path
coefficients and delays. This adapter converts the continuous-delay CIR to a
causal discrete-time MIMO impulse response using Sionna's sinc interpolation.
"""

from dataclasses import dataclass

import numpy as np

from semantic_otfs.channels.sionna_backend import load_sionna_stack, panel_array


STANDARD_REFERENCE = "3GPP TR 38.901, Clause 7.7"
_SUPPORTED_FAMILIES = {"TDL", "CDL"}
_SUPPORTED_PROFILES = {"A", "B", "C", "D", "E"}
_MODEL_CACHE = {}


@dataclass
class ThreeGPPChannelRealization:
    taps: np.ndarray
    reference_delay_samples: int
    metadata: dict


def _build_model(
    family,
    profile,
    delay_spread_s,
    carrier_frequency_hz,
    num_rx_ant,
    num_tx_ant,
    direction,
    antenna_pattern,
    device,
):
    stack = load_sionna_stack(device)
    key = (
        family,
        profile,
        float(delay_spread_s),
        float(carrier_frequency_hz),
        int(num_rx_ant),
        int(num_tx_ant),
        str(direction),
        str(antenna_pattern),
        stack["device"],
    )
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if family == "TDL":
        model = stack["TDL"](
            model=profile,
            delay_spread=float(delay_spread_s),
            carrier_frequency=float(carrier_frequency_hz),
            min_speed=0.0,
            max_speed=0.0,
            num_rx_ant=int(num_rx_ant),
            num_tx_ant=int(num_tx_ant),
            precision="single",
        )
    else:
        direction = str(direction).lower()
        if direction == "downlink":
            bs_array = panel_array(
                stack["PanelArray"], num_tx_ant, carrier_frequency_hz, antenna_pattern
            )
            ut_array = panel_array(
                stack["PanelArray"], num_rx_ant, carrier_frequency_hz, antenna_pattern
            )
        elif direction == "uplink":
            ut_array = panel_array(
                stack["PanelArray"], num_tx_ant, carrier_frequency_hz, antenna_pattern
            )
            bs_array = panel_array(
                stack["PanelArray"], num_rx_ant, carrier_frequency_hz, antenna_pattern
            )
        else:
            raise ValueError(f"direction must be downlink or uplink, got {direction!r}")
        model = stack["CDL"](
            model=profile,
            delay_spread=float(delay_spread_s),
            carrier_frequency=float(carrier_frequency_hz),
            ut_array=ut_array,
            bs_array=bs_array,
            direction=direction,
            min_speed=0.0,
            max_speed=0.0,
            precision="single",
        )

    _MODEL_CACHE[key] = model
    return model


def generate_channels(
    family,
    profile,
    delay_spread_s,
    carrier_frequency_hz,
    sampling_rate_hz,
    num_rx_ant,
    num_tx_ant,
    seeds,
    batch_seed=None,
    normalize=True,
    direction="downlink",
    antenna_pattern="omni",
    device="auto",
):
    """Generate a deterministic batch of zero-speed 3GPP realizations."""
    family = str(family).upper()
    profile = str(profile).upper()
    if family not in _SUPPORTED_FAMILIES:
        raise ValueError(f"family must be TDL or CDL, got {family!r}")
    if profile not in _SUPPORTED_PROFILES:
        raise ValueError(f"profile must be A, B, C, D, or E, got {profile!r}")
    if float(delay_spread_s) <= 0.0:
        raise ValueError("delay_spread_s must be positive")
    if float(carrier_frequency_hz) <= 0.0 or float(sampling_rate_hz) <= 0.0:
        raise ValueError("carrier and sampling frequencies must be positive")

    seeds = [int(value) for value in seeds]
    if not seeds:
        return []
    stack = load_sionna_stack(device)
    tf = stack["tf"]
    effective_batch_seed = int(seeds[0] if batch_seed is None else batch_seed)
    tf.random.set_seed(effective_batch_seed)
    stack["config"].seed = effective_batch_seed

    model = _build_model(
        family,
        profile,
        delay_spread_s,
        carrier_frequency_hz,
        num_rx_ant,
        num_tx_ant,
        direction,
        antenna_pattern,
        device,
    )
    coefficients, delays = model(
        batch_size=len(seeds),
        num_time_steps=1,
        sampling_frequency=float(sampling_rate_hz),
    )

    delays_batch = np.asarray(delays.numpy()[:, 0, 0], dtype=np.float64)
    maximum_delays_s = np.max(delays_batch, axis=1)
    l_min = -6
    l_max = int(
        np.ceil(float(sampling_rate_hz) * float(np.max(maximum_delays_s)))
    ) + 6
    time_channel = stack["cir_to_time_channel"](
        float(sampling_rate_hz),
        coefficients,
        delays,
        l_min,
        l_max,
        normalize=bool(normalize),
    )

    # [batch, rx, rx_ant, tx, tx_ant, time, lag] -> [lag, rx_ant, tx_ant].
    taps_batch = np.asarray(
        time_channel.numpy()[:, 0, :, 0, :, 0, :], dtype=np.complex64
    )
    taps_batch = np.transpose(taps_batch, (0, 3, 1, 2)).astype(np.complex64)
    if not np.all(np.isfinite(taps_batch)):
        raise RuntimeError("3GPP channel generation produced non-finite taps")

    output = []
    for index, seed in enumerate(seeds):
        delays_np = delays_batch[index]
        maximum_delay_s = float(maximum_delays_s[index])
        individual_l_max = int(
            np.ceil(float(sampling_rate_hz) * maximum_delay_s)
        ) + 6
        taps = taps_batch[index, : individual_l_max - l_min + 1]
        aggregate_power = float(np.mean(np.sum(np.abs(taps) ** 2, axis=0)))
        metadata = {
            "standard": STANDARD_REFERENCE,
            "implementation": "Sionna",
            "sionna_version": str(stack["sionna"].__version__),
            "sionna_device": stack["device"],
            "family": family,
            "profile": profile,
            "los": bool(profile in {"D", "E"}),
            "delay_spread_s": float(delay_spread_s),
            "carrier_frequency_hz": float(carrier_frequency_hz),
            "sampling_rate_hz": float(sampling_rate_hz),
            "num_rx_ant": int(num_rx_ant),
            "num_tx_ant": int(num_tx_ant),
            "direction": str(direction).lower(),
            "antenna_geometry": (
                "TDL independent antenna links"
                if family == "TDL"
                else f"{num_tx_ant}x{num_rx_ant} single-polarized 0.5-lambda ULA, {antenna_pattern} elements"
            ),
            "block_fading_speed_mps": 0.0,
            "normalize_discrete_channel": bool(normalize),
            "num_paths": int(coefficients.shape[-2]),
            "path_delays_s": delays_np.tolist(),
            "maximum_path_delay_s": maximum_delay_s,
            "discrete_l_min": int(l_min),
            "discrete_l_max": int(individual_l_max),
            "reference_delay_samples": int(-l_min),
            "num_discrete_taps": int(taps.shape[0]),
            "aggregate_discrete_power": aggregate_power,
            "seed": seed,
            "batch_seed": effective_batch_seed,
            "batch_generation_size": len(seeds),
        }
        output.append(
            ThreeGPPChannelRealization(
                taps=taps,
                reference_delay_samples=int(-l_min),
                metadata=metadata,
            )
        )
    return output


def generate_channel(
    family,
    profile,
    delay_spread_s,
    carrier_frequency_hz,
    sampling_rate_hz,
    num_rx_ant,
    num_tx_ant,
    seed,
    normalize=True,
    direction="downlink",
    antenna_pattern="omni",
    device="auto",
):
    """Generate one realization through the same deterministic batch path."""

    return generate_channels(
        family=family,
        profile=profile,
        delay_spread_s=delay_spread_s,
        carrier_frequency_hz=carrier_frequency_hz,
        sampling_rate_hz=sampling_rate_hz,
        num_rx_ant=num_rx_ant,
        num_tx_ant=num_tx_ant,
        seeds=[seed],
        batch_seed=seed,
        normalize=normalize,
        direction=direction,
        antenna_pattern=antenna_pattern,
        device=device,
    )[0]


def unwrap_channel_taps(realization):
    if isinstance(realization, ThreeGPPChannelRealization):
        return realization.taps
    return np.asarray(realization)


def reference_delay_samples(realization):
    if isinstance(realization, ThreeGPPChannelRealization):
        return int(realization.reference_delay_samples)
    return 0


def realization_metadata(realization):
    if isinstance(realization, ThreeGPPChannelRealization):
        return dict(realization.metadata)
    return {}
