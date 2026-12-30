"""3GPP TR 38.901 UMi/UMa/RMa adapters for the NumPy waveform simulator.

This module intentionally uses Sionna's full system-level ``UMi`` and ``UMa``
classes, rather than treating scenario names as labels for a TDL/CDL profile. A fresh
single-sector topology and CIR are generated for every seed. Absolute pathloss
and shadow fading are disabled because the waveform simulator separately sets
the received SNR; LOS/O2I state, LSPs, clusters, rays, delays, and angles remain
scenario-generated. The resulting CIR is normalized when it is discretized.
"""

from dataclasses import dataclass

import numpy as np

from semantic_otfs.channels.sionna_backend import load_sionna_stack, panel_array


STANDARD_REFERENCE = "3GPP TR 38.901, Clauses 7.2--7.6"
_SUPPORTED_SCENARIOS = {"UMI": "UMi", "UMA": "UMa", "RMA": "RMa"}
_MODEL_CACHE = {}


@dataclass
class ThreeGPPScenarioRealization:
    taps: np.ndarray
    reference_delay_samples: int
    metadata: dict


def _canonical_scenario(value):
    key = str(value).replace("-", "").replace("_", "").upper()
    if key not in _SUPPORTED_SCENARIOS:
        raise ValueError(f"scenario must be UMi, UMa, or RMa, got {value!r}")
    return _SUPPORTED_SCENARIOS[key]


def _build_model(
    scenario,
    carrier_frequency_hz,
    num_rx_ant,
    num_tx_ant,
    direction,
    antenna_pattern,
    device,
):
    stack = load_sionna_stack(device)
    direction = str(direction).lower()
    key = (
        scenario,
        float(carrier_frequency_hz),
        int(num_rx_ant),
        int(num_tx_ant),
        direction,
        str(antenna_pattern),
        stack["device"],
    )
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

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

    model_kwargs = dict(
        carrier_frequency=float(carrier_frequency_hz),
        ut_array=ut_array,
        bs_array=bs_array,
        direction=direction,
        enable_pathloss=False,
        enable_shadow_fading=False,
        always_generate_lsp=False,
        precision="single",
    )
    # RMa has the same topology interface but no selectable O2I material model.
    if scenario != "RMa":
        model_kwargs["o2i_model"] = "low"
    model = stack[scenario](**model_kwargs)
    _MODEL_CACHE[key] = model
    return model


def generate_channels(
    scenario,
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
    """Generate a deterministic batch of UMi, UMa, or RMa realizations."""
    scenario = _canonical_scenario(scenario)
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
        scenario,
        carrier_frequency_hz,
        num_rx_ant,
        num_tx_ant,
        direction,
        antenna_pattern,
        device,
    )

    # None selects Sionna's TR 38.901-valid defaults. Indoor probability is
    # 0.8 for UMi/UMa and 0.5 for RMa. Zero velocity gives one block-fading CIR.
    topology = stack["gen_single_sector_topology"](
        batch_size=len(seeds),
        num_ut=1,
        scenario=scenario.lower(),
        min_ut_velocity=0.0,
        max_ut_velocity=0.0,
        precision="single",
    )
    ut_loc, bs_loc, ut_orientations, bs_orientations, ut_velocities, in_state = topology
    model.set_topology(
        ut_loc,
        bs_loc,
        ut_orientations,
        bs_orientations,
        ut_velocities,
        in_state,
        los=None,
    )
    coefficients, delays = model(
        num_time_samples=1,
        sampling_frequency=float(sampling_rate_hz),
    )

    delays_batch = np.asarray(delays.numpy()[:, 0, 0], dtype=np.float64)
    coeff_batch = np.asarray(
        coefficients.numpy()[:, 0, :, 0, :, :, 0], dtype=np.complex64
    )
    path_power = np.sum(np.abs(coeff_batch) ** 2, axis=(1, 2))
    active_batch = path_power > np.maximum(
        np.max(path_power, axis=1, keepdims=True) * 1e-12, 0.0
    )
    maximum_delays_s = np.asarray(
        [
            np.max(delays[active]) if np.any(active) else np.max(delays)
            for delays, active in zip(delays_batch, active_batch, strict=True)
        ],
        dtype=np.float64,
    )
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
        raise RuntimeError("TR 38.901 scenario generation produced non-finite taps")

    ut_batch = np.asarray(ut_loc.numpy()[:, 0], dtype=np.float64)
    bs_batch = np.asarray(bs_loc.numpy()[:, 0], dtype=np.float64)
    indoor_batch = np.asarray(in_state.numpy()[:, 0], dtype=bool)
    scenario_state = model._scenario
    los_batch = np.asarray(scenario_state.los.numpy()[:, 0, 0], dtype=bool)
    output = []
    for index, seed in enumerate(seeds):
        delays_np = delays_batch[index]
        active = active_batch[index]
        maximum_delay_s = float(maximum_delays_s[index])
        individual_l_max = int(
            np.ceil(float(sampling_rate_hz) * maximum_delay_s)
        ) + 6
        taps = taps_batch[index, : individual_l_max - l_min + 1]
        ut = ut_batch[index]
        bs = bs_batch[index]
        delta = ut - bs
        aggregate_power = float(np.mean(np.sum(np.abs(taps) ** 2, axis=0)))
        metadata = {
            "standard": STANDARD_REFERENCE,
            "implementation": "Sionna",
            "sionna_version": str(stack["sionna"].__version__),
            "sionna_device": stack["device"],
            "family": scenario,
            "profile": "full",
            "scenario": scenario,
            "o2i_model": "low (fixed by RMa)" if scenario == "RMa" else "low",
            "indoor_probability": 0.5 if scenario == "RMa" else 0.8,
            "indoor": bool(indoor_batch[index]),
            "los": bool(los_batch[index]),
            "los_forced": False,
            "ut_location_m": ut.tolist(),
            "bs_location_m": bs.tolist(),
            "distance_2d_m": float(np.linalg.norm(delta[:2])),
            "distance_3d_m": float(np.linalg.norm(delta)),
            "carrier_frequency_hz": float(carrier_frequency_hz),
            "sampling_rate_hz": float(sampling_rate_hz),
            "num_rx_ant": int(num_rx_ant),
            "num_tx_ant": int(num_tx_ant),
            "direction": str(direction).lower(),
            "antenna_geometry": (
                f"{num_tx_ant}x{num_rx_ant} single-polarized 0.5-lambda ULA, "
                f"{antenna_pattern} elements"
            ),
            "block_fading_speed_mps": 0.0,
            "enable_pathloss": False,
            "enable_shadow_fading": False,
            "normalize_discrete_channel": bool(normalize),
            "num_paths": int(coefficients.shape[-2]),
            "num_active_paths": int(np.count_nonzero(active)),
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
            ThreeGPPScenarioRealization(
                taps=taps,
                reference_delay_samples=int(-l_min),
                metadata=metadata,
            )
        )
    return output


def generate_channel(
    scenario,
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
        scenario=scenario,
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
    if isinstance(realization, ThreeGPPScenarioRealization):
        return realization.taps
    return np.asarray(realization)


def reference_delay_samples(realization):
    if isinstance(realization, ThreeGPPScenarioRealization):
        return int(realization.reference_delay_samples)
    return 0


def realization_metadata(realization):
    if isinstance(realization, ThreeGPPScenarioRealization):
        return dict(realization.metadata)
    return {}
