"""Lazy Sionna 1.x/TensorFlow loading shared by standardized channels."""

from __future__ import annotations

import os
_STACK = None
_STACK_DEVICE = None


def _physical_gpu_index(device: str, gpu_count: int) -> int | None:
    value = str(device).lower()
    if value in {"cpu", "numpy"}:
        return None
    if value in {"auto", "cuda"}:
        return 0 if gpu_count else None
    if value.startswith("cuda:"):
        index = int(value.split(":", 1)[1])
        if index < 0 or index >= gpu_count:
            raise ValueError(f"requested {device}, but TensorFlow found {gpu_count} GPUs")
        return index
    raise ValueError("Sionna device must be auto, cpu, cuda, or cuda:<index>")


def load_sionna_stack(device: str = "auto"):
    global _STACK, _STACK_DEVICE
    if _STACK is not None:
        requested = str(device).lower()
        if requested not in {"auto", _STACK_DEVICE}:
            raise RuntimeError(
                f"Sionna is already initialized on {_STACK_DEVICE}; "
                f"start another process to use {device}"
            )
        return _STACK

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    physical_gpus = tf.config.list_physical_devices("GPU")
    physical_index = _physical_gpu_index(device, len(physical_gpus))
    if physical_index is None:
        tf.config.set_visible_devices([], "GPU")
        selected_device = "cpu"
    else:
        selected_gpu = physical_gpus[physical_index]
        tf.config.set_visible_devices(selected_gpu, "GPU")
        tf.config.experimental.set_memory_growth(selected_gpu, True)
        selected_device = f"cuda:{physical_index}"

    import sionna
    from sionna.phy import config as sionna_config
    from sionna.phy.channel import cir_to_time_channel
    from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray, RMa, UMa, UMi
    from sionna.phy.channel.utils import gen_single_sector_topology

    _STACK_DEVICE = selected_device
    _STACK = {
        "tf": tf,
        "sionna": sionna,
        "config": sionna_config,
        "cir_to_time_channel": cir_to_time_channel,
        "CDL": CDL,
        "TDL": TDL,
        "PanelArray": PanelArray,
        "UMi": UMi,
        "UMa": UMa,
        "RMa": RMa,
        "gen_single_sector_topology": gen_single_sector_topology,
        "device": selected_device,
        "physical_gpu_index": physical_index,
    }
    return _STACK


def panel_array(
    panel_array_class,
    num_antennas: int,
    carrier_frequency_hz: float,
    antenna_pattern: str,
):
    return panel_array_class(
        num_rows_per_panel=1,
        num_cols_per_panel=int(num_antennas),
        polarization="single",
        polarization_type="V",
        antenna_pattern=str(antenna_pattern),
        carrier_frequency=float(carrier_frequency_hz),
        element_horizontal_spacing=0.5,
    )
