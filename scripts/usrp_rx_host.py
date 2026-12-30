#!/usr/bin/env python3
"""Capture 2-channel USRP samples and display server ESNR/task metrics."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RPC_ROOT = ROOT / "semantic_otfs"
if str(RPC_ROOT) not in sys.path:
    sys.path.insert(0, str(RPC_ROOT))

from usrp_rpc import recv_packet, send_packet


# =============================================================================
# EDITABLE USRP RX HARDWARE SETTINGS
#
# These defaults match lte_mimo_nosync_rx.py (two N210/X310-style
# daughterboards).  For a B210, for example, change subdev_spec to the value
# reported by uhd_usrp_probe (commonly "A:A A:B"), or set it to "" to retain
# UHD's device default.  master_clock_rate, when required by X-series devices,
# belongs in device_address, e.g. "addr0=...,master_clock_rate=184.32e6".
# Every value can also be overridden from the command line.
# =============================================================================
RX_USRP_SETTINGS = {
    "device_address": "",
    "mboard": 0,
    "subdev_spec": "A:0 B:0",
    "channels": [0, 1],
    "antennas": ["TX/RX", "TX/RX"],
    "gain_db": 30.0,
    "carrier_frequency_hz": 2.4e9,  # None: use the value stored in the NPZ.
    "lo_offset_hz": 0.0,
    "rf_bandwidth_hz": None,  # None: let UHD select the analog filter.
    "clock_source": "internal",
    "time_source": "internal",
    # "now" needs no wired PPS; "unknown_pps" reproduces the old script.
    "time_initialization": "now",  # one of: now, unknown_pps, none
    "disable_dc_correction": True,
    "otw_format": "sc16",
}

CALIBRATION_ID_BASE = 1_000_000_000
WAVEFORM_ORDER = ("raw", "DUP", "DFT-S-OFDM", "U", "Tx-WOLA OFDM")


class USRPCaptureError(RuntimeError):
    """Recoverable UHD receive failure."""


class LiveRFPlot:
    """Nonblocking two-channel time/FFT monitor for OTA setup diagnosis."""

    def __init__(self, sample_rate_hz: float, carrier_hz: float, fft_size: int):
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError(
                "--live-plot requires matplotlib on the Rx host"
            ) from exc

        self.plt = plt
        self.sample_rate_hz = float(sample_rate_hz)
        self.carrier_hz = float(carrier_hz)
        self.fft_size = int(fft_size)
        self.window = np.hanning(self.fft_size).astype(np.float32)
        self.window_sum = max(float(np.sum(self.window)), 1e-12)
        plt.ion()
        self.figure, (self.time_axis, self.fft_axis) = plt.subplots(
            2, 1, figsize=(10, 7), constrained_layout=True
        )
        self.time_lines = [
            self.time_axis.plot([], [], label=f"Rx ch{channel}")[0]
            for channel in range(2)
        ]
        self.fft_lines = [
            self.fft_axis.plot([], [], label=f"Rx ch{channel}")[0]
            for channel in range(2)
        ]
        self.time_axis.set_ylabel("AC magnitude (dBFS)")
        # Complex magnitude can reach +3.01 dBFS when both individually
        # bounded I/Q components are near full scale.
        self.time_axis.set_ylim(-100.0, 3.5)
        self.time_axis.axhline(0.0, color="red", linestyle="--", alpha=0.5)
        self.time_axis.grid(True, alpha=0.25)
        self.time_axis.legend(loc="upper right")
        self.fft_axis.set_xlabel("Frequency offset (MHz)")
        self.fft_axis.set_ylabel("Average FFT power (dBFS/bin)")
        self.fft_axis.set_xlim(
            -self.sample_rate_hz / 2e6, self.sample_rate_hz / 2e6
        )
        self.fft_axis.set_ylim(-120.0, 0.0)
        self.fft_axis.grid(True, alpha=0.25)
        self.fft_axis.legend(loc="upper right")
        self.figure.canvas.draw_idle()
        self.figure.show()

    def _average_fft(self, values: np.ndarray) -> np.ndarray:
        if values.size < self.fft_size:
            padded = np.zeros(self.fft_size, dtype=np.complex64)
            padded[: values.size] = values
            values = padded
        maximum_start = values.size - self.fft_size
        segment_count = min(32, max(1, values.size // self.fft_size))
        starts = np.linspace(0, maximum_start, segment_count, dtype=np.int64)
        power = np.zeros(self.fft_size, dtype=np.float64)
        for start in starts:
            segment = values[start : start + self.fft_size] * self.window
            spectrum = (
                np.fft.fftshift(np.fft.fft(segment)) / self.window_sum
            )
            power += np.abs(spectrum) ** 2
        power /= len(starts)
        return 10.0 * np.log10(np.maximum(power, 1e-12))

    def update(self, samples: np.ndarray, capture_index: int) -> None:
        if not self.plt.fignum_exists(self.figure.number):
            return
        values = np.asarray(samples, np.complex64)
        values = values - np.mean(values, axis=1, keepdims=True)
        stride = max(1, values.shape[1] // 4000)
        selected = values[:, ::stride]
        time_ms = (
            np.arange(selected.shape[1], dtype=np.float64)
            * stride
            / self.sample_rate_hz
            * 1e3
        )
        frequency_mhz = np.fft.fftshift(
            np.fft.fftfreq(self.fft_size, d=1.0 / self.sample_rate_hz)
        ) / 1e6
        for channel in range(values.shape[0]):
            magnitude_dbfs = 20.0 * np.log10(
                np.maximum(np.abs(selected[channel]), 1e-6)
            )
            self.time_lines[channel].set_data(time_ms, magnitude_dbfs)
            self.fft_lines[channel].set_data(
                frequency_mhz, self._average_fft(values[channel])
            )
        clipping = np.mean(
            np.maximum(np.abs(samples.real), np.abs(samples.imag)) >= 0.999,
            axis=1,
        )
        clipping_text = ", ".join(
            f"ch{channel} clip={100.0 * fraction:.3f}%"
            for channel, fraction in enumerate(clipping)
        )
        self.time_axis.set_xlim(0.0, max(float(time_ms[-1]), 1e-3))
        self.figure.suptitle(
            f"Rx capture {capture_index} | carrier={self.carrier_hz / 1e9:.6f} GHz"
            f" | {clipping_text}"
        )
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        self.plt.pause(0.001)


def parse_channels(value: str) -> list[int]:
    channels = [int(token.strip()) for token in value.split(",") if token.strip()]
    if not channels or len(set(channels)) != len(channels):
        raise argparse.ArgumentTypeError("channels must be a nonempty unique list")
    return channels


def parse_antennas(value: str) -> list[str]:
    antennas = [token.strip() for token in value.split(",") if token.strip()]
    if not antennas:
        raise argparse.ArgumentTypeError("antennas must be a nonempty list")
    return antennas


def parse_server(value: str) -> tuple[str, int]:
    host, separator, port = value.rpartition(":")
    if not separator or not host:
        raise argparse.ArgumentTypeError("server must be HOST:PORT")
    return host, int(port)


def parse_esnr_grid(value: str) -> tuple[float, ...]:
    """Parse a finite, duplicate-free comma-separated ESNR target grid."""

    try:
        targets = tuple(
            float(token.strip()) for token in value.split(",") if token.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "ESNR grid must be a comma-separated list of numbers"
        ) from exc
    if not targets:
        raise argparse.ArgumentTypeError("ESNR grid cannot be empty")
    if not np.isfinite(targets).all():
        raise argparse.ArgumentTypeError("ESNR grid values must be finite")
    if len(set(targets)) != len(targets):
        raise argparse.ArgumentTypeError("ESNR grid values must be unique")
    return targets


def balanced_target_plan(
    targets: tuple[float, ...], total_per_combination: int, seed: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split a total quota evenly and shuffle only the target-block order."""

    if not targets:
        raise ValueError("target grid cannot be empty")
    if total_per_combination <= 0:
        raise ValueError("total target quota must be positive")
    base, remainder = divmod(int(total_per_combination), len(targets))
    quotas = np.full(len(targets), base, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    if remainder:
        extra = rng.permutation(len(targets))[:remainder]
        quotas[extra] += 1
    active = np.flatnonzero(quotas > 0)
    rng.shuffle(active)
    return (
        tuple(int(value) for value in quotas),
        tuple(int(value) for value in active),
    )


def initialize_time(device, uhd, mode: str, mboard: int) -> None:
    if mode == "now":
        device.set_time_now(uhd.types.TimeSpec(0.0), mboard)
    elif mode == "unknown_pps":
        device.set_time_unknown_pps(uhd.types.TimeSpec(0.0))
    elif mode != "none":
        raise ValueError(f"unsupported time initialization mode: {mode}")


def prepare_rx_usrp(device, uhd, args) -> None:
    """Apply settings that must precede RX streamer construction."""

    mboard = int(args.mboard)
    if not 0 <= mboard < device.get_num_mboards():
        raise ValueError(f"requested motherboard {mboard} is unavailable")
    if args.clock_source:
        device.set_clock_source(args.clock_source, mboard)
    if args.time_source:
        device.set_time_source(args.time_source, mboard)
    if args.subdev_spec:
        device.set_rx_subdev_spec(uhd.usrp.SubdevSpec(args.subdev_spec), mboard)
    initialize_time(device, uhd, args.time_initialization, mboard)

    if max(args.channels) >= device.get_rx_num_channels():
        raise ValueError(
            f"requested Rx channels {args.channels}, but UHD exposes "
            f"{device.get_rx_num_channels()} after subdevice configuration"
        )
    if len(args.antennas) != len(args.channels):
        raise ValueError("--antennas must contain one value per Rx channel")

    for index, channel in enumerate(args.channels):
        device.set_rx_antenna(args.antennas[index], channel)


def configure_rx_frontend(device, uhd, args, info: dict) -> None:
    """Apply rate, tuning, gain, bandwidth, and DC settings."""

    mboard = int(args.mboard)
    frequency = (
        info["carrier_frequency_hz"]
        if args.carrier_frequency_hz is None
        else args.carrier_frequency_hz
    )
    tune_request = uhd.libpyuhd.types.tune_request(
        frequency, args.lo_offset_hz
    )
    for channel in args.channels:
        device.set_rx_rate(info["sample_rate_hz"], channel)
        device.set_rx_freq(tune_request, channel)
        device.set_rx_gain(args.rx_gain_db, channel)
        if args.rf_bandwidth_hz is not None:
            device.set_rx_bandwidth(args.rf_bandwidth_hz, channel)
        if args.disable_dc_correction:
            device.set_rx_dc_offset(False, channel)

    print(f"Rx subdevices: {device.get_rx_subdev_spec(mboard)}")
    for channel in args.channels:
        print(
            f"Rx ch{channel}: antenna={device.get_rx_antenna(channel)} "
            f"rate={device.get_rx_rate(channel):.0f} "
            f"freq={device.get_rx_freq(channel):.0f} "
            f"gain={device.get_rx_gain(channel):.1f}"
        )


def configure_rx_usrp(device, uhd, args, info: dict) -> None:
    """Apply the complete RX configuration without constructing a streamer."""

    prepare_rx_usrp(device, uhd, args)
    configure_rx_frontend(device, uhd, args, info)


def load_bundle_info(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as values:
        kind = (
            str(np.asarray(values["bundle_kind"]).reshape(()).item())
            if "bundle_kind" in values
            else "single"
        )
        common = {
            "kind": kind,
            "bundle_id": str(np.asarray(values["bundle_id"]).reshape(()).item()),
            "sample_rate_hz": float(
                np.asarray(values["sample_rate_hz"]).reshape(()).item()
            ),
            "carrier_frequency_hz": float(
                np.asarray(values["carrier_frequency_hz"]).reshape(()).item()
            ),
            "capture_samples": int(
                np.asarray(values["capture_samples"]).reshape(()).item()
            ),
        }
        if kind in {"multi_waveform", "combined_task_multi_waveform"}:
            payloads = np.asarray(values["payload_tx_samples"], dtype=np.complex64)
            controls = np.asarray(values["control_samples"], dtype=np.complex64)
            schedule = np.asarray(values["schedule_waveform_ids"], dtype=np.int8)
            task_schedule = (
                np.asarray(values["schedule_task_ids"], dtype=np.int8)
                if "schedule_task_ids" in values
                else np.zeros_like(schedule)
            )
            task_kinds = (
                tuple(str(value) for value in values["task_kinds"].tolist())
                if "task_kinds" in values
                else (
                    str(np.asarray(values["task_kind"]).reshape(()).item())
                    if "task_kind" in values
                    else (
                        "image_reconstruction"
                        if "source_image_u8" in values
                        and np.asarray(values["source_image_u8"]).size
                        else "csi_compression"
                        if "source_csi" in values
                        and np.asarray(values["source_csi"]).size
                        else "none"
                    ),
                )
            )
            return {
                **common,
                "payload_tx_samples": payloads,
                "control_samples": controls,
                "schedule_waveform_ids": schedule,
                "schedule_task_ids": task_schedule,
                "task_kinds": task_kinds,
                "waveform_names": tuple(
                    str(value) for value in values["waveform_names"].tolist()
                ),
                "ports": int(payloads.shape[-2]),
            }
        if kind != "single":
            raise ValueError(f"unsupported bundle kind: {kind!r}")
        tx_samples = np.asarray(values["tx_samples"], dtype=np.complex64)
        return {
            **common,
            "tx_samples": tx_samples,
            "ports": int(tx_samples.shape[0]),
        }


def dummy_capture(info: dict, measurement_id: int, args) -> np.ndarray:
    if info["kind"] in {"multi_waveform", "combined_task_multi_waveform"}:
        schedule_index = measurement_id % len(info["schedule_waveform_ids"])
        waveform_id = int(info["schedule_waveform_ids"][schedule_index])
        task_id = int(info["schedule_task_ids"][schedule_index])
        payloads = info["payload_tx_samples"]
        tx = np.concatenate(
            [
                info["control_samples"][schedule_index],
                (
                    payloads[task_id, waveform_id]
                    if payloads.ndim == 4
                    else payloads[waveform_id]
                ),
            ],
            axis=1,
        )
    else:
        tx = info["tx_samples"]
    ports = tx.shape[0]
    if ports != 2:
        raise ValueError("the dummy MIMO source currently requires two ports")
    channel = np.asarray(
        [[1.0 + 0.0j, 0.18 + 0.07j], [0.11 - 0.05j, 0.92 + 0.03j]],
        dtype=np.complex64,
    )
    received = channel @ tx
    total = max(info["capture_samples"], args.dummy_lag + tx.shape[1] + 512)
    output = np.zeros((ports, total), dtype=np.complex64)
    output[:, args.dummy_lag : args.dummy_lag + tx.shape[1]] = received
    index = np.arange(total, dtype=np.float64)
    if args.dummy_cfo_hz:
        output *= np.exp(
            1j
            * 2.0
            * np.pi
            * args.dummy_cfo_hz
            * index
            / info["sample_rate_hz"]
        ).astype(np.complex64)[None, :]
    rng = np.random.default_rng(args.seed + measurement_id)
    active_power = float(np.mean(np.abs(received) ** 2))
    noise_power = active_power / (10.0 ** (args.dummy_snr_db / 10.0))
    noise_std = np.sqrt(noise_power / 2.0)
    noise = (
        rng.normal(0.0, noise_std, size=output.shape)
        + 1j * rng.normal(0.0, noise_std, size=output.shape)
    ).astype(np.complex64)
    return (output + noise).astype(np.complex64)


class USRPCaptureSource:
    def __init__(self, args, info):
        try:
            import uhd
        except ImportError as exc:
            raise RuntimeError("USRP capture requires the UHD Python package") from exc

        self.uhd = uhd
        self.channels = list(args.channels)
        if len(self.channels) != info["ports"]:
            raise ValueError(
                f"bundle has {info['ports']} ports but channels={self.channels}"
            )
        if not args.device_address:
            raise ValueError("Set --device-address for the connected USRP")
        self.device = uhd.usrp.MultiUSRP(args.device_address)
        # Match the initialization order used by the proven
        # lte_mimo_nosync_rx path: select the subdevices/antennas, construct
        # the RFNoC streamer, and only then apply rate/tuning/gain.  On the
        # Keep this order for compatibility with the Windows UHD 4.8 X310
        # binding, where the alternative order was observed to terminate
        # Python with 0xC0000005 during streamer construction.
        prepare_rx_usrp(self.device, uhd, args)
        stream_args = uhd.usrp.StreamArgs("fc32", args.otw_format)
        stream_args.channels = self.channels
        print(
            f"Rx streamer: creating channels={self.channels} "
            f"cpu=fc32 otw={args.otw_format}",
            flush=True,
        )
        self.streamer = self.device.get_rx_stream(stream_args)
        self.max_samples = self.streamer.get_max_num_samps()
        print(f"Rx streamer: ready max_samples={self.max_samples}", flush=True)
        configure_rx_frontend(self.device, uhd, args, info)
        self.timeout = float(args.recv_timeout_sec)
        self.stream_start_delay = float(args.stream_start_delay_sec)
        self.max_capture_retries = int(args.max_capture_retries)
        self.empty_recv_retries = int(args.empty_recv_retries)
        self.capture_retry_delay = float(args.capture_retry_delay_sec)
        self.capture_index = 0
        self.plot_every = int(args.live_plot_every)
        self.live_plot = (
            LiveRFPlot(
                info["sample_rate_hz"],
                (
                    info["carrier_frequency_hz"]
                    if args.carrier_frequency_hz is None
                    else args.carrier_frequency_hz
                ),
                args.live_plot_fft_size,
            )
            if args.live_plot
            else None
        )

    def set_gain(self, gain_db: float) -> float:
        """Set one common gain on all MIMO channels and return UHD readback."""

        for channel in self.channels:
            self.device.set_rx_gain(float(gain_db), channel)
        actual = [float(self.device.get_rx_gain(channel)) for channel in self.channels]
        if max(actual) - min(actual) > 1e-6:
            raise RuntimeError(f"Rx channels did not accept a common gain: {actual}")
        return float(np.mean(actual))

    def capture(self, num_samples: int) -> tuple[np.ndarray, dict]:
        attempt = 0
        while True:
            try:
                return self._capture_once(num_samples)
            except USRPCaptureError as exc:
                attempt += 1
                if (
                    self.max_capture_retries > 0
                    and attempt > self.max_capture_retries
                ):
                    raise
                try:
                    stop = self.uhd.types.StreamCMD(
                        self.uhd.types.StreamMode.stop_cont
                    )
                    self.streamer.issue_stream_cmd(stop)
                except Exception:
                    pass
                limit = (
                    "unlimited"
                    if self.max_capture_retries == 0
                    else str(self.max_capture_retries)
                )
                print(
                    f"\nRX capture retry {attempt}/{limit}: {exc}",
                    flush=True,
                )
                if self.capture_retry_delay > 0:
                    time.sleep(self.capture_retry_delay)

    def _capture_once(self, num_samples: int) -> tuple[np.ndarray, dict]:
        uhd = self.uhd
        command = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        command.num_samps = int(num_samples)
        if len(self.channels) > 1:
            # A multi-channel streamer must use one explicit future timestamp
            # so every DDC starts on the same device tick.  UHD rejects
            # stream_now=True here because it cannot guarantee alignment.
            command.stream_now = False
            command.time_spec = uhd.types.TimeSpec(
                self.device.get_time_now().get_real_secs()
                + self.stream_start_delay
            )
        else:
            command.stream_now = True
        self.streamer.issue_stream_cmd(command)
        metadata = uhd.types.RXMetadata()
        buffer = np.empty(
            (len(self.channels), self.max_samples), dtype=np.complex64
        )
        output = np.empty((len(self.channels), num_samples), dtype=np.complex64)
        offset = 0
        errors = []
        empty_receives = 0
        while offset < num_samples:
            count = int(self.streamer.recv(buffer, metadata, self.timeout))
            if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
                errors.append(str(metadata.error_code))
                if metadata.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    raise USRPCaptureError(
                        f"USRP receive timed out after {offset}/{num_samples} samples"
                    )
            if count <= 0:
                empty_receives += 1
                if empty_receives <= self.empty_recv_retries:
                    continue
                raise USRPCaptureError(
                    "USRP returned no samples after "
                    f"{empty_receives} consecutive recv calls "
                    f"({offset}/{num_samples} collected)"
                )
            empty_receives = 0
            used = min(count, num_samples - offset)
            output[:, offset : offset + used] = buffer[:, :used]
            offset += used
        magnitude = np.abs(output)
        component_peak = np.maximum(np.abs(output.real), np.abs(output.imag))
        channel_power = np.mean(magnitude ** 2, axis=1)
        channel_dc = np.mean(output, axis=1)
        channel_dc_power = np.abs(channel_dc) ** 2
        channel_ac_power = np.mean(
            np.abs(output - channel_dc[:, None]) ** 2, axis=1
        )
        channel_peak = np.max(magnitude, axis=1)
        channel_clipping = np.mean(component_peak >= 0.999, axis=1)
        gains = [float(self.device.get_rx_gain(channel)) for channel in self.channels]
        rms_dbfs_per_channel = 10.0 * np.log10(
            np.maximum(channel_power, 1e-12)
        )
        ac_rms_dbfs_per_channel = 10.0 * np.log10(
            np.maximum(channel_ac_power, 1e-12)
        )
        dc_dbfs_per_channel = 10.0 * np.log10(
            np.maximum(channel_dc_power, 1e-12)
        )
        peak_dbfs_per_channel = 20.0 * np.log10(
            np.maximum(channel_peak, 1e-12)
        )
        self.capture_index += 1
        if (
            self.live_plot is not None
            and self.capture_index % self.plot_every == 0
        ):
            self.live_plot.update(output, self.capture_index)
        return output, {
            "rx_metadata_errors": errors,
            "rx_gain_db": float(np.mean(gains)),
            "rx_gain_db_per_channel": gains,
            "rx_rms_dbfs": float(
                10.0 * np.log10(max(float(np.mean(channel_power)), 1e-12))
            ),
            "rx_rms_dbfs_per_channel": rms_dbfs_per_channel.tolist(),
            "rx_ac_rms_dbfs": float(
                10.0 * np.log10(max(float(np.mean(channel_ac_power)), 1e-12))
            ),
            "rx_ac_rms_dbfs_per_channel": ac_rms_dbfs_per_channel.tolist(),
            "rx_dc_dbfs": float(
                10.0 * np.log10(max(float(np.mean(channel_dc_power)), 1e-12))
            ),
            "rx_dc_dbfs_per_channel": dc_dbfs_per_channel.tolist(),
            "rx_peak_dbfs": float(
                20.0 * np.log10(max(float(np.max(channel_peak)), 1e-12))
            ),
            "rx_peak_dbfs_per_channel": peak_dbfs_per_channel.tolist(),
            "rx_clipping_fraction": float(np.max(channel_clipping)),
            "rx_clipping_fraction_per_channel": channel_clipping.tolist(),
        }


def request_measurements(
    sock, args, info, start_id, source, *, decode_semantic: bool = True
):
    ids = list(range(start_id, start_id + args.batch_size))
    if args.backend == "simulation":
        send_packet(
            sock,
            {
                "operation": "simulate",
                "bundle_id": info["bundle_id"],
                "measurement_id": start_id,
                "count": args.batch_size,
                "snr_db": args.simulation_snr_db,
            },
        )
        capture_metadata = [{} for _ in ids]
    else:
        captures = []
        capture_metadata = []
        for measurement_id in ids:
            if args.backend == "dummy":
                captures.append(dummy_capture(info, measurement_id, args))
                capture_metadata.append({})
            else:
                value, metadata = source.capture(info["capture_samples"])
                captures.append(value)
                capture_metadata.append(metadata)
        batch = np.stack(captures).astype(np.complex64, copy=False)
        send_packet(
            sock,
            {
                "operation": "measure",
                "backend": args.backend,
                "bundle_id": info["bundle_id"],
                "measurement_id": start_id,
                "count": len(batch),
                "shape": list(batch.shape),
                "dtype": "complex64",
                "decode_task": bool(decode_semantic),
            },
            np.ascontiguousarray(batch).tobytes(),
        )
    response, payload = recv_packet(sock)
    if payload:
        raise RuntimeError("measurement response unexpectedly contained binary data")
    if not response.get("ok"):
        raise RuntimeError(
            f"server {response.get('error_type', 'error')}: {response.get('error')}"
        )
    measurements = response["measurements"]
    for value, metadata in zip(measurements, capture_metadata, strict=True):
        value.update(metadata)
    return measurements


def request_measurement_batch(
    sock,
    args,
    info,
    start_id,
    source,
    size: int,
    *,
    decode_semantic: bool = True,
):
    original_batch_size = args.batch_size
    args.batch_size = int(size)
    try:
        return request_measurements(
            sock,
            args,
            info,
            start_id,
            source,
            decode_semantic=decode_semantic,
        )
    finally:
        args.batch_size = original_batch_size


def gain_grid(lower: float, upper: float, step: float) -> list[float]:
    lower = float(lower)
    upper = float(upper)
    step = float(step)
    if not np.isfinite([lower, upper, step]).all() or upper < lower or step <= 0:
        raise ValueError("invalid Rx gain search range")
    count = int(np.floor((upper - lower) / step + 1e-9))
    values = [lower + index * step for index in range(count + 1)]
    if not values or values[-1] < upper - 1e-9:
        values.append(upper)
    return values


def summarize_gain_probe(
    requested_gain_db: float,
    values: list[dict],
    *,
    target_esnr_db: float,
    target_tolerance_db: float,
    maximum_peak_dbfs: float,
    maximum_clipping_fraction: float,
) -> dict:
    valid = [
        value
        for value in values
        if value.get("valid", True) and np.isfinite(value.get("esnr_db", np.nan))
    ]
    esnr_values = np.asarray([value["esnr_db"] for value in valid], np.float64)
    peaks = np.asarray(
        [value.get("rx_peak_dbfs", -np.inf) for value in values], np.float64
    )
    clipping = np.asarray(
        [value.get("rx_clipping_fraction", 0.0) for value in values], np.float64
    )
    actual_gains = np.asarray(
        [value.get("rx_gain_db", requested_gain_db) for value in values], np.float64
    )
    median_esnr = float(np.median(esnr_values)) if esnr_values.size else np.nan
    in_band = (
        np.abs(esnr_values - float(target_esnr_db))
        <= float(target_tolerance_db)
    )
    peak_dbfs = float(np.max(peaks)) if peaks.size else -np.inf
    clipping_fraction = float(np.max(clipping)) if clipping.size else 0.0
    actual_gain = (
        float(np.median(actual_gains)) if actual_gains.size else requested_gain_db
    )
    adc_safe = bool(
        peak_dbfs <= float(maximum_peak_dbfs)
        and clipping_fraction <= float(maximum_clipping_fraction)
    )
    return {
        "requested_gain_db": float(requested_gain_db),
        "actual_gain_db": actual_gain,
        "valid_captures": int(esnr_values.size),
        "median_esnr_db": median_esnr,
        "esnr_error_db": abs(median_esnr - float(target_esnr_db)),
        "in_band_captures": int(np.count_nonzero(in_band)),
        "in_band_fraction": float(np.mean(in_band)) if in_band.size else 0.0,
        "rx_peak_dbfs": peak_dbfs,
        "rx_clipping_fraction": clipping_fraction,
        "adc_safe": adc_safe,
    }


def select_gain_probe(
    probes: list[dict], minimum_valid: int, target_tolerance_db: float
) -> dict:
    eligible = [
        value
        for value in probes
        if value["adc_safe"]
        and value["valid_captures"] >= int(minimum_valid)
        and np.isfinite(value["esnr_error_db"])
    ]
    if not eligible:
        raise RuntimeError("no Rx gain probe produced enough valid, unclipped captures")
    in_target = [
        value
        for value in eligible
        if value["esnr_error_db"] <= float(target_tolerance_db)
    ]
    if in_target:
        return min(
            in_target,
            key=lambda value: (
                -value["in_band_fraction"],
                value["esnr_error_db"],
                value["actual_gain_db"],
            ),
        )
    return min(
        eligible,
        key=lambda value: (value["esnr_error_db"], value["actual_gain_db"]),
    )


def adaptive_gain_decision(
    values: list[dict], args, *, target_esnr_db: float | None = None
) -> dict | None:
    """Return one bounded gain correction from a completed monitor window."""

    if not values:
        return None
    valid = [
        value
        for value in values
        if value.get("valid", True) and np.isfinite(value.get("esnr_db", np.nan))
    ]
    gains = np.asarray(
        [
            value.get("rx_gain_db", args.rx_gain_db)
            for value in values
            if np.isfinite(value.get("rx_gain_db", args.rx_gain_db))
        ],
        np.float64,
    )
    current_gain = (
        float(np.median(gains)) if gains.size else float(args.rx_gain_db)
    )
    peaks = np.asarray(
        [value.get("rx_peak_dbfs", -np.inf) for value in values], np.float64
    )
    clipping = np.asarray(
        [value.get("rx_clipping_fraction", 0.0) for value in values], np.float64
    )
    maximum_peak = float(np.max(peaks)) if peaks.size else -np.inf
    maximum_clipping = float(np.max(clipping)) if clipping.size else 0.0
    adc_safe = bool(
        maximum_peak <= args.auto_rx_gain_max_peak_dbfs
        and maximum_clipping <= args.auto_rx_gain_max_clipping_fraction
    )
    minimum_valid = max(1, int(np.ceil(len(values) / 2)))
    median_esnr = (
        float(np.median([value["esnr_db"] for value in valid]))
        if valid
        else np.nan
    )
    target_esnr_db = (
        float(args.target_esnr_db)
        if target_esnr_db is None
        else float(target_esnr_db)
    )
    lower_target = target_esnr_db - args.target_esnr_tolerance_db
    upper_target = target_esnr_db + args.target_esnr_tolerance_db
    resolution = float(args.auto_rx_gain_fine_step_db)
    maximum_step = max(resolution, float(args.adaptive_rx_gain_max_step_db))

    if not adc_safe:
        delta = -maximum_step
        reason = "adc_headroom"
    elif len(valid) < minimum_valid:
        delta = resolution
        reason = "insufficient_valid"
    elif median_esnr < lower_target:
        delta = min(maximum_step, max(resolution, target_esnr_db - median_esnr))
        reason = "esnr_low"
    elif median_esnr > upper_target:
        delta = -min(maximum_step, max(resolution, median_esnr - target_esnr_db))
        reason = "esnr_high"
    else:
        return None

    steps = max(1, int(np.floor(abs(delta) / resolution + 0.5)))
    quantized_delta = np.sign(delta) * min(maximum_step, steps * resolution)
    requested_gain = float(
        np.clip(
            current_gain + quantized_delta,
            args.auto_rx_gain_min_db,
            args.auto_rx_gain_max_db,
        )
    )
    if abs(requested_gain - current_gain) < 1e-9:
        return None
    return {
        "phase": "adaptive_rx_gain",
        "reason": reason,
        "window_captures": len(values),
        "valid_captures": len(valid),
        "target_esnr_db": target_esnr_db,
        "median_esnr_db": median_esnr,
        "previous_gain_db": current_gain,
        "requested_gain_db": requested_gain,
        "rx_peak_dbfs": maximum_peak,
        "rx_clipping_fraction": maximum_clipping,
        "timestamp_unix": time.time(),
    }


def auto_calibrate_rx_gain(
    sock,
    args,
    info,
    source,
    *,
    target_esnr_db: float | None = None,
) -> tuple[dict, list[dict]]:
    """Find a common MIMO Rx gain with a bounded monotonic bisection search."""

    target_esnr_db = (
        float(args.target_esnr_db)
        if target_esnr_db is None
        else float(target_esnr_db)
    )
    calibration_values = []
    probes = []
    next_id = CALIBRATION_ID_BASE

    def probe(requested_gain_db: float, phase: str) -> dict:
        nonlocal next_id
        actual_gain = source.set_gain(requested_gain_db)
        for _ in range(args.auto_rx_gain_discard_captures):
            source.capture(info["capture_samples"])
        values = request_measurement_batch(
            sock,
            args,
            info,
            next_id,
            source,
            args.auto_rx_gain_probe_captures,
            decode_semantic=False,
        )
        next_id += len(values)
        for value in values:
            value.update(
                {
                    "phase": "rx_gain_calibration",
                    "calibration_phase": phase,
                    "requested_rx_gain_db": float(requested_gain_db),
                    "actual_rx_gain_db": actual_gain,
                    "target_esnr_db": target_esnr_db,
                    "timestamp_unix": time.time(),
                    "label": args.label,
                }
            )
        calibration_values.extend(values)
        summary = summarize_gain_probe(
            requested_gain_db,
            values,
            target_esnr_db=target_esnr_db,
            target_tolerance_db=args.target_esnr_tolerance_db,
            maximum_peak_dbfs=args.auto_rx_gain_max_peak_dbfs,
            maximum_clipping_fraction=args.auto_rx_gain_max_clipping_fraction,
        )
        summary["phase"] = phase
        probes.append(summary)
        print(
            f"CAL {phase:<6} requested={requested_gain_db:5.1f} dB "
            f"actual={summary['actual_gain_db']:5.1f} dB "
            f"median_ESNR={summary['median_esnr_db']:7.3f} dB "
            f"in_band={summary['in_band_captures']}/{summary['valid_captures']} "
            f"peak={summary['rx_peak_dbfs']:6.2f} dBFS "
            f"clip={summary['rx_clipping_fraction']:.2e} "
            f"valid={summary['valid_captures']}/{len(values)}",
            flush=True,
        )
        return summary

    minimum_valid = max(1, int(np.ceil(args.auto_rx_gain_probe_captures / 2)))
    lower = float(args.auto_rx_gain_min_db)
    upper = float(args.auto_rx_gain_max_db)
    resolution = float(args.auto_rx_gain_fine_step_db)
    if (
        not np.isfinite([lower, upper, resolution]).all()
        or upper < lower
        or resolution <= 0
    ):
        raise ValueError("invalid Rx gain bisection range")

    # Measure both bounds so clipping at the upper end is known before the
    # search.  An unsafe midpoint is always treated as too much gain.  A safe
    # midpoint without enough valid decodes is treated as too little signal.
    lower_summary = probe(lower, "bound")
    if upper > lower + 1e-9:
        upper_summary = probe(upper, "bound")
    else:
        upper_summary = lower_summary

    def snap_to_resolution(value: float) -> float:
        steps = np.floor((value - lower) / resolution + 0.5)
        return float(np.clip(lower + steps * resolution, lower, upper))

    low_gain = lower
    high_gain = upper
    while high_gain - low_gain > resolution + 1e-9:
        midpoint = snap_to_resolution((low_gain + high_gain) / 2.0)
        if midpoint <= low_gain + 1e-9 or midpoint >= high_gain - 1e-9:
            break
        summary = probe(midpoint, "bisect")
        enough_valid = bool(
            summary["valid_captures"] >= minimum_valid
            and np.isfinite(summary["median_esnr_db"])
        )
        if not summary["adc_safe"]:
            high_gain = midpoint
        elif not enough_valid or summary["median_esnr_db"] < target_esnr_db:
            low_gain = midpoint
        else:
            high_gain = midpoint

    selected = select_gain_probe(
        probes, minimum_valid, args.target_esnr_tolerance_db
    )
    selected_gain = source.set_gain(selected["actual_gain_db"])
    target_tolerance_met = bool(
        selected["esnr_error_db"] <= args.target_esnr_tolerance_db
    )
    selected = {
        **selected,
        "selected_gain_db": selected_gain,
        "target_tolerance_met": target_tolerance_met,
    }
    if not target_tolerance_met:
        print(
            "WARNING: automatic Rx gain search could not enter the requested "
            "target ESNR band; continuing with the closest safe gain: "
            f"best gain={selected_gain:.1f} dB, "
            f"median={selected['median_esnr_db']:.3f} dB, "
            f"target={target_esnr_db:.3f}±"
            f"{args.target_esnr_tolerance_db:.3f} dB",
            flush=True,
        )
    print(
        f"CAL selected Rx gain={selected_gain:.1f} dB, "
        f"median ESNR={selected['median_esnr_db']:.3f} dB",
        flush=True,
    )
    return selected, calibration_values


_DISPLAY_PREVIOUS_LENGTH = 0


def _emit_status_line(text: str) -> None:
    """Overwrite the previous status line, including any longer stale suffix."""

    global _DISPLAY_PREVIOUS_LENGTH
    padding = " " * max(0, _DISPLAY_PREVIOUS_LENGTH - len(text))
    print(f"\r{text}{padding}", end="", flush=True)
    _DISPLAY_PREVIOUS_LENGTH = len(text)


def display(
    value: dict,
    label: str,
    rate: float,
    failures: int,
    quota_text: str = "",
) -> None:
    display_label = "RX" if label == "measurement" else label
    waveform = str(value.get("waveform", "single"))
    waveform_names = {
        "DFT-S-OFDM": "DFT",
        "Tx-WOLA OFDM": "WOLA",
    }
    waveform_text = waveform_names.get(waveform, waveform)
    task = str(value.get("task_kind", "none"))
    task_names = {
        "image_reconstruction": "IMG",
        "csi_compression": "CSI",
        "none": "---",
        "": "---",
    }
    task_text = task_names.get(task, task[:3].upper())
    sequence = value.get("sequence_id")
    sequence_text = "" if sequence is None else f" q{int(sequence)}"
    gain = value.get("rx_gain_db")
    gain_text = "" if gain is None else f" g{float(gain):.1f}"
    ac_rms = float(value.get("rx_ac_rms_dbfs", np.nan))
    peak = float(value.get("rx_peak_dbfs", np.nan))
    rf_text = (
        f" ac/pk={ac_rms:.1f}/{peak:.1f}"
        if np.isfinite(ac_rms)
        else ""
    )
    if "nmse_db" in value:
        quality_text = f" N={float(value['nmse_db']):.2f}"
    elif "psnr_db" in value:
        quality_text = f" P={float(value['psnr_db']):.2f} S={float(value['ssim']):.3f}"
    else:
        quality_text = ""
    if not value.get("valid", True):
        error = str(value.get("error", "unknown")).replace("\n", " ")[:24]
        _emit_status_line(
            f"{display_label} {value['measurement_id']:06d} INV "
            f"{task_text}/{waveform_text}{sequence_text}{gain_text}{rf_text} "
            f"{value.get('failure_stage', '?')}:{error} "
            f"{rate:.2f}/s f{failures}{quota_text}"
        )
        return
    text = (
        f"{display_label} {value['measurement_id']:06d} "
        f"{task_text}/{waveform_text}{sequence_text}{gain_text}{rf_text} "
        f"E={value['esnr_db']:.2f}{quality_text} "
        f"C={value.get('ffo_hz', float('nan')):+.0f} "
        f"R={value.get('residual_cfo_mean_hz', float('nan')):+.0f} "
        f"{rate:.2f}/s f{failures}{quota_text}"
    )
    _emit_status_line(text)


def prepare_experiment_output(args, info: dict) -> tuple[Path, Path, Path]:
    """Create a collision-free run directory unless legacy --output is used."""

    if args.output is not None:
        output_path = Path(args.output)
        run_dir = output_path.parent
        run_dir.mkdir(parents=True, exist_ok=True)
        calibration_path = (
            Path(args.calibration_output)
            if args.calibration_output
            else output_path.with_name(
                f"{output_path.stem}.calibration{output_path.suffix}"
            )
        )
    else:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.experiment_name).strip(
            "._-"
        )
        name = name or "ota"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = Path(args.output_root)
        root.mkdir(parents=True, exist_ok=True)
        base = root / f"{name}_{timestamp}"
        run_dir = base
        suffix = 1
        while run_dir.exists():
            run_dir = root / f"{base.name}_{suffix:02d}"
            suffix += 1
        run_dir.mkdir(parents=True, exist_ok=False)
        output_path = run_dir / "measurements.jsonl"
        calibration_path = (
            Path(args.calibration_output)
            if args.calibration_output
            else run_dir / "calibration.jsonl"
        )

    config = {
        "created_local": datetime.now().astimezone().isoformat(),
        "command": sys.argv,
        "arguments": {
            key: value
            for key, value in vars(args).items()
            if not key.startswith("_")
        },
        "bundle_id": info.get("bundle_id"),
        "task_kinds": info.get("task_kinds"),
        "waveform_names": info.get("waveform_names"),
        "measurements": str(output_path),
        "calibration": str(calibration_path),
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return run_dir, output_path, calibration_path


def generate_ota_quicklook(
    jsonl_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    target_esnr_db: float = 10.0,
    fit_window_db: float = 1.0,
    awgn_baseline_path: str | Path | None = None,
) -> dict:
    """Cubic-fit OTA metrics near target ESNR and save one overview plot."""

    jsonl_path = Path(jsonl_path)
    destination = jsonl_path.parent if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as source:
            for line in source:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if value.get("valid", True) and np.isfinite(
                    value.get("esnr_db", np.nan)
                ):
                    records.append(value)

    fit_rows = []

    def cubic_bootstrap(x, y, fit_x, *, seed: int):
        """Match the paper plot: degree-3 fit with 300 bootstrap curves."""

        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        fit_x = np.asarray(fit_x, np.float64)
        degree = min(3, int(np.unique(x).size) - 1, int(x.size) - 1)
        if degree < 1:
            mean = np.full_like(fit_x, float(np.mean(y)))
            return 0, np.asarray([float(np.mean(y))]), mean, np.zeros_like(mean)
        coefficients = np.polyfit(x, y, degree)
        rng = np.random.default_rng(seed)
        predictions = []
        for _ in range(300):
            indices = rng.integers(0, x.size, size=x.size)
            bx = x[indices]
            by = y[indices]
            if np.unique(bx).size < degree + 1:
                continue
            predictions.append(np.polyval(np.polyfit(bx, by, degree), fit_x))
        if predictions:
            values = np.asarray(predictions, np.float64)
            return degree, coefficients, np.mean(values, axis=0), np.std(values, axis=0)
        mean = np.polyval(coefficients, fit_x)
        return degree, coefficients, mean, np.zeros_like(mean)

    def fit_metric(task: str, waveform: str, metric: str) -> dict | None:
        selected = [
            value
            for value in records
            if value.get("task_kind") == task
            and value.get("waveform") == waveform
            and np.isfinite(value.get(metric, np.nan))
            and abs(float(value["esnr_db"]) - target_esnr_db) <= fit_window_db
        ]
        if not selected:
            return None
        x = np.asarray([value["esnr_db"] for value in selected], np.float64)
        y = np.asarray([value[metric] for value in selected], np.float64)
        fit_x = np.linspace(
            target_esnr_db - fit_window_db,
            target_esnr_db + fit_window_db,
            160,
        )
        seed = 2000 + len(fit_rows)
        degree, coefficients, fit_y, fit_std = cubic_bootstrap(
            x, y, fit_x, seed=seed
        )
        target_index = int(np.argmin(np.abs(fit_x - target_esnr_db)))
        return {
            "task": task,
            "waveform": waveform,
            "metric": metric,
            "samples": int(x.size),
            "polynomial_degree": int(degree),
            "coefficients": [float(value) for value in coefficients],
            "value_at_target": float(fit_y[target_index]),
            "esnr_min_db": float(np.min(x)),
            "esnr_max_db": float(np.max(x)),
            "x": x,
            "y": y,
            "fit_x": fit_x,
            "fit_y": fit_y,
            "fit_std": fit_std,
        }

    metric_specs = (
        ("image_reconstruction", "psnr_db", "Image PSNR (dB)"),
        ("image_reconstruction", "ssim", "Image SSIM"),
        ("csi_compression", "nmse_db", "CSI NMSE (dB)"),
    )
    fit_lookup = {}
    for task, metric, _ in metric_specs:
        for waveform in WAVEFORM_ORDER:
            result = fit_metric(task, waveform, metric)
            if result is not None:
                fit_lookup[(task, waveform, metric)] = result
                fit_rows.append(
                    {
                        key: value
                        for key, value in result.items()
                        if key not in {"x", "y", "fit_x", "fit_y", "fit_std"}
                    }
                )

    awgn_rows = []
    awgn_source = None
    if awgn_baseline_path is not None:
        candidate = Path(awgn_baseline_path)
        if candidate.exists():
            with candidate.open("r", encoding="utf-8", newline="") as source:
                awgn_rows = list(csv.DictReader(source))
            copied = destination / "awgn_baseline.csv"
            if candidate.resolve() != copied.resolve():
                shutil.copy2(candidate, copied)
            awgn_source = str(candidate)

    summary = {
        "source": str(jsonl_path),
        "valid_measurements": len(records),
        "target_esnr_db": float(target_esnr_db),
        "fit_window_db": float(fit_window_db),
        "fit_method": "degree-3 polynomial with 300 bootstrap resamples",
        "awgn_baseline_source": awgn_source,
        "fits": fit_rows,
    }
    summary_path = destination / "quicklook_fits.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    csv_path = destination / "quicklook_fits.csv"
    if fit_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(fit_rows[0]))
            writer.writeheader()
            writer.writerows(fit_rows)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("quicklook plotting requires matplotlib") from exc

    short_names = {
        "DFT-S-OFDM": "DFT",
        "Tx-WOLA OFDM": "WOLA",
    }
    colors = dict(zip(WAVEFORM_ORDER, plt.get_cmap("tab10").colors, strict=False))
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    groups = []
    labels = []
    for task, prefix in (
        ("image_reconstruction", "I"),
        ("csi_compression", "C"),
    ):
        for waveform in WAVEFORM_ORDER:
            values = [
                float(value["esnr_db"])
                for value in records
                if value.get("task_kind") == task
                and value.get("waveform") == waveform
            ]
            if values:
                groups.append(values)
                labels.append(f"{prefix}/{short_names.get(waveform, waveform)}")
    if groups:
        axes[0, 0].boxplot(groups, labels=labels, showfliers=False)
        axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].axhline(target_esnr_db, color="black", linestyle="--", linewidth=1)
    axes[0, 0].axhspan(
        target_esnr_db - fit_window_db,
        target_esnr_db + fit_window_db,
        color="gray",
        alpha=0.1,
    )
    axes[0, 0].set_title("Measured ESNR by task/waveform")
    axes[0, 0].set_ylabel("ESNR (dB)")
    axes[0, 0].grid(True, axis="y", alpha=0.25)

    for axis, (task, metric, title) in zip(axes.flat[1:], metric_specs, strict=True):
        for waveform in WAVEFORM_ORDER:
            result = fit_lookup.get((task, waveform, metric))
            if result is None:
                continue
            name = short_names.get(waveform, waveform)
            color = colors[waveform]
            axis.scatter(result["x"], result["y"], s=12, alpha=0.3, color=color)
            axis.plot(
                result["fit_x"],
                result["fit_y"],
                color=color,
                label=f"{name}: {result['value_at_target']:.3g} (n={result['samples']})",
            )
            axis.fill_between(
                result["fit_x"],
                result["fit_y"] - result["fit_std"],
                result["fit_y"] + result["fit_std"],
                color=color,
                alpha=0.1,
            )
        awgn_columns = {
            "psnr_db": ("image_reconstruction", "psnr_mean_db"),
            "ssim": ("image_reconstruction", "ssim_mean"),
            "nmse_db": ("csi_compression", "nmse_mean_db"),
        }
        awgn_task, awgn_metric = awgn_columns[metric]
        awgn_x = []
        awgn_y = []
        for row in awgn_rows:
            try:
                x_value = float(row["esnr_db"])
                y_value = float(row[awgn_metric])
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("task_kind") == awgn_task and np.isfinite(y_value):
                awgn_x.append(x_value)
                awgn_y.append(y_value)
        if len(awgn_x) >= 2:
            awgn_x = np.asarray(awgn_x, np.float64)
            awgn_y = np.asarray(awgn_y, np.float64)
            keep = (
                (awgn_x >= target_esnr_db - fit_window_db)
                & (awgn_x <= target_esnr_db + fit_window_db)
            )
            if np.count_nonzero(keep) >= 2:
                awgn_x = awgn_x[keep]
                awgn_y = awgn_y[keep]
            degree = min(3, int(np.unique(awgn_x).size) - 1)
            fit_x = np.linspace(
                target_esnr_db - fit_window_db,
                target_esnr_db + fit_window_db,
                160,
            )
            fit_y = np.polyval(np.polyfit(awgn_x, awgn_y, degree), fit_x)
            axis.plot(
                fit_x,
                fit_y,
                color="0.35",
                linewidth=1.5,
                linestyle="--",
                label="AWGN",
            )
        axis.axvline(target_esnr_db, color="black", linestyle="--", linewidth=1)
        axis.set_xlim(
            target_esnr_db - fit_window_db,
            target_esnr_db + fit_window_db,
        )
        axis.set_title(f"{title} near {target_esnr_db:g} dB ESNR")
        axis.set_xlabel("Measured ESNR (dB)")
        axis.set_ylabel(title)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)

    plot_path = destination / "quicklook.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    return {
        "plot": plot_path,
        "fits_json": summary_path,
        "fits_csv": csv_path if fit_rows else None,
        "awgn_baseline": destination / "awgn_baseline.csv" if awgn_rows else None,
    }


def run(args) -> None:
    info = load_bundle_info(args.bundle)
    if info["kind"] in {
        "multi_waveform",
        "combined_task_multi_waveform",
    } and args.backend == "simulation":
        raise ValueError(
            "multi-waveform bundles use --backend dummy or usrp so the OTA "
            "header is exercised"
        )
    if len(args.channels) != info["ports"]:
        raise ValueError("the channel count must match the bundle port count")
    if args.in_band_per_waveform_count > 0 and not info.get("waveform_names"):
        raise ValueError("in-band waveform quota requires a multi-waveform bundle")
    if args.adaptive_rx_gain and args.backend != "usrp":
        raise ValueError("adaptive Rx gain requires --backend usrp")
    if args.adaptive_rx_gain_window <= 0:
        raise ValueError("adaptive Rx gain window must be positive")
    run_dir, output_path, calibration_path = prepare_experiment_output(args, info)
    args._run_dir = run_dir
    args._output_path = output_path
    args._calibration_path = calibration_path
    print(f"run_dir={run_dir}", flush=True)
    print(f"measurement_log={output_path}", flush=True)
    source = USRPCaptureSource(args, info) if args.backend == "usrp" else None
    host, port = args.server
    total = 0
    failures = 0
    task_kinds = info.get("task_kinds", ("none",))
    combinations = tuple(
        (task, waveform)
        for task in task_kinds
        for waveform in info.get("waveform_names", ())
    )
    waveform_counts = {key: 0 for key in combinations}
    in_band_counts = {key: 0 for key in combinations}
    target_grid = tuple(args.target_esnr_grid or (float(args.target_esnr_db),))
    target_quotas = None
    target_order = None
    target_bin_counts = None
    active_target_position = 0
    if args.target_esnr_grid is not None:
        target_quotas, target_order = balanced_target_plan(
            target_grid, args.in_band_per_waveform_count, args.seed
        )
        target_bin_counts = {
            (task, waveform, target_index): 0
            for task, waveform in combinations
            for target_index in range(len(target_grid))
        }

    def active_target_index() -> int:
        return 0 if target_order is None else target_order[active_target_position]

    def active_target_db() -> float:
        return float(target_grid[active_target_index()])

    def target_stage_finished(target_index: int) -> bool:
        if target_bin_counts is None or target_quotas is None:
            return False
        quota = target_quotas[target_index]
        return all(
            target_bin_counts[(task, waveform, target_index)] >= quota
            for task, waveform in combinations
        )

    def finished() -> bool:
        if args.count > 0 and total >= args.count:
            return True
        if (
            args.in_band_per_waveform_count > 0
            and in_band_counts
            and (
                all(
                    target_bin_counts[(task, waveform, target_index)]
                    >= target_quotas[target_index]
                    for task, waveform in combinations
                    for target_index in range(len(target_grid))
                )
                if target_bin_counts is not None
                else all(
                    value >= args.in_band_per_waveform_count
                    for value in in_band_counts.values()
                )
            )
        ):
            return True
        return bool(
            args.per_waveform_count > 0
            and waveform_counts
            and all(
                value >= args.per_waveform_count
                for value in waveform_counts.values()
            )
        )

    started = time.perf_counter()
    adaptive_window = []
    if target_order is not None:
        plan_text = ", ".join(
            f"{target_grid[index]:g}dB×{target_quotas[index]}"
            for index in target_order
        )
        print(
            "balanced ESNR sweep per task/waveform: "
            f"{plan_text}; total={args.in_band_per_waveform_count}",
            flush=True,
        )
    with socket.create_connection((host, port), timeout=args.connect_timeout_sec) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if args.auto_rx_gain:
            _, calibration_values = auto_calibrate_rx_gain(
                sock,
                args,
                info,
                source,
                target_esnr_db=active_target_db(),
            )
            calibration_path.parent.mkdir(parents=True, exist_ok=True)
            with calibration_path.open(
                "a", encoding="utf-8", buffering=1
            ) as calibration_output:
                for value in calibration_values:
                    calibration_output.write(
                        json.dumps(value, sort_keys=True) + "\n"
                    )
            print(f"calibration_log={calibration_path}", flush=True)
        with output_path.open("a", encoding="utf-8", buffering=1) as output:
            while not finished():
                capture_target_esnr_db = active_target_db()
                capture_target_index = active_target_index()
                size = min(
                    args.batch_size,
                    args.count - total if args.count > 0 else args.batch_size,
                )
                try:
                    values = request_measurement_batch(
                        sock, args, info, total, source, size
                    )
                except Exception:
                    failures += size
                    raise
                for value in values:
                    value["label"] = args.label
                    value["timestamp_unix"] = time.time()
                    in_target_band = bool(
                        value.get("valid", True)
                        and np.isfinite(value.get("esnr_db", np.nan))
                        and abs(value["esnr_db"] - capture_target_esnr_db)
                        <= args.target_esnr_tolerance_db
                    )
                    value["target_esnr_db"] = capture_target_esnr_db
                    if target_bin_counts is not None:
                        value["target_esnr_grid_index"] = capture_target_index
                    value["target_esnr_tolerance_db"] = float(
                        args.target_esnr_tolerance_db
                    )
                    value["in_target_esnr_band"] = in_target_band
                    output.write(json.dumps(value, sort_keys=True) + "\n")
                    total += 1
                    waveform = value.get("waveform")
                    task = value.get("task_kind", task_kinds[0])
                    combination = (task, waveform)
                    if not value.get("valid", True):
                        failures += 1
                    elif combination in waveform_counts:
                        waveform_counts[combination] += 1
                        if in_target_band:
                            if target_bin_counts is None:
                                in_band_counts[combination] += 1
                            else:
                                bin_key = (*combination, capture_target_index)
                                if (
                                    target_bin_counts[bin_key]
                                    < target_quotas[capture_target_index]
                                ):
                                    target_bin_counts[bin_key] += 1
                                    in_band_counts[combination] += 1
                    rate = total / max(time.perf_counter() - started, 1e-9)
                    if args.in_band_per_waveform_count > 0 and in_band_counts:
                        sections = [
                            "/".join(
                                str(in_band_counts[(task_name, waveform_name)])
                                for waveform_name in info["waveform_names"]
                            )
                            for task_name in task_kinds
                        ]
                        quota_text = (
                            f" Q=[{'|'.join(sections)}]/"
                            f"{args.in_band_per_waveform_count}"
                        )
                    else:
                        quota_text = ""
                    display(value, args.label, rate, failures, quota_text)
                target_changed = False
                if (
                    target_order is not None
                    and target_stage_finished(capture_target_index)
                    and active_target_position + 1 < len(target_order)
                ):
                    active_target_position += 1
                    target_changed = True
                    adaptive_window.clear()
                    print(
                        f"\nESNR target {capture_target_esnr_db:g} dB complete; "
                        f"next target={active_target_db():g} dB",
                        flush=True,
                    )
                if args.adaptive_rx_gain:
                    if not target_changed:
                        adaptive_window.extend(values)
                    if len(adaptive_window) >= args.adaptive_rx_gain_window:
                        monitor_values = adaptive_window[
                            -args.adaptive_rx_gain_window :
                        ]
                        adaptive_window.clear()
                        decision = adaptive_gain_decision(
                            monitor_values,
                            args,
                            target_esnr_db=active_target_db(),
                        )
                        if decision is not None:
                            actual_gain = source.set_gain(
                                decision["requested_gain_db"]
                            )
                            decision["actual_gain_db"] = actual_gain
                            for _ in range(args.auto_rx_gain_discard_captures):
                                source.capture(info["capture_samples"])
                            calibration_path.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            with calibration_path.open(
                                "a", encoding="utf-8", buffering=1
                            ) as calibration_output:
                                calibration_output.write(
                                    json.dumps(decision, sort_keys=True) + "\n"
                                )
                            median_text = (
                                f"{decision['median_esnr_db']:.2f}"
                                if np.isfinite(decision["median_esnr_db"])
                                else "nan"
                            )
                            print(
                                f"\nAGC {decision['reason']} "
                                f"median={median_text}dB "
                                f"gain={decision['previous_gain_db']:.1f}"
                                f"->{actual_gain:.1f}dB",
                                flush=True,
                            )
    print()
    if waveform_counts:
        print(
            "combination_counts "
            + " ".join(
                f"{task}/{waveform}={count}"
                for (task, waveform), count in waveform_counts.items()
            )
        )
        if target_bin_counts is not None:
            for target_index, target in enumerate(target_grid):
                print(
                    f"in_band_counts target={target:.3f}±"
                    f"{args.target_esnr_tolerance_db:.3f}dB "
                    + " ".join(
                        f"{task}/{waveform}="
                        f"{target_bin_counts[(task, waveform, target_index)]}"
                        for task, waveform in combinations
                    )
                )
        else:
            print(
                f"in_band_counts target={args.target_esnr_db:.3f}±"
                f"{args.target_esnr_tolerance_db:.3f}dB "
                + " ".join(
                    f"{task}/{waveform}={count}"
                    for (task, waveform), count in in_band_counts.items()
                )
            )


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", choices=("dummy", "simulation", "usrp"), default="dummy")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--server", type=parse_server, default=("127.0.0.1", 8081))
    parser.add_argument("--count", type=int, default=0, help="0 runs until interrupted")
    parser.add_argument(
        "--per-waveform-count",
        "--per-combination-count",
        dest="per_waveform_count",
        type=int,
        default=0,
        help="stop after every task/waveform combination reaches N valid captures",
    )
    parser.add_argument(
        "--in-band-per-waveform-count",
        "--in-band-per-combination-count",
        dest="in_band_per_waveform_count",
        type=int,
        default=0,
        help="stop after every task/waveform combination reaches N target-ESNR captures",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--label", default="measurement")
    parser.add_argument(
        "--experiment-name",
        default="ota",
        help="prefix for the collision-free experiment directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/magazine_new/ota"),
        help="parent directory for experiment-name_timestamp runs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="legacy explicit JSONL path; disables automatic run directory naming",
    )
    parser.add_argument(
        "--quicklook-fit-window-db",
        type=float,
        default=1.0,
        help="half-width around target ESNR for local cubic quicklook fits",
    )
    parser.add_argument(
        "--awgn-baseline",
        type=Path,
        default=Path("configs/ota/awgn_baseline.csv"),
        help="saved AWGN values overlaid on quicklook metric curves",
    )
    parser.add_argument(
        "--no-quicklook",
        dest="quicklook",
        action="store_false",
        help="do not generate quicklook plot and fit tables at exit",
    )
    parser.set_defaults(quicklook=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--connect-timeout-sec", type=float, default=10.0)

    parser.add_argument("--dummy-lag", type=int, default=1234)
    parser.add_argument("--dummy-cfo-hz", type=float, default=500.0)
    parser.add_argument("--dummy-snr-db", type=float, default=30.0)
    parser.add_argument("--simulation-snr-db", type=float, default=20.0)

    parser.add_argument(
        "--device-address", default=RX_USRP_SETTINGS["device_address"]
    )
    parser.add_argument("--mboard", type=int, default=RX_USRP_SETTINGS["mboard"])
    parser.add_argument("--subdev-spec", default=RX_USRP_SETTINGS["subdev_spec"])
    parser.add_argument(
        "--channels",
        type=parse_channels,
        default=list(RX_USRP_SETTINGS["channels"]),
    )
    parser.add_argument(
        "--antennas",
        type=parse_antennas,
        default=list(RX_USRP_SETTINGS["antennas"]),
    )
    parser.add_argument(
        "--rx-gain-db", type=float, default=RX_USRP_SETTINGS["gain_db"]
    )
    parser.add_argument(
        "--auto-rx-gain",
        action="store_true",
        help="initially calibrate one common Rx gain with ESNR bisection",
    )
    parser.add_argument(
        "--adaptive-rx-gain",
        action="store_true",
        help="continue correcting Rx gain from rolling ESNR after calibration",
    )
    parser.add_argument(
        "--adaptive-rx-gain-window",
        type=int,
        default=10,
        help="captures per rolling ESNR gain decision",
    )
    parser.add_argument(
        "--adaptive-rx-gain-max-step-db",
        type=float,
        default=5.0,
        help="maximum gain change per rolling ESNR decision",
    )
    parser.add_argument("--target-esnr-db", type=float, default=10.0)
    parser.add_argument(
        "--target-esnr-grid",
        type=parse_esnr_grid,
        help=(
            "balanced comma-separated AGC targets; the in-band per-combination "
            "quota is split evenly across these targets and target-block order "
            "is shuffled using --seed"
        ),
    )
    parser.add_argument(
        "--target-esnr-tolerance-db", type=float, default=0.5
    )
    parser.add_argument("--auto-rx-gain-min-db", type=float, default=0.0)
    parser.add_argument("--auto-rx-gain-max-db", type=float, default=40.0)
    parser.add_argument(
        "--auto-rx-gain-coarse-step-db", type=float, default=5.0
    )
    parser.add_argument(
        "--auto-rx-gain-fine-step-db", type=float, default=0.5
    )
    parser.add_argument(
        "--auto-rx-gain-probe-captures", type=int, default=10
    )
    parser.add_argument(
        "--auto-rx-gain-discard-captures", type=int, default=1
    )
    parser.add_argument(
        "--auto-rx-gain-max-peak-dbfs", type=float, default=-3.0
    )
    parser.add_argument(
        "--auto-rx-gain-max-clipping-fraction", type=float, default=1e-4
    )
    parser.add_argument(
        "--calibration-output",
        help="default: OUTPUT stem plus .calibration before the suffix",
    )
    parser.add_argument(
        "--carrier-frequency-hz",
        type=float,
        default=RX_USRP_SETTINGS["carrier_frequency_hz"],
    )
    parser.add_argument(
        "--lo-offset-hz", type=float, default=RX_USRP_SETTINGS["lo_offset_hz"]
    )
    parser.add_argument(
        "--rf-bandwidth-hz",
        type=float,
        default=RX_USRP_SETTINGS["rf_bandwidth_hz"],
    )
    parser.add_argument(
        "--clock-source", default=RX_USRP_SETTINGS["clock_source"]
    )
    parser.add_argument(
        "--time-source", default=RX_USRP_SETTINGS["time_source"]
    )
    parser.add_argument(
        "--time-initialization",
        choices=("now", "unknown_pps", "none"),
        default=RX_USRP_SETTINGS["time_initialization"],
    )
    parser.add_argument(
        "--disable-dc-correction",
        action=argparse.BooleanOptionalAction,
        default=RX_USRP_SETTINGS["disable_dc_correction"],
    )
    parser.add_argument(
        "--otw-format",
        choices=("sc16", "sc8"),
        default=RX_USRP_SETTINGS["otw_format"],
    )
    parser.add_argument("--recv-timeout-sec", type=float, default=1.0)
    parser.add_argument(
        "--empty-recv-retries",
        type=int,
        default=3,
        help="extra recv calls allowed after UHD returns zero samples",
    )
    parser.add_argument(
        "--max-capture-retries",
        type=int,
        default=0,
        help="reissue a failed timed capture up to N times; 0 retries forever",
    )
    parser.add_argument(
        "--capture-retry-delay-sec",
        type=float,
        default=0.05,
        help="host delay before reissuing a failed timed capture",
    )
    parser.add_argument(
        "--stream-start-delay-sec",
        type=float,
        default=0.05,
        help="future timed-start margin for aligned multi-channel captures",
    )
    parser.add_argument(
        "--live-plot",
        action="store_true",
        help="show a nonblocking live two-channel time/FFT diagnostic window",
    )
    parser.add_argument(
        "--live-plot-every",
        type=int,
        default=1,
        help="update the live plot every N captures",
    )
    parser.add_argument(
        "--live-plot-fft-size",
        type=int,
        default=4096,
        help="FFT size for the live RF spectrum",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    quotas = (
        int(args.count > 0)
        + int(args.per_waveform_count > 0)
        + int(args.in_band_per_waveform_count > 0)
    )
    if quotas > 1:
        raise ValueError(
            "choose only one of --count, --per-waveform-count, or "
            "--in-band-per-waveform-count"
        )
    if args.auto_rx_gain and args.backend != "usrp":
        raise ValueError("--auto-rx-gain requires --backend usrp")
    if args.auto_rx_gain and args.auto_rx_gain_probe_captures <= 0:
        raise ValueError("--auto-rx-gain-probe-captures must be positive")
    if args.auto_rx_gain_discard_captures < 0:
        raise ValueError("--auto-rx-gain-discard-captures cannot be negative")
    if args.target_esnr_tolerance_db <= 0:
        raise ValueError("--target-esnr-tolerance-db must be positive")
    if args.target_esnr_grid is not None:
        if args.backend != "usrp" or not args.adaptive_rx_gain:
            raise ValueError(
                "--target-esnr-grid requires --backend usrp and --adaptive-rx-gain"
            )
        if args.in_band_per_waveform_count <= 0:
            raise ValueError(
                "--target-esnr-grid requires --in-band-per-combination-count"
            )
    if args.quicklook_fit_window_db <= 0:
        raise ValueError("--quicklook-fit-window-db must be positive")
    if args.stream_start_delay_sec <= 0:
        raise ValueError("--stream-start-delay-sec must be positive")
    if args.empty_recv_retries < 0:
        raise ValueError("--empty-recv-retries cannot be negative")
    if args.max_capture_retries < 0:
        raise ValueError("--max-capture-retries cannot be negative")
    if args.capture_retry_delay_sec < 0:
        raise ValueError("--capture-retry-delay-sec cannot be negative")
    if args.live_plot_every <= 0:
        raise ValueError("--live-plot-every must be positive")
    if args.live_plot_fft_size <= 0:
        raise ValueError("--live-plot-fft-size must be positive")
    if args.in_band_per_waveform_count > 0 and not args.bundle:
        raise ValueError("in-band waveform quota requires a bundle")
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nmeasurement interrupted by user", flush=True)
    finally:
        output_path = getattr(args, "_output_path", None)
        run_dir = getattr(args, "_run_dir", None)
        if args.quicklook and output_path is not None and Path(output_path).exists():
            try:
                artifacts = generate_ota_quicklook(
                    output_path,
                    run_dir,
                    target_esnr_db=args.target_esnr_db,
                    fit_window_db=args.quicklook_fit_window_db,
                    awgn_baseline_path=args.awgn_baseline,
                )
                print(f"quicklook={artifacts['plot']}", flush=True)
                print(f"quicklook_fits={artifacts['fits_csv']}", flush=True)
            except Exception as exc:
                print(f"quicklook generation failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
