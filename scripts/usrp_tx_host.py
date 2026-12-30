#!/usr/bin/env python3
"""Continuously transmit a two-port waveform from a prepared NPZ bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


# =============================================================================
# EDITABLE USRP TX HARDWARE SETTINGS
#
# These defaults match lte_mimo_nosync_tx.py (two N210/X310-style
# daughterboards).  For a B210, for example, change subdev_spec to the value
# reported by uhd_usrp_probe (commonly "A:A A:B"), or set it to "" to retain
# UHD's device default.  master_clock_rate, when required by X-series devices,
# belongs in device_address, e.g. "addr0=...,master_clock_rate=184.32e6".
# Every value can also be overridden from the command line.
# =============================================================================
TX_USRP_SETTINGS = {
    "device_address": "",
    "mboard": 0,
    "subdev_spec": "A:0 B:0",
    "channels": [0, 1],
    "antennas": ["TX/RX", "TX/RX"],
    "gain_db": 0.0,
    "carrier_frequency_hz": 2.2e9,  # None: use the value stored in the NPZ.
    "lo_offset_hz": 0.0,
    "rf_bandwidth_hz": None,  # None: let UHD select the analog filter.
    "clock_source": "internal",
    "time_source": "internal",
    # "now" needs no wired PPS; "unknown_pps" reproduces the old script.
    "time_initialization": "now",  # one of: now, unknown_pps, none
    "otw_format": "sc16",
    "start_delay_sec": 0.1,
    "digital_scale": 1.0,
}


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


def initialize_time(device, uhd, mode: str, mboard: int) -> None:
    if mode == "now":
        device.set_time_now(uhd.types.TimeSpec(0.0), mboard)
    elif mode == "unknown_pps":
        device.set_time_unknown_pps(uhd.types.TimeSpec(0.0))
    elif mode != "none":
        raise ValueError(f"unsupported time initialization mode: {mode}")


def configure_tx_usrp(device, uhd, args, sample_rate: float, carrier: float) -> None:
    """Apply motherboard, daughterboard and RF settings before streaming."""

    mboard = int(args.mboard)
    if not 0 <= mboard < device.get_num_mboards():
        raise ValueError(f"requested motherboard {mboard} is unavailable")
    if args.clock_source:
        device.set_clock_source(args.clock_source, mboard)
    if args.time_source:
        device.set_time_source(args.time_source, mboard)
    if args.subdev_spec:
        device.set_tx_subdev_spec(uhd.usrp.SubdevSpec(args.subdev_spec), mboard)
    initialize_time(device, uhd, args.time_initialization, mboard)

    if max(args.channels) >= device.get_tx_num_channels():
        raise ValueError(
            f"requested Tx channels {args.channels}, but UHD exposes "
            f"{device.get_tx_num_channels()} after subdevice configuration"
        )
    if len(args.antennas) != len(args.channels):
        raise ValueError("--antennas must contain one value per Tx channel")

    tune_request = uhd.libpyuhd.types.tune_request(
        carrier, args.lo_offset_hz
    )
    for index, channel in enumerate(args.channels):
        device.set_tx_rate(sample_rate, channel)
        device.set_tx_freq(tune_request, channel)
        device.set_tx_gain(args.tx_gain_db, channel)
        device.set_tx_antenna(args.antennas[index], channel)
        if args.rf_bandwidth_hz is not None:
            device.set_tx_bandwidth(args.rf_bandwidth_hz, channel)

    print(f"Tx subdevices: {device.get_tx_subdev_spec(mboard)}")
    for channel in args.channels:
        print(
            f"Tx ch{channel}: antenna={device.get_tx_antenna(channel)} "
            f"rate={device.get_tx_rate(channel):.0f} "
            f"freq={device.get_tx_freq(channel):.0f} "
            f"gain={device.get_tx_gain(channel):.1f}"
        )


def load_transmission(path: Path, scale_override: float | None) -> dict:
    with np.load(path, allow_pickle=False) as values:
        kind = (
            str(np.asarray(values["bundle_kind"]).reshape(()).item())
            if "bundle_kind" in values
            else "single"
        )
        sample_rate = float(np.asarray(values["sample_rate_hz"]).reshape(()).item())
        carrier = float(
            np.asarray(values["carrier_frequency_hz"]).reshape(()).item()
        )
        guard = int(np.asarray(values["guard_samples"]).reshape(()).item())
        bundle_scale = float(
            np.asarray(values["digital_scale"]).reshape(()).item()
        )
        bundle_id = str(np.asarray(values["bundle_id"]).reshape(()).item())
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
                    else "none",
                )
            )
            waveform_names = tuple(
                str(value) for value in values["waveform_names"].tolist()
            )
        elif kind == "single":
            payloads = np.asarray(values["tx_samples"], dtype=np.complex64)[None]
            controls = None
            schedule = np.zeros(1, dtype=np.int8)
            task_schedule = np.zeros(1, dtype=np.int8)
            task_kinds = ("none",)
            waveform_names = (
                str(np.asarray(values["preset"]).reshape(()).item()),
            )
        else:
            raise ValueError(f"unsupported bundle kind: {kind!r}")
        audit = {
            name: np.asarray(values[name]).copy()
            for name in (
                "resource_occupancy",
                "resource_nonzero_fraction",
                "payload_re_power",
                "pilot_re_power",
                "payload_time_rms",
                "payload_component_peak",
                "payload_papr_db",
                "task_repetitions",
            )
            if name in values
        }
        ota_sample_scale = (
            float(np.asarray(values["ota_sample_scale"]).reshape(()).item())
            if "ota_sample_scale" in values
            else 1.0
        )
        dac_headroom = (
            float(np.asarray(values["dac_headroom"]).reshape(()).item())
            if "dac_headroom" in values
            else np.nan
        )
    scale = bundle_scale if scale_override is None else float(scale_override)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("digital scale must be finite and positive")
    peak = float(np.max(np.abs(payloads)))
    component_peak = float(
        max(np.max(np.abs(payloads.real)), np.max(np.abs(payloads.imag)))
    )
    if controls is not None:
        peak = max(peak, float(np.max(np.abs(controls))))
        component_peak = max(
            component_peak,
            float(max(np.max(np.abs(controls.real)), np.max(np.abs(controls.imag)))),
        )
    peak *= scale
    component_peak *= scale
    if not np.isfinite(peak):
        raise ValueError("scaled waveform peak is not finite")
    return {
        "kind": kind,
        "bundle_id": bundle_id,
        "payloads": payloads,
        "controls": controls,
        "schedule": schedule,
        "task_schedule": task_schedule,
        "task_kinds": task_kinds,
        "waveform_names": waveform_names,
        "sample_rate_hz": sample_rate,
        "carrier_frequency_hz": carrier,
        "guard_samples": guard,
        "digital_scale": scale,
        "peak": peak,
        "component_peak": component_peak,
        "ports": int(payloads.shape[-2]),
        "audit": audit,
        "ota_sample_scale": ota_sample_scale,
        "dac_headroom": dac_headroom,
    }


def build_period_details(
    transmission: dict, schedule_index: int
) -> tuple[np.ndarray, int, int]:
    waveform_id = int(transmission["schedule"][schedule_index])
    task_id = int(transmission["task_schedule"][schedule_index])
    pieces = [
        np.zeros(
            (transmission["ports"], transmission["guard_samples"]),
            dtype=np.complex64,
        )
    ]
    if transmission["controls"] is not None:
        pieces.append(transmission["controls"][schedule_index])
    payloads = transmission["payloads"]
    pieces.append(
        payloads[task_id, waveform_id]
        if payloads.ndim == 4
        else payloads[waveform_id]
    )
    period = np.concatenate(pieces, axis=1)
    period *= transmission["digital_scale"]
    # UHD sc16 conversion is bounded independently on the I and Q
    # components.  Saturate explicitly so deliberate sigma-based scaling
    # cannot wrap or depend on converter-specific out-of-range behavior.
    period.real = np.clip(period.real, -1.0, 1.0)
    period.imag = np.clip(period.imag, -1.0, 1.0)
    return period.astype(np.complex64, copy=False), task_id, waveform_id


def build_period(transmission: dict, schedule_index: int) -> tuple[np.ndarray, int]:
    """Backward-compatible helper returning period and waveform ID."""

    period, _, waveform_id = build_period_details(transmission, schedule_index)
    return period, waveform_id


def run(args) -> None:
    transmission = load_transmission(
        args.bundle, args.digital_scale
    )
    sample_rate = transmission["sample_rate_hz"]
    bundle_carrier = transmission["carrier_frequency_hz"]
    carrier = (
        bundle_carrier
        if args.carrier_frequency_hz is None
        else args.carrier_frequency_hz
    )
    if len(args.channels) != transmission["ports"]:
        raise ValueError(
            f"bundle has {transmission['ports']} ports but channels={args.channels}"
        )
    example_period, _, _ = build_period_details(transmission, 0)
    clipped_components = float(
        np.mean(
            np.concatenate(
                [
                    (np.abs(example_period.real) >= 1.0).reshape(-1),
                    (np.abs(example_period.imag) >= 1.0).reshape(-1),
                ]
            )
        )
    )
    clipped_samples = float(
        np.mean(
            (np.abs(example_period.real) >= 1.0)
            | (np.abs(example_period.imag) >= 1.0)
        )
    )
    print(
        f"bundle={transmission['bundle_id']} kind={transmission['kind']} "
        f"shape={example_period.shape} rate={sample_rate} carrier={carrier} "
        f"scale={transmission['digital_scale']} "
        f"unclipped_complex_peak={transmission['peak']:.5f} "
        f"unclipped_component_peak={transmission['component_peak']:.5f} "
        f"output_peak={np.max(np.abs(example_period)):.5f} "
        f"clip_component={clipped_components:.3e} "
        f"clip_sample={clipped_samples:.3e} "
        f"waveforms={','.join(transmission['waveform_names'])} "
        f"schedule={len(transmission['schedule'])}"
    )
    if args.inspect:
        audit = transmission["audit"]
        if "resource_occupancy" in audit:
            repetitions = audit.get(
                "task_repetitions",
                np.ones(len(transmission["task_kinds"]), np.int64),
            )
            print(
                f"ota_sample_scale={transmission['ota_sample_scale']:.6f} "
                f"dac_headroom={transmission['dac_headroom']:.3f}"
            )
            for task_id, task in enumerate(transmission["task_kinds"]):
                for waveform_id, waveform in enumerate(
                    transmission["waveform_names"]
                ):
                    payload_power = float(
                        audit["payload_re_power"][task_id, waveform_id]
                    )
                    pilot_power = float(
                        audit["pilot_re_power"][task_id, waveform_id]
                    )
                    ratio_db = 10.0 * np.log10(
                        max(pilot_power, 1e-20) / max(payload_power, 1e-20)
                    )
                    print(
                        f"task={task:<20} wf={waveform:<13} "
                        f"blocks={int(repetitions[task_id]):3d} "
                        f"occupancy={100.0 * float(audit['resource_occupancy'][task_id, waveform_id]):6.2f}% "
                        f"nonzero={100.0 * float(audit.get('resource_nonzero_fraction', audit['resource_occupancy'])[task_id, waveform_id]):6.2f}% "
                        f"payload_RE={payload_power:.5f} "
                        f"pilot_RE={pilot_power:.5f} "
                        f"pilot/payload={ratio_db:+.3f}dB "
                        f"rms={float(audit['payload_time_rms'][task_id, waveform_id]):.5f} "
                        f"peakIQ={float(audit['payload_component_peak'][task_id, waveform_id]):.5f} "
                        f"PAPR={float(audit['payload_papr_db'][task_id, waveform_id]):.2f}dB"
                    )
        return
    try:
        import uhd
    except ImportError as exc:
        raise RuntimeError("USRP transmit requires the UHD Python package") from exc

    if not args.device_address:
        raise ValueError("Set --device-address for the connected USRP")
    device = uhd.usrp.MultiUSRP(args.device_address)
    configure_tx_usrp(device, uhd, args, sample_rate, carrier)

    stream_args = uhd.usrp.StreamArgs("fc32", args.otw_format)
    stream_args.channels = args.channels
    streamer = device.get_tx_stream(stream_args)
    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = True
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    metadata.time_spec = uhd.types.TimeSpec(
        device.get_time_now().get_real_secs() + args.start_delay_sec
    )
    repetitions = 0
    combination_counts = np.zeros(
        (len(transmission["task_kinds"]), len(transmission["waveform_names"])),
        dtype=np.int64,
    )
    print("transmitting; press Ctrl-C to stop", flush=True)
    try:
        while args.repeat <= 0 or repetitions < args.repeat:
            schedule_index = repetitions % len(transmission["schedule"])
            period, task_id, waveform_id = build_period_details(
                transmission, schedule_index
            )
            offset = 0
            while offset < period.shape[1]:
                count = int(streamer.send(period[:, offset:], metadata))
                if count <= 0:
                    raise RuntimeError("USRP transmitted zero samples")
                offset += count
                metadata.start_of_burst = False
                metadata.has_time_spec = False
            repetitions += 1
            combination_counts[task_id, waveform_id] += 1
            if args.status_every > 0 and repetitions % args.status_every == 0:
                counts = ",".join(
                    f"{task}/{waveform}:{int(combination_counts[task_id_value, waveform_id_value])}"
                    for task_id_value, task in enumerate(transmission["task_kinds"])
                    for waveform_id_value, waveform in enumerate(transmission["waveform_names"])
                )
                print(
                    f"sent={repetitions} seq={schedule_index} "
                    f"task={transmission['task_kinds'][task_id]} "
                    f"wf={transmission['waveform_names'][waveform_id]} "
                    f"counts=[{counts}]",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        metadata.has_time_spec = False
        metadata.start_of_burst = False
        metadata.end_of_burst = True
        streamer.send(
            np.zeros((len(args.channels), 0), dtype=np.complex64), metadata
        )
    print(f"stopped after {repetitions} periods")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument(
        "--device-address", default=TX_USRP_SETTINGS["device_address"]
    )
    parser.add_argument("--mboard", type=int, default=TX_USRP_SETTINGS["mboard"])
    parser.add_argument("--subdev-spec", default=TX_USRP_SETTINGS["subdev_spec"])
    parser.add_argument(
        "--channels",
        type=parse_channels,
        default=list(TX_USRP_SETTINGS["channels"]),
    )
    parser.add_argument(
        "--antennas",
        type=parse_antennas,
        default=list(TX_USRP_SETTINGS["antennas"]),
    )
    parser.add_argument(
        "--tx-gain-db", type=float, default=TX_USRP_SETTINGS["gain_db"]
    )
    parser.add_argument(
        "--carrier-frequency-hz",
        type=float,
        default=TX_USRP_SETTINGS["carrier_frequency_hz"],
    )
    parser.add_argument(
        "--lo-offset-hz", type=float, default=TX_USRP_SETTINGS["lo_offset_hz"]
    )
    parser.add_argument(
        "--rf-bandwidth-hz",
        type=float,
        default=TX_USRP_SETTINGS["rf_bandwidth_hz"],
    )
    parser.add_argument(
        "--clock-source", default=TX_USRP_SETTINGS["clock_source"]
    )
    parser.add_argument(
        "--time-source", default=TX_USRP_SETTINGS["time_source"]
    )
    parser.add_argument(
        "--time-initialization",
        choices=("now", "unknown_pps", "none"),
        default=TX_USRP_SETTINGS["time_initialization"],
    )
    parser.add_argument(
        "--digital-scale",
        type=float,
        default=TX_USRP_SETTINGS["digital_scale"],
    )
    parser.add_argument(
        "--otw-format",
        choices=("sc16", "sc8"),
        default=TX_USRP_SETTINGS["otw_format"],
    )
    parser.add_argument(
        "--start-delay-sec",
        type=float,
        default=TX_USRP_SETTINGS["start_delay_sec"],
    )
    parser.add_argument("--repeat", type=int, default=0, help="0 transmits until interrupted")
    parser.add_argument(
        "--status-every",
        type=int,
        default=100,
        help="print waveform counts every N packets; 0 disables status",
    )
    return parser


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
