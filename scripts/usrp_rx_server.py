#!/usr/bin/env python3
"""Prepare USRP bundles or serve common simulation/USRP ESNR measurements."""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_otfs.channels import AWGNChannel
from semantic_otfs.models import (
    ADJSCCCsiCodec,
    PackedADJSCCCsiCodec,
    SemanticImageCodec,
)
from semantic_otfs.tasks import ImageReconstructionTask
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext
from semantic_otfs.usrp_rpc import recv_packet, send_packet
from semantic_otfs.usrp_multisession import (
    MULTI_WAVEFORMS,
    TASK_CSI_COMPRESSION,
    TASK_IMAGE_RECONSTRUCTION,
    CombinedTaskMultiWaveformBundle,
    MultiWaveformBundle,
    MultiWaveformMeasurementEngine,
    create_dummy_multi_usrp_bundle,
    load_any_usrp_bundle,
    save_combined_usrp_bundle,
    save_multi_usrp_bundle,
)
from semantic_otfs.usrp_session import (
    MeasurementEngine,
    create_dummy_usrp_bundle,
    save_usrp_bundle,
)
from semantic_otfs.waveforms import FramedMIMOWaveform


DEFAULT_CSI_DATASET = Path(
    "results/studies/magazine_new/csi_adjscc/data/"
    "deepmimo_i3_256x32/test.npy"
)
DEFAULT_CSI_CHECKPOINT = Path(
    "results/studies/magazine_new/csi_adjscc/"
    "deepmimo_i3_awgn10_k32/checkpoints/best.pt"
)
DEFAULT_PACKED_CSI_CHECKPOINT = Path(
    "results/studies/magazine_new/csi_analogdeepcmc/snapshots/"
    "deepmimo_i3_awgn10_k32_delay_spatial_rms_final_best.pt"
)
MULTI_BUNDLE_TYPES = (MultiWaveformBundle, CombinedTaskMultiWaveformBundle)


def resolve_repo_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _load_csi_packet(
    dataset_path: Path,
    source_index: int,
    sources_per_packet: int,
    target_source_index: int | None,
) -> tuple[np.ndarray, int, list[int]]:
    """Build one cyclic, distinct-source CSI packet without zero padding."""

    dataset = np.load(dataset_path, mmap_mode="r")
    if isinstance(dataset, np.lib.npyio.NpzFile):
        try:
            packet = np.asarray(dataset["csi"], dtype=np.complex64)
            stored_target = int(dataset["target_index"])
        finally:
            dataset.close()
        if packet.shape != (sources_per_packet, 256, 32):
            raise ValueError(
                f"packed CSI file has shape {packet.shape}, expected "
                f"({sources_per_packet}, 256, 32)"
            )
        selected_target = (
            stored_target if target_source_index is None else target_source_index
        )
        if not 0 <= selected_target < sources_per_packet:
            raise ValueError("--csi-target-source-index must be inside the packet")
        return packet, selected_target, list(range(sources_per_packet))
    if target_source_index is None:
        target_source_index = 0
    if dataset.ndim == 2:
        if sources_per_packet != 1 or source_index != 0:
            raise ValueError("a single CSI matrix only supports one source at index 0")
        packet = np.asarray(dataset, dtype=np.complex64)[None]
        indices = [0]
    else:
        if not 0 <= source_index < len(dataset):
            raise IndexError(
                f"CSI index {source_index} is outside [0, {len(dataset) - 1}]"
            )
        if sources_per_packet > len(dataset):
            raise ValueError("CSI packet cannot contain more sources than the dataset")
        indices = [
            (source_index + offset) % len(dataset)
            for offset in range(sources_per_packet)
        ]
        packet = np.stack(
            [np.asarray(dataset[index], dtype=np.complex64) for index in indices]
        )
    if not 0 <= target_source_index < sources_per_packet:
        raise ValueError("--csi-target-source-index must be inside the packet")
    target = packet[0].copy()
    target_index = indices.pop(0)
    values = list(packet[1:])
    values.insert(target_source_index, target)
    indices.insert(target_source_index, target_index)
    packet = np.stack(values).astype(np.complex64)
    if packet.shape != (sources_per_packet, 256, 32):
        raise ValueError(
            "expected packed CSI shape "
            f"[{sources_per_packet},256,32], got {packet.shape}"
        )
    return packet, target_source_index, indices


def _build_csi_codec(checkpoint: Path, metadata: dict):
    packed_sources = int(metadata.get("packed_sources", 1))
    if packed_sources > 1:
        return PackedADJSCCCsiCodec(
            checkpoint,
            snr_db=float(metadata["decoder_snr_db"]),
            sources_per_packet=packed_sources,
        )
    return ADJSCCCsiCodec(
        checkpoint, snr_db=float(metadata["decoder_snr_db"])
    )


def prepare_semantic(args) -> Path:
    task = ImageReconstructionTask(image_root=ROOT)
    sample = task.load_sample(args.image)
    model = SemanticImageCodec(args.model_snr_db, checkpoint_root=ROOT / "logs")
    model.load(args.device)
    try:
        encoded = model.encode(task.prepare_model_input(sample))
    finally:
        model.close()
    context = TrialContext(
        trial_id=0,
        sample_id=args.image,
        condition_id=f"usrp/{args.preset}",
        base_seed=args.seed,
        channel_seed=args.seed + 1,
        noise_seed=args.seed + 2,
        transform_seed=args.seed,
    )
    waveform = FramedMIMOWaveform(
        args.preset, args.model_snr_db, args.scs_khz
    )
    frame = waveform.transmit(encoded, context)
    return save_usrp_bundle(
        args.output,
        waveform,
        frame,
        encoded,
        context,
        carrier_frequency_hz=args.carrier_frequency_hz,
        guard_samples=args.guard_samples,
        digital_scale=args.digital_scale,
        source_image_u8=sample.target,
    )


def prepare_multi_semantic(args) -> Path:
    task = ImageReconstructionTask(image_root=ROOT)
    sample = task.load_sample(args.image)
    model = SemanticImageCodec(args.model_snr_db, checkpoint_root=ROOT / "logs")
    model.load(args.device)
    try:
        encoded = model.encode(task.prepare_model_input(sample))
    finally:
        model.close()
    context = TrialContext(
        trial_id=0,
        sample_id=args.image,
        condition_id="usrp/multi-waveform",
        base_seed=args.seed,
        channel_seed=args.seed + 1,
        noise_seed=args.seed + 2,
        transform_seed=args.seed,
    )
    return save_multi_usrp_bundle(
        args.output,
        encoded,
        context,
        model_snr_db=args.model_snr_db,
        scs_khz=args.scs_khz,
        schedule_cycles=args.schedule_cycles,
        schedule_seed=args.schedule_seed,
        session_id=args.session_id,
        carrier_frequency_hz=args.carrier_frequency_hz,
        guard_samples=args.guard_samples,
        digital_scale=args.digital_scale,
        source_image_u8=sample.target,
    )


def prepare_multi_csi(args) -> Path:
    dataset_path = resolve_repo_path(args.csi_dataset)
    checkpoint_value = args.csi_checkpoint or (
        DEFAULT_PACKED_CSI_CHECKPOINT
        if args.csi_sources_per_packet > 1
        else DEFAULT_CSI_CHECKPOINT
    )
    checkpoint_path = resolve_repo_path(checkpoint_value)
    if not dataset_path.exists():
        raise FileNotFoundError(f"CSI dataset not found: {dataset_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"CSI checkpoint not found: {checkpoint_path}")
    packet, target_source_index, source_indices = _load_csi_packet(
        dataset_path,
        args.csi_index,
        args.csi_sources_per_packet,
        args.csi_target_source_index,
    )
    if args.csi_sources_per_packet > 1:
        model = PackedADJSCCCsiCodec(
            checkpoint_path,
            snr_db=args.model_snr_db,
            sources_per_packet=args.csi_sources_per_packet,
        )
        model_input = {
            "csi": packet,
            "target_index": target_source_index,
        }
    else:
        model = ADJSCCCsiCodec(checkpoint_path, snr_db=args.model_snr_db)
        model_input = packet[0]
    model.load(args.device)
    try:
        encoded = model.encode(model_input)
    finally:
        model.close()
    if args.csi_sources_per_packet > 1 and np.asarray(encoded.symbols).size % 72:
        raise ValueError(
            "packed CSI feedback must be divisible by 72 to avoid OFDM padding; "
            f"got {np.asarray(encoded.symbols).size} symbols"
        )
    sample_id = (
        f"{dataset_path}#sources={','.join(map(str, source_indices))}"
        f";target_slot={target_source_index}"
    )
    context = TrialContext(
        trial_id=0,
        sample_id=sample_id,
        condition_id="usrp/multi-waveform/csi-compression",
        base_seed=args.seed,
        channel_seed=args.seed + 1,
        noise_seed=args.seed + 2,
        transform_seed=args.seed,
    )
    return save_multi_usrp_bundle(
        args.output,
        encoded,
        context,
        model_snr_db=args.model_snr_db,
        scs_khz=args.scs_khz,
        schedule_cycles=args.schedule_cycles,
        schedule_seed=args.schedule_seed,
        session_id=args.session_id,
        carrier_frequency_hz=args.carrier_frequency_hz,
        guard_samples=args.guard_samples,
        digital_scale=args.digital_scale,
        source_csi=packet if args.csi_sources_per_packet > 1 else packet[0],
        task_kind=TASK_CSI_COMPRESSION,
        model_checkpoint=checkpoint_value,
    )


def prepare_multi_combined(args) -> Path:
    if not args.image:
        raise ValueError("combined prepare requires --image")
    image_task = ImageReconstructionTask(image_root=ROOT)
    image_sample = image_task.load_sample(args.image)
    image_model = SemanticImageCodec(
        args.model_snr_db, checkpoint_root=ROOT / "logs"
    )
    image_model.load(args.device)
    try:
        image_encoded = image_model.encode(
            image_task.prepare_model_input(image_sample)
        )
    finally:
        image_model.close()

    dataset_path = resolve_repo_path(args.csi_dataset)
    checkpoint_value = args.csi_checkpoint or (
        DEFAULT_PACKED_CSI_CHECKPOINT
        if args.csi_sources_per_packet > 1
        else DEFAULT_CSI_CHECKPOINT
    )
    checkpoint_path = resolve_repo_path(checkpoint_value)
    packet, target_source_index, source_indices = _load_csi_packet(
        dataset_path,
        args.csi_index,
        args.csi_sources_per_packet,
        args.csi_target_source_index,
    )
    if args.csi_sources_per_packet > 1:
        csi_model = PackedADJSCCCsiCodec(
            checkpoint_path,
            snr_db=args.model_snr_db,
            sources_per_packet=args.csi_sources_per_packet,
        )
        csi_model_input = {
            "csi": packet,
            "target_index": target_source_index,
        }
    else:
        csi_model = ADJSCCCsiCodec(checkpoint_path, snr_db=args.model_snr_db)
        csi_model_input = packet[0]
    csi_model.load(args.device)
    try:
        csi_encoded = csi_model.encode(csi_model_input)
    finally:
        csi_model.close()
    if args.csi_sources_per_packet > 1 and np.asarray(csi_encoded.symbols).size % 72:
        raise ValueError("packed CSI feedback must be divisible by 72")
    csi_sample_id = (
        f"{dataset_path}#sources={','.join(map(str, source_indices))}"
        f";target_slot={target_source_index}"
    )
    contexts = (
        TrialContext(
            0,
            args.image,
            "usrp/combined/image-reconstruction",
            args.seed,
            args.seed + 1,
            args.seed + 2,
            args.seed,
        ),
        TrialContext(
            0,
            csi_sample_id,
            "usrp/combined/csi-compression",
            args.seed,
            args.seed + 3,
            args.seed + 4,
            args.seed,
        ),
    )
    return save_combined_usrp_bundle(
        args.output,
        image_encoded,
        csi_encoded,
        contexts[0],
        contexts[1],
        source_image_u8=image_sample.target,
        source_csi=packet if args.csi_sources_per_packet > 1 else packet[0],
        csi_model_checkpoint=checkpoint_value,
        model_snr_db=args.model_snr_db,
        scs_khz=args.scs_khz,
        schedule_cycles=args.schedule_cycles,
        schedule_seed=args.schedule_seed,
        session_id=args.session_id,
        carrier_frequency_hz=args.carrier_frequency_hz,
        guard_samples=args.guard_samples,
        digital_scale=args.digital_scale,
        dac_headroom=args.dac_headroom,
    )
def prepare(args) -> None:
    if args.multi_waveform and args.dummy:
        path = create_dummy_multi_usrp_bundle(
            args.output,
            payload_symbols=args.payload_symbols,
            schedule_cycles=args.schedule_cycles,
            seed=args.seed,
            model_snr_db=args.model_snr_db,
            scs_khz=args.scs_khz,
            schedule_seed=args.schedule_seed,
            session_id=args.session_id,
            carrier_frequency_hz=args.carrier_frequency_hz,
            guard_samples=args.guard_samples,
            digital_scale=args.digital_scale,
        )
    elif args.multi_waveform and args.task == "combined":
        path = prepare_multi_combined(args)
    elif args.multi_waveform and args.task == "csi":
        path = prepare_multi_csi(args)
    elif args.multi_waveform:
        if not args.image:
            raise ValueError(
                "multi-waveform prepare requires --image unless --dummy is used"
            )
        path = prepare_multi_semantic(args)
    elif args.dummy:
        path = create_dummy_usrp_bundle(
            args.output,
            preset=args.preset,
            model_snr_db=args.model_snr_db,
            scs_khz=args.scs_khz,
            payload_symbols=args.payload_symbols,
            seed=args.seed,
        )
    else:
        if args.task in {"csi", "combined"}:
            raise ValueError(f"{args.task} OTA prepare requires --multi-waveform")
        if not args.image:
            raise ValueError("prepare requires --image unless --dummy is used")
        path = prepare_semantic(args)
    bundle = load_any_usrp_bundle(path)
    if isinstance(bundle, MULTI_BUNDLE_TYPES):
        print(
            f"bundle={path} id={bundle.bundle_id} ports={bundle.ports} "
            f"waveforms={','.join(bundle.waveform_names)} "
            f"schedule={len(bundle.schedule_waveform_ids)} "
            f"packet={bundle.packet_samples} capture={bundle.capture_samples}"
        )
    else:
        print(
            f"bundle={path} id={bundle.bundle_id} "
            f"ports={bundle.tx_samples.shape[0]} "
            f"frame={bundle.frame_samples} capture={bundle.capture_samples}"
        )


def _ids(header: dict) -> list[int]:
    start = int(header.get("measurement_id", 0))
    count = int(header.get("count", 1))
    if not 1 <= count <= 256:
        raise ValueError("measurement count must be in [1, 256]")
    return list(range(start, start + count))


def handle_request(header, payload, engine):
    operation = str(header.get("operation", ""))
    requested_bundle = str(header.get("bundle_id", ""))
    if requested_bundle and requested_bundle != engine.bundle.bundle_id:
        raise ValueError(
            f"bundle mismatch: client={requested_bundle}, "
            f"server={engine.bundle.bundle_id}"
        )
    if operation == "health":
        response = {
            "ok": True,
            "bundle_id": engine.bundle.bundle_id,
            "frame_samples": engine.bundle.frame_samples,
            "capture_samples": engine.bundle.capture_samples,
        }
        if isinstance(engine.bundle, MULTI_BUNDLE_TYPES):
            response["waveforms"] = list(engine.bundle.waveform_names)
            response["schedule_length"] = len(
                engine.bundle.schedule_waveform_ids
            )
            response["task_kind"] = engine.bundle.task_kind
            response["task_kinds"] = list(engine.bundle.task_kinds)
        return response
    if operation == "measure":
        shape = tuple(int(value) for value in header["shape"])
        if len(shape) != 3:
            raise ValueError("measure payload shape must be [batch,ports,time]")
        expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.complex64).itemsize
        if len(payload) != expected:
            raise ValueError(
                f"capture byte length mismatch: {len(payload)} != {expected}"
            )
        captures = np.frombuffer(payload, np.complex64).reshape(shape).copy()
        kwargs = {"backend": str(header.get("backend", "usrp"))}
        if isinstance(engine, MultiWaveformMeasurementEngine):
            kwargs["decode_semantic"] = bool(
                header.get("decode_task", header.get("decode_semantic", True))
            )
        values = engine.measure_captures(captures, _ids(header), **kwargs)
        return {"ok": True, "measurements": values}
    if operation == "simulate":
        if isinstance(engine, MultiWaveformMeasurementEngine):
            raise ValueError(
                "multi-waveform sessions use raw dummy/USRP captures, not simulate"
            )
        snr_db = float(header.get("snr_db", 20.0))
        values = engine.measure_simulation(
            SimulationTransport(AWGNChannel(snr_db)),
            _ids(header),
            snr_db=snr_db,
        )
        return {"ok": True, "measurements": values}
    raise ValueError(f"unknown USRP RPC operation: {operation!r}")


def serve(args) -> None:
    bundle = load_any_usrp_bundle(args.bundle)
    device = args.device
    if str(device).lower() == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "numpy"
        except ImportError:
            device = "numpy"
    decode_task = bool(
        args.decode_task
        if args.decode_task is not None
        else isinstance(bundle, MULTI_BUNDLE_TYPES)
        and bundle.has_task_target
    )
    task_model = None
    if decode_task:
        if not isinstance(bundle, MULTI_BUNDLE_TYPES):
            raise ValueError("OTA task decoding currently requires a multi-waveform bundle")
        if not bundle.has_task_target:
            raise ValueError("bundle does not contain a task target")
        task_device = args.task_device or args.semantic_device
        if str(task_device).lower() == "auto":
            try:
                import torch

                task_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                task_device = "cpu"
        if isinstance(bundle, CombinedTaskMultiWaveformBundle):
            image_model = SemanticImageCodec(
                bundle.waveforms[0].model_snr_db,
                checkpoint_root=ROOT / "logs",
            )
            checkpoint = args.csi_checkpoint
            if checkpoint is None:
                checkpoint = bundle.model_checkpoint or DEFAULT_CSI_CHECKPOINT
            checkpoint = resolve_repo_path(checkpoint)
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"CSI checkpoint not found: {checkpoint}; pass --csi-checkpoint"
                )
            csi_model = _build_csi_codec(
                checkpoint, bundle.decoder_metadata_for_task(1)
            )
            image_model.load(task_device)
            csi_model.load(task_device)
            task_models = {
                TASK_IMAGE_RECONSTRUCTION: image_model,
                TASK_CSI_COMPRESSION: csi_model,
            }
        elif bundle.task_kind == TASK_IMAGE_RECONSTRUCTION:
            task_model = SemanticImageCodec(
                bundle.waveforms[0].model_snr_db,
                checkpoint_root=ROOT / "logs",
            )
            task_model.load(task_device)
            task_models = None
        elif bundle.task_kind == TASK_CSI_COMPRESSION:
            checkpoint = args.csi_checkpoint
            if checkpoint is None:
                checkpoint = bundle.model_checkpoint or DEFAULT_CSI_CHECKPOINT
            checkpoint = resolve_repo_path(checkpoint)
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"CSI checkpoint not found: {checkpoint}; pass --csi-checkpoint"
                )
            task_model = _build_csi_codec(checkpoint, bundle.decoder_metadata)
            task_model.load(task_device)
            task_models = None
        else:
            raise ValueError(f"unsupported OTA task: {bundle.task_kind!r}")
    else:
        task_models = None
    engine_type = (
        MultiWaveformMeasurementEngine
        if isinstance(bundle, MULTI_BUNDLE_TYPES)
        else MeasurementEngine
    )
    engine = engine_type(
        bundle,
        equalizer=args.equalizer,
        device=device,
        remove_dc=not args.keep_dc,
        **(
            ({"task_models": task_models} if task_models is not None else {"task_model": task_model})
            if isinstance(bundle, MULTI_BUNDLE_TYPES)
            else {}
        ),
    )
    completed = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.host, args.port))
        listener.listen(args.backlog)
        actual_host, actual_port = listener.getsockname()[:2]
        print(
            f"listening={actual_host}:{actual_port} bundle={bundle.bundle_id} "
            f"equalizer={args.equalizer} device={device} "
            f"task={bundle.task_kind if isinstance(bundle, MULTI_BUNDLE_TYPES) else 'none'} "
            f"task_decode={decode_task} "
            f"waveforms={','.join(bundle.waveform_names) if isinstance(bundle, MULTI_BUNDLE_TYPES) else bundle.waveform.name}",
            flush=True,
        )
        while args.max_requests <= 0 or completed < args.max_requests:
            connection, address = listener.accept()
            print(f"client={address[0]}:{address[1]}", flush=True)
            with connection:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while args.max_requests <= 0 or completed < args.max_requests:
                    try:
                        header, payload = recv_packet(connection)
                    except EOFError:
                        break
                    try:
                        response = handle_request(header, payload, engine)
                    except Exception as exc:
                        response = {
                            "ok": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    send_packet(connection, response)
                    if str(header.get("operation")) in {"measure", "simulate"}:
                        completed += 1
            print("client_disconnected", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="create tx_bundle.npz")
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--dummy", action="store_true")
    prepare_parser.add_argument(
        "--multi-waveform",
        action="store_true",
        help=f"build the fixed OTA set: {', '.join(MULTI_WAVEFORMS)}",
    )
    prepare_parser.add_argument("--image")
    prepare_parser.add_argument(
        "--task", choices=("image", "csi", "combined"), default="image"
    )
    prepare_parser.add_argument(
        "--csi-dataset", type=Path, default=DEFAULT_CSI_DATASET
    )
    prepare_parser.add_argument("--csi-index", type=int, default=0)
    prepare_parser.add_argument(
        "--csi-sources-per-packet",
        type=int,
        default=9,
        help="distinct CSI sources concatenated before waveform processing",
    )
    prepare_parser.add_argument(
        "--csi-target-source-index",
        type=int,
        default=None,
        help="packet slot decoded for NMSE; packed NPZ defaults to its stored target",
    )
    prepare_parser.add_argument(
        "--csi-checkpoint",
        type=Path,
        default=None,
        help="default: AnalogDeepCMC for packed CSI; legacy CsiNet+ otherwise",
    )
    prepare_parser.add_argument("--preset", default="raw")
    prepare_parser.add_argument("--model-snr-db", type=int, default=10)
    prepare_parser.add_argument("--scs-khz", type=int, default=15)
    prepare_parser.add_argument("--payload-symbols", type=int, default=16384)
    prepare_parser.add_argument("--seed", type=int, default=1234)
    prepare_parser.add_argument("--schedule-cycles", type=int, default=1000)
    prepare_parser.add_argument("--schedule-seed", type=int, default=2026)
    prepare_parser.add_argument("--session-id", type=int, default=0)
    prepare_parser.add_argument("--device", default=None)
    prepare_parser.add_argument("--carrier-frequency-hz", type=float, default=2.2e9)
    prepare_parser.add_argument("--guard-samples", type=int)
    prepare_parser.add_argument("--digital-scale", type=float, default=1.0)
    prepare_parser.add_argument(
        "--dac-headroom",
        type=float,
        default=0.9,
        help="compact combined bundle peak target for each I/Q component",
    )
    prepare_parser.set_defaults(function=prepare)

    serve_parser = subparsers.add_parser("serve", help="serve ESNR measurements")
    serve_parser.add_argument("--bundle", type=Path, required=True)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8081)
    serve_parser.add_argument("--backlog", type=int, default=4)
    serve_parser.add_argument("--equalizer", choices=("ZF", "MMSE"), default="ZF")
    serve_parser.add_argument("--device", default="auto")
    serve_parser.add_argument("--keep-dc", action="store_true")
    serve_parser.add_argument(
        "--decode-task",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="default: enabled when a multi-waveform bundle contains a task target",
    )
    serve_parser.add_argument(
        "--decode-semantic",
        dest="decode_task",
        action="store_true",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    serve_parser.add_argument(
        "--no-decode-semantic",
        dest="decode_task",
        action="store_false",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    serve_parser.add_argument("--task-device", default=None)
    serve_parser.add_argument("--semantic-device", default="auto")
    serve_parser.add_argument("--csi-checkpoint", type=Path, default=None)
    serve_parser.add_argument("--max-requests", type=int, default=0)
    serve_parser.set_defaults(function=serve)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
