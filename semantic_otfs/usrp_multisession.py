"""Five-waveform OTA session with a common LDPC control header."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np

from semantic_otfs.metrics import compute_esnr, compute_nmse, compute_psnr, compute_ssim
from semantic_otfs.receiver import Receiver
from semantic_otfs.synchronization import compensate_frequency, correlate
from semantic_otfs.types import (
    EncodedPayload,
    ReceivedFrame,
    RecoveredSymbols,
    TrialContext,
    TxFrame,
)
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.waveforms.framing import POWER, synchronization_sequence
from semantic_otfs.waveforms.numerology import FrameLayout, OFDMNumerology


MULTI_BUNDLE_SCHEMA_VERSION = 2
COMBINED_BUNDLE_SCHEMA_VERSION = 3
COMPACT_OTA_FRAME_REPETITIONS = 1
COMPACT_OTA_DAC_HEADROOM = 0.9
MULTI_WAVEFORMS = (
    "raw",
    "DUP",
    "DFT-S-OFDM",
    "U",
    "Tx-WOLA OFDM",
)

HEADER_K = 32
HEADER_N = 160
HEADER_M = 4
HEADER_SYMBOLS = HEADER_N // 2
HEADER_MAGIC = 0xA
HEADER_VERSION = 1
HEADER_SEQUENCE_BITS = 13
HEADER_SESSION_BITS = 2
CONTROL_SYMBOLS = 3
TASK_NONE = "none"
TASK_IMAGE_RECONSTRUCTION = "image_reconstruction"
TASK_CSI_COMPRESSION = "csi_compression"


def compact_ota_layout(scs_khz: int = 15) -> FrameLayout:
    """Return the 10 ms OTA-only layout; simulation defaults stay unchanged."""

    return FrameLayout(
        numerology=OFDMNumerology(scs_khz=int(scs_khz)),
        frame_repetitions=COMPACT_OTA_FRAME_REPETITIONS,
        reserve_last_slot=False,
        secondary_sync=False,
    )


def _component_peak(values: np.ndarray) -> float:
    samples = np.asarray(values)
    return float(max(np.max(np.abs(samples.real)), np.max(np.abs(samples.imag))))


def _apply_common_ota_scale(
    task_frames: tuple[tuple[TxFrame, ...], ...],
    control_samples: np.ndarray,
    control_reference: np.ndarray,
    headroom: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Use one peak-safe scalar for every task, waveform, pilot, and header."""

    headroom = float(headroom)
    if not 0.0 < headroom < 1.0:
        raise ValueError("DAC headroom must be in (0, 1)")
    peak = _component_peak(control_samples)
    for frames in task_frames:
        for frame in frames:
            peak = max(peak, _component_peak(frame.samples))
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("OTA samples have no finite nonzero peak")
    scale = headroom / peak
    for frames in task_frames:
        for frame in frames:
            frame.samples = (np.asarray(frame.samples, np.complex64) * scale).astype(
                np.complex64
            )
    return (
        (np.asarray(control_samples, np.complex64) * scale).astype(np.complex64),
        (np.asarray(control_reference, np.complex64) * scale).astype(np.complex64),
        float(scale),
    )


def _bundle_power_audit(
    waveforms: tuple[FramedMIMOWaveform, ...],
    task_frames: tuple[tuple[TxFrame, ...], ...],
) -> dict[str, np.ndarray]:
    shape = (len(task_frames), len(waveforms))
    occupancy = np.empty(shape, np.float32)
    nonzero_fraction = np.empty(shape, np.float32)
    data_power = np.empty(shape, np.float32)
    pilot_power = np.empty(shape, np.float32)
    time_rms = np.empty(shape, np.float32)
    component_peak = np.empty(shape, np.float32)
    papr_db = np.empty(shape, np.float32)
    for task_id, frames in enumerate(task_frames):
        for waveform_id, (waveform, frame) in enumerate(zip(waveforms, frames, strict=True)):
            grid = np.asarray(frame.resource_grid, np.complex64)
            data = grid[waveform.data_mask]
            pilot_mask = np.abs(waveform.resource_grid) > 0.0
            pilots = grid[pilot_mask]
            samples = np.asarray(frame.samples, np.complex64)
            mean_power = float(np.mean(np.abs(samples) ** 2))
            peak_power = float(np.max(np.abs(samples) ** 2))
            occupancy[task_id, waveform_id] = np.mean(
                waveform.data_mask | pilot_mask
            )
            nonzero_fraction[task_id, waveform_id] = np.mean(
                np.abs(grid) > 1e-12
            )
            data_power[task_id, waveform_id] = np.mean(np.abs(data) ** 2)
            pilot_power[task_id, waveform_id] = np.mean(np.abs(pilots) ** 2)
            time_rms[task_id, waveform_id] = np.sqrt(mean_power)
            component_peak[task_id, waveform_id] = _component_peak(samples)
            papr_db[task_id, waveform_id] = 10.0 * np.log10(
                max(peak_power, 1e-20) / max(mean_power, 1e-20)
            )
    return {
        "resource_occupancy": occupancy,
        "resource_nonzero_fraction": nonzero_fraction,
        "payload_re_power": data_power,
        "pilot_re_power": pilot_power,
        "payload_time_rms": time_rms,
        "payload_component_peak": component_peak,
        "payload_papr_db": papr_db,
    }


def _scalar(values, name: str):
    value = values[name]
    if np.asarray(value).size != 1:
        raise ValueError(f"bundle field {name!r} must be scalar")
    return np.asarray(value).reshape(()).item()


def _crc8(data: bytes) -> int:
    value = 0
    for byte in data:
        value ^= int(byte)
        for _ in range(8):
            value = ((value << 1) ^ 0x07) & 0xFF if value & 0x80 else (value << 1) & 0xFF
    return value


def encode_header_bits(waveform_id: int, sequence_id: int, session_id: int = 0) -> np.ndarray:
    """Pack a versioned 24-bit control word and CRC-8 into 32 bits."""

    waveform_id = int(waveform_id)
    sequence_id = int(sequence_id)
    session_id = int(session_id)
    if not 0 <= waveform_id < len(MULTI_WAVEFORMS):
        raise ValueError("waveform ID is outside the configured session")
    if not 0 <= sequence_id < (1 << HEADER_SEQUENCE_BITS):
        raise ValueError("sequence ID exceeds the 13-bit header field")
    if not 0 <= session_id < (1 << HEADER_SESSION_BITS):
        raise ValueError("session ID exceeds the 2-bit header field")
    word = (
        (HEADER_MAGIC << 20)
        | (HEADER_VERSION << 18)
        | (waveform_id << 15)
        | (sequence_id << 2)
        | session_id
    )
    payload = word.to_bytes(3, "big")
    return np.unpackbits(
        np.frombuffer(payload + bytes([_crc8(payload)]), dtype=np.uint8)
    ).astype(np.uint8)


def decode_header_bits(bits: np.ndarray) -> dict:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if values.size != HEADER_K:
        raise ValueError(f"header must contain {HEADER_K} bits")
    raw = np.packbits(values).tobytes()
    if _crc8(raw[:3]) != raw[3]:
        raise ValueError("header CRC mismatch")
    word = int.from_bytes(raw[:3], "big")
    magic = (word >> 20) & 0xF
    version = (word >> 18) & 0x3
    waveform_id = (word >> 15) & 0x7
    sequence_id = (word >> 2) & ((1 << HEADER_SEQUENCE_BITS) - 1)
    session_id = word & ((1 << HEADER_SESSION_BITS) - 1)
    if magic != HEADER_MAGIC or version != HEADER_VERSION:
        raise ValueError("header magic/version mismatch")
    if waveform_id >= len(MULTI_WAVEFORMS):
        raise ValueError("decoded waveform ID is unsupported")
    return {
        "waveform_id": waveform_id,
        "waveform": MULTI_WAVEFORMS[waveform_id],
        "sequence_id": sequence_id,
        "session_id": session_id,
    }


def balanced_schedule(cycles: int, seed: int) -> np.ndarray:
    cycles = int(cycles)
    if cycles <= 0 or cycles * len(MULTI_WAVEFORMS) >= (1 << HEADER_SEQUENCE_BITS):
        raise ValueError("schedule cycles must produce between 1 and 8191 packets")
    rng = np.random.default_rng(int(seed))
    return np.concatenate(
        [rng.permutation(len(MULTI_WAVEFORMS)) for _ in range(cycles)]
    ).astype(np.int8)


def balanced_task_waveform_schedule(
    cycles: int, seed: int, task_count: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Randomize complete task×waveform blocks while preserving exact balance."""

    cycles = int(cycles)
    task_count = int(task_count)
    combinations = task_count * len(MULTI_WAVEFORMS)
    if cycles <= 0 or task_count <= 0 or task_count > 2:
        raise ValueError("combined schedule requires one or two tasks and positive cycles")
    rng = np.random.default_rng(int(seed))
    pairs = np.concatenate(
        [rng.permutation(combinations) for _ in range(cycles)]
    ).astype(np.int16)
    return (
        (pairs // len(MULTI_WAVEFORMS)).astype(np.int8),
        (pairs % len(MULTI_WAVEFORMS)).astype(np.int8),
    )


class OTAHeaderCodec:
    """The legacy rate-1/5 LDPC idea with a larger CRC-protected header."""

    def __init__(self, device: str = "cpu"):
        # Keep the Sionna/TensorFlow dependency out of the legacy single-
        # waveform server path. Multi-waveform prepare/serve initializes it.
        from semantic_otfs.baselines.bpg_ldpc import LDPCTransmitter

        self.ldpc = LDPCTransmitter(
            HEADER_K,
            HEADER_N,
            HEADER_M,
            esno_db=20.0,
            channel="AWGN",
            device=device,
        )

    def encode(self, bits: np.ndarray) -> np.ndarray:
        values = np.asarray(bits, dtype=np.uint8)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != HEADER_K:
            raise ValueError(f"header bits must have shape [batch,{HEADER_K}]")
        encoded = np.asarray(self.ldpc.encode(values.reshape(-1)))
        return encoded.astype(np.complex64).reshape(values.shape[0], HEADER_SYMBOLS)

    def decode(self, symbols: np.ndarray, noise_variance: float) -> np.ndarray:
        values = np.asarray(symbols, dtype=np.complex64)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != HEADER_SYMBOLS:
            raise ValueError(
                f"header symbols must have shape [batch,{HEADER_SYMBOLS}]"
            )
        decoded = np.asarray(
            self.ldpc.decode(
                values,
                values.shape[0] * HEADER_K,
                noise_variance=max(float(noise_variance), 1e-7),
            )
        )
        return decoded.astype(np.uint8).reshape(values.shape[0], HEADER_K)


def _map_subcarriers(values: np.ndarray, fft_size: int) -> np.ndarray:
    output = np.zeros((*values.shape[:-1], fft_size), dtype=np.complex64)
    half = values.shape[-1] // 2
    output[..., 1 : half + 1] = values[..., half:]
    output[..., -half:] = values[..., :half]
    return output


def _extract_subcarriers(values: np.ndarray, subcarriers: int) -> np.ndarray:
    half = subcarriers // 2
    output = np.empty((*values.shape[:-1], subcarriers), dtype=np.complex64)
    output[..., half:] = values[..., 1 : half + 1]
    output[..., :half] = values[..., -half:]
    return output


def control_preamble(subcarriers: int = 72) -> np.ndarray:
    return synchronization_sequence(int(subcarriers), seed=91_337)


def build_control_samples(
    header_symbols: np.ndarray,
    *,
    ports: int = 2,
    fft_size: int = 128,
    subcarriers: int = 72,
    cp_len: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build common SISO control packets on Tx port zero."""

    headers = np.asarray(header_symbols, dtype=np.complex64)
    if headers.ndim != 2 or headers.shape[1] != HEADER_SYMBOLS:
        raise ValueError("encoded header has an unexpected shape")
    frequency = np.zeros(
        (headers.shape[0], CONTROL_SYMBOLS, subcarriers), dtype=np.complex64
    )
    frequency[:, 0] = control_preamble(subcarriers)
    frequency[:, 1, :] = headers[:, :subcarriers]
    frequency[:, 2, : HEADER_SYMBOLS - subcarriers] = headers[:, subcarriers:]
    time_values = np.fft.ifft(
        _map_subcarriers(frequency, fft_size), axis=-1, norm="ortho"
    ).astype(np.complex64)
    with_cp = np.concatenate([time_values[..., -cp_len:], time_values], axis=-1)
    with_cp *= np.sqrt(POWER)
    serialized = with_cp.reshape(headers.shape[0], -1).astype(np.complex64)
    output = np.zeros(
        (headers.shape[0], ports, serialized.shape[1]), dtype=np.complex64
    )
    output[:, 0] = serialized
    return output, serialized[0, : fft_size + cp_len].copy()


@dataclass(frozen=True)
class MultiWaveformBundle:
    bundle_id: str
    waveforms: tuple[FramedMIMOWaveform, ...]
    tx_frames: tuple[TxFrame, ...]
    context: TrialContext
    encoded_symbols: np.ndarray
    latent_shape: tuple[int, ...]
    task_kind: str
    source_image_u8: np.ndarray | None
    source_csi: np.ndarray | None
    decoder_metadata: dict
    model_checkpoint: str | None
    control_samples: np.ndarray
    control_reference: np.ndarray
    schedule_waveform_ids: np.ndarray
    carrier_frequency_hz: float
    guard_samples: int
    digital_scale: float

    @property
    def has_task_target(self) -> bool:
        return self.source_image_u8 is not None or self.source_csi is not None

    @property
    def task_count(self) -> int:
        return 1

    @property
    def task_kinds(self) -> tuple[str, ...]:
        kind = self.task_kind
        if kind == TASK_NONE and self.source_image_u8 is not None:
            kind = TASK_IMAGE_RECONSTRUCTION
        elif kind == TASK_NONE and self.source_csi is not None:
            kind = TASK_CSI_COMPRESSION
        return (kind,)

    def context_for_task(self, task_id: int) -> TrialContext:
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        return self.context

    def frame_for_task(self, task_id: int, waveform_id: int) -> TxFrame:
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        return self.tx_frames[int(waveform_id)]

    def encoded_for_task(self, task_id: int) -> np.ndarray:
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        return self.encoded_symbols

    def decoder_metadata_for_task(self, task_id: int) -> dict:
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        return self.decoder_metadata

    def target_for_task(self, task_id: int):
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        target = (
            self.source_image_u8
            if self.task_kinds[0] == TASK_IMAGE_RECONSTRUCTION
            else self.source_csi
        )
        if (
            self.task_kinds[0] == TASK_CSI_COMPRESSION
            and target is not None
            and int(self.decoder_metadata.get("packed_sources", 1)) > 1
        ):
            target = target[int(self.decoder_metadata["target_source_index"])]
        return target

    def targets_for_task(self, task_id: int):
        """Return every packed CSI target while preserving legacy single-target access."""
        if int(task_id) != 0:
            raise IndexError("single-task bundle only has task 0")
        if self.task_kinds[0] == TASK_CSI_COMPRESSION:
            return self.source_csi
        return self.source_image_u8

    def decode_task_field(self, session_field: int) -> tuple[int, int]:
        return 0, int(session_field)

    @property
    def waveform_names(self) -> tuple[str, ...]:
        return tuple(value.name for value in self.waveforms)

    @property
    def payload_tx_samples(self) -> np.ndarray:
        return np.stack(
            [np.asarray(frame.samples, dtype=np.complex64).T for frame in self.tx_frames]
        )

    @property
    def ports(self) -> int:
        return int(self.payload_tx_samples.shape[1])

    @property
    def frame_samples(self) -> int:
        return int(self.payload_tx_samples.shape[2])

    @property
    def control_length(self) -> int:
        return int(self.control_samples.shape[2])

    @property
    def packet_samples(self) -> int:
        return self.control_length + self.frame_samples

    @property
    def tx_period_samples(self) -> int:
        return self.guard_samples + self.packet_samples

    @property
    def capture_samples(self) -> int:
        return self.tx_period_samples + self.packet_samples + max(
            256, self.guard_samples // 4
        )


@dataclass(frozen=True)
class CombinedTaskMultiWaveformBundle:
    """One OTA stream alternating image and CSI payloads across five waveforms."""

    bundle_id: str
    waveforms: tuple[FramedMIMOWaveform, ...]
    task_kinds: tuple[str, ...]
    task_tx_frames: tuple[tuple[TxFrame, ...], ...]
    contexts: tuple[TrialContext, ...]
    encoded_symbols_by_task: tuple[np.ndarray, ...]
    repetitions_by_task: tuple[int, ...]
    decoder_metadata_by_task: tuple[dict, ...]
    source_image_u8: np.ndarray
    source_csi: np.ndarray
    model_checkpoint: str | None
    control_samples: np.ndarray
    control_reference: np.ndarray
    schedule_task_ids: np.ndarray
    schedule_waveform_ids: np.ndarray
    carrier_frequency_hz: float
    guard_samples: int
    digital_scale: float

    @property
    def task_count(self) -> int:
        return len(self.task_kinds)

    @property
    def task_kind(self) -> str:
        return "combined"

    @property
    def has_task_target(self) -> bool:
        return True

    @property
    def waveform_names(self) -> tuple[str, ...]:
        return tuple(value.name for value in self.waveforms)

    @property
    def payload_tx_samples(self) -> np.ndarray:
        return np.stack(
            [
                np.stack(
                    [np.asarray(frame.samples, np.complex64).T for frame in frames]
                )
                for frames in self.task_tx_frames
            ]
        )

    @property
    def ports(self) -> int:
        return int(self.payload_tx_samples.shape[2])

    @property
    def frame_samples(self) -> int:
        return int(self.payload_tx_samples.shape[3])

    @property
    def control_length(self) -> int:
        return int(self.control_samples.shape[2])

    @property
    def packet_samples(self) -> int:
        return self.control_length + self.frame_samples

    @property
    def tx_period_samples(self) -> int:
        return self.guard_samples + self.packet_samples

    @property
    def capture_samples(self) -> int:
        return self.tx_period_samples + self.packet_samples + max(
            256, self.guard_samples // 4
        )

    def context_for_task(self, task_id: int) -> TrialContext:
        return self.contexts[int(task_id)]

    def frame_for_task(self, task_id: int, waveform_id: int) -> TxFrame:
        return self.task_tx_frames[int(task_id)][int(waveform_id)]

    def encoded_for_task(self, task_id: int) -> np.ndarray:
        index = int(task_id)
        return np.tile(
            self.encoded_symbols_by_task[index], self.repetitions_by_task[index]
        ).astype(np.complex64)

    def repetitions_for_task(self, task_id: int) -> int:
        return int(self.repetitions_by_task[int(task_id)])

    def decoder_metadata_for_task(self, task_id: int) -> dict:
        return self.decoder_metadata_by_task[int(task_id)]

    def target_for_task(self, task_id: int):
        kind = self.task_kinds[int(task_id)]
        target = (
            self.source_image_u8
            if kind == TASK_IMAGE_RECONSTRUCTION
            else self.source_csi
        )
        metadata = self.decoder_metadata_for_task(task_id)
        if (
            kind == TASK_CSI_COMPRESSION
            and int(metadata.get("packed_sources", 1)) > 1
        ):
            target = target[int(metadata["target_source_index"])]
        return target

    def targets_for_task(self, task_id: int):
        """Return every packed CSI target while preserving legacy single-target access."""
        kind = self.task_kinds[int(task_id)]
        return self.source_csi if kind == TASK_CSI_COMPRESSION else self.source_image_u8

    def decode_task_field(self, session_field: int) -> tuple[int, int]:
        value = int(session_field)
        return value & 1, value >> 1


def _multi_digest(
    payload_samples, control_samples, schedule, task_schedule=None
) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(payload_samples).view(np.uint8))
    digest.update(np.ascontiguousarray(control_samples).view(np.uint8))
    digest.update(np.ascontiguousarray(schedule).view(np.uint8))
    if task_schedule is not None:
        digest.update(np.ascontiguousarray(task_schedule).view(np.uint8))
    digest.update("|".join(MULTI_WAVEFORMS).encode("utf-8"))
    return digest.hexdigest()[:20]


def save_multi_usrp_bundle(
    path: str | Path,
    encoded: EncodedPayload,
    context: TrialContext,
    *,
    model_snr_db: int = 10,
    scs_khz: int = 15,
    schedule_cycles: int = 1000,
    schedule_seed: int = 2026,
    session_id: int = 0,
    carrier_frequency_hz: float = 2.2e9,
    guard_samples: int | None = None,
    digital_scale: float = 0.1,
    source_image_u8: np.ndarray | None = None,
    source_csi: np.ndarray | None = None,
    task_kind: str | None = None,
    model_checkpoint: str | Path | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    waveforms = tuple(
        FramedMIMOWaveform(name, model_snr_db, scs_khz)
        for name in MULTI_WAVEFORMS
    )
    frames = tuple(waveform.transmit(encoded, context) for waveform in waveforms)
    payload_samples = np.stack(
        [np.asarray(frame.samples, dtype=np.complex64).T for frame in frames]
    )
    schedule = balanced_schedule(schedule_cycles, schedule_seed)
    bits = np.stack(
        [
            encode_header_bits(waveform_id, sequence_id, session_id)
            for sequence_id, waveform_id in enumerate(schedule)
        ]
    )
    header_symbols = OTAHeaderCodec(device="cpu").encode(bits)
    n = waveforms[0].layout.numerology
    control_samples, control_reference = build_control_samples(
        header_symbols,
        ports=waveforms[0].layout.ports,
        fft_size=n.fft_size,
        subcarriers=n.subcarriers,
        cp_len=n.normal_cp_len,
    )
    if guard_samples is None:
        guard_samples = int(round(0.002 * frames[0].sample_rate_hz))
    guard_samples = int(guard_samples)
    if guard_samples < 0:
        raise ValueError("guard_samples must be non-negative")
    digital_scale = float(digital_scale)
    if not 0.0 < digital_scale <= 1.0:
        raise ValueError("digital_scale must be in (0, 1]")
    bundle_id = _multi_digest(payload_samples, control_samples, schedule)
    source = (
        np.empty((0,), dtype=np.uint8)
        if source_image_u8 is None
        else np.asarray(source_image_u8, dtype=np.uint8)
    )
    csi_source = (
        np.empty((0,), dtype=np.complex64)
        if source_csi is None
        else np.asarray(source_csi, dtype=np.complex64)
    )
    if source.size and csi_source.size:
        raise ValueError("a bundle cannot contain both image and CSI targets")
    if task_kind is None:
        task_kind = (
            TASK_IMAGE_RECONSTRUCTION
            if source.size
            else TASK_CSI_COMPRESSION
            if csi_source.size
            else TASK_NONE
        )
    task_kind = str(task_kind)
    if task_kind not in {
        TASK_NONE,
        TASK_IMAGE_RECONSTRUCTION,
        TASK_CSI_COMPRESSION,
    }:
        raise ValueError(f"unsupported OTA task kind: {task_kind!r}")
    if task_kind == TASK_IMAGE_RECONSTRUCTION and not source.size:
        raise ValueError("image reconstruction bundle requires source_image_u8")
    if task_kind == TASK_CSI_COMPRESSION and not csi_source.size:
        raise ValueError("CSI compression bundle requires source_csi")
    encoded_metadata = dict(encoded.metadata)
    csi_shape = encoded_metadata.get(
        "csi_shape", list(csi_source.shape) if csi_source.size else []
    )
    packed_sources = int(encoded_metadata.get("packed_sources", 1))
    target_source_index = int(encoded_metadata.get("target_source_index", 0))
    feedback_symbols_per_source = int(
        encoded_metadata.get(
            "feedback_symbols_per_source", np.asarray(encoded.symbols).size
        )
    )
    source_metadata = list(encoded_metadata.get("source_metadata", []))
    if packed_sources > 1:
        if len(source_metadata) != packed_sources:
            raise ValueError("packed CSI metadata is incomplete")
        packed_csi_rms = np.asarray(
            [float(value["csi_rms"]) for value in source_metadata], np.float32
        )
        if not 0 <= target_source_index < packed_sources:
            raise ValueError("packed CSI target source index is invalid")
        csi_rms = float(packed_csi_rms[target_source_index])
    else:
        packed_csi_rms = np.asarray(
            [float(encoded_metadata.get("csi_rms", np.nan))], np.float32
        )
        csi_rms = float(packed_csi_rms[0])
    decoder_snr_db = float(encoded_metadata.get("decoder_snr_db", model_snr_db))
    feedback_symbols = int(
        encoded_metadata.get("feedback_symbols", np.asarray(encoded.symbols).size)
    )
    if task_kind == TASK_CSI_COMPRESSION:
        if tuple(int(value) for value in csi_shape) != csi_source.shape:
            raise ValueError("CSI decoder shape does not match source_csi")
        if (
            packed_sources != (int(csi_source.shape[0]) if packed_sources > 1 else 1)
            or np.any(~np.isfinite(packed_csi_rms))
            or np.any(packed_csi_rms <= 0.0)
        ):
            raise ValueError("CSI decoder RMS/source metadata is invalid")
        if feedback_symbols != np.asarray(encoded.symbols).size:
            raise ValueError("CSI feedback_symbols does not match encoded payload")
        if feedback_symbols != packed_sources * feedback_symbols_per_source:
            raise ValueError("packed CSI feedback dimensions are inconsistent")
    checkpoint_value = "" if model_checkpoint is None else str(model_checkpoint)
    packet_samples = control_samples.shape[2] + payload_samples.shape[2]
    period_samples = guard_samples + packet_samples
    capture_samples = period_samples + packet_samples + max(256, guard_samples // 4)
    metadata = [frame.metadata for frame in frames]

    np.savez_compressed(
        path,
        schema_version=np.asarray(MULTI_BUNDLE_SCHEMA_VERSION, np.int32),
        bundle_kind=np.asarray("multi_waveform"),
        bundle_id=np.asarray(bundle_id),
        waveform_names=np.asarray(MULTI_WAVEFORMS),
        payload_tx_samples=payload_samples,
        resource_grids=np.stack([frame.resource_grid for frame in frames]).astype(
            np.complex64
        ),
        control_samples=control_samples,
        control_reference=control_reference,
        schedule_waveform_ids=schedule,
        encoded_symbols=np.asarray(encoded.symbols, np.complex64).reshape(-1),
        task_kind=np.asarray(task_kind),
        source_image_u8=source,
        source_csi=csi_source,
        csi_shape=np.asarray(csi_shape, np.int64),
        csi_rms=np.asarray(csi_rms, np.float32),
        packed_sources=np.asarray(packed_sources, np.int64),
        packed_csi_rms=packed_csi_rms,
        feedback_symbols_per_source=np.asarray(
            feedback_symbols_per_source, np.int64
        ),
        target_source_index=np.asarray(target_source_index, np.int64),
        decoder_snr_db=np.asarray(decoder_snr_db, np.float32),
        feedback_symbols=np.asarray(feedback_symbols, np.int64),
        model_checkpoint=np.asarray(checkpoint_value),
        sample_rate_hz=np.asarray(frames[0].sample_rate_hz, np.float64),
        carrier_frequency_hz=np.asarray(carrier_frequency_hz, np.float64),
        guard_samples=np.asarray(guard_samples, np.int64),
        frame_samples=np.asarray(payload_samples.shape[2], np.int64),
        control_samples_per_packet=np.asarray(control_samples.shape[2], np.int64),
        packet_samples=np.asarray(packet_samples, np.int64),
        tx_period_samples=np.asarray(period_samples, np.int64),
        capture_samples=np.asarray(capture_samples, np.int64),
        digital_scale=np.asarray(digital_scale, np.float32),
        model_snr_db=np.asarray(model_snr_db, np.int32),
        scs_khz=np.asarray(scs_khz, np.int32),
        header_k=np.asarray(HEADER_K, np.int32),
        header_n=np.asarray(HEADER_N, np.int32),
        header_m=np.asarray(HEADER_M, np.int32),
        payload_sizes=np.asarray([value["payload_size"] for value in metadata], np.int64),
        paddings=np.asarray([value["padding"] for value in metadata], np.int64),
        payload_scales=np.asarray([value["payload_scale"] for value in metadata], np.float64),
        permutations=np.stack([value["permutation"] for value in metadata]).astype(np.int32),
        square_sides=np.asarray(
            [-1 if value["square_side"] is None else value["square_side"] for value in metadata],
            np.int64,
        ),
        transformed_sizes=np.asarray([value["transformed_size"] for value in metadata], np.int64),
        latent_shape=np.asarray(
            encoded.metadata.get("latent_shape", [np.asarray(encoded.symbols).size]),
            np.int64,
        ),
        trial_id=np.asarray(context.trial_id, np.int64),
        sample_id=np.asarray(context.sample_id),
        condition_id=np.asarray(context.condition_id),
        base_seed=np.asarray(context.base_seed, np.int64),
        channel_seed=np.asarray(context.channel_seed, np.int64),
        noise_seed=np.asarray(context.noise_seed, np.int64),
        transform_seed=np.asarray(context.transform_seed, np.int64),
    )
    return path


def save_combined_usrp_bundle(
    path: str | Path,
    image_encoded: EncodedPayload,
    csi_encoded: EncodedPayload,
    image_context: TrialContext,
    csi_context: TrialContext,
    *,
    source_image_u8: np.ndarray,
    source_csi: np.ndarray,
    csi_model_checkpoint: str | Path,
    model_snr_db: int = 10,
    scs_khz: int = 15,
    schedule_cycles: int = 1000,
    schedule_seed: int = 2026,
    session_id: int = 0,
    carrier_frequency_hz: float = 2.2e9,
    guard_samples: int | None = None,
    digital_scale: float = 1.0,
    dac_headroom: float = COMPACT_OTA_DAC_HEADROOM,
) -> Path:
    """Create a compact randomized stream containing all 2 tasks × 5 waveforms."""

    if not 0 <= int(session_id) < 2:
        raise ValueError("combined bundle session_id must be 0 or 1")
    image_source = np.asarray(source_image_u8, np.uint8)
    csi_source = np.asarray(source_csi, np.complex64)
    if image_source.size == 0 or (
        csi_source.shape != (256, 32)
        and not (
            csi_source.ndim == 3
            and csi_source.shape[1:] == (256, 32)
        )
    ):
        raise ValueError(
            "combined bundle requires an image and [256,32] CSI source(s)"
        )
    image_symbols = np.asarray(image_encoded.symbols, np.complex64).reshape(-1)
    csi_symbols = np.asarray(csi_encoded.symbols, np.complex64).reshape(-1)
    layout = compact_ota_layout(scs_khz)
    probe = FramedMIMOWaveform(
        "raw", model_snr_db, scs_khz, layout=layout, fill_padding=True
    )
    payload_capacity = int(probe.indices[0].size)
    image_padding = (-image_symbols.size) % layout.numerology.subcarriers
    if image_symbols.size + image_padding != payload_capacity:
        raise ValueError(
            "compact combined OTA requires an image latent that fills the "
            f"{payload_capacity}-symbol grid after subcarrier padding; got "
            f"{image_symbols.size}+{image_padding}"
        )
    if csi_symbols.size <= 0 or payload_capacity % csi_symbols.size:
        raise ValueError(
            f"CSI latent size {csi_symbols.size} must divide compact capacity "
            f"{payload_capacity}"
        )
    csi_repetitions = payload_capacity // csi_symbols.size
    csi_metadata_for_offsets = dict(csi_encoded.metadata)
    csi_source_count = int(csi_metadata_for_offsets.get("packed_sources", 1))
    csi_symbols_per_source = int(
        csi_metadata_for_offsets.get(
            "feedback_symbols_per_source", csi_symbols.size
        )
    )
    if csi_source_count * csi_symbols_per_source != csi_symbols.size:
        raise ValueError("packed CSI source dimensions are inconsistent")
    # Counterbalance the otherwise fixed source-to-resource and parity-to-port
    # mapping.  The deterministic schedule is identical for every waveform:
    # source blocks rotate across the packet and odd/even offsets alternate.
    csi_resource_offsets = np.asarray(
        [
            csi_symbols_per_source * (repetition % csi_source_count)
            + (repetition % 2)
            for repetition in range(csi_repetitions)
        ],
        dtype=np.int64,
    )
    packed_csi = EncodedPayload(
        np.tile(csi_symbols, csi_repetitions).astype(np.complex64),
        dict(csi_encoded.metadata),
    )
    original_encoded_values = (image_encoded, csi_encoded)
    repetitions_by_task = (1, int(csi_repetitions))
    contexts = (image_context, csi_context)
    task_kinds = (TASK_IMAGE_RECONSTRUCTION, TASK_CSI_COMPRESSION)
    waveforms = tuple(
        FramedMIMOWaveform(
            name,
            model_snr_db,
            scs_khz,
            layout=layout,
            fill_padding=True,
        )
        for name in MULTI_WAVEFORMS
    )
    task_frames = (
        tuple(
            waveform.transmit(image_encoded, image_context)
            for waveform in waveforms
        ),
        tuple(
            waveform.transmit(
                packed_csi,
                csi_context,
                transform_block_size=csi_symbols.size,
                resource_block_offsets=csi_resource_offsets,
            )
            for waveform in waveforms
        ),
    )
    payload_samples = np.stack(
        [
            np.stack(
                [np.asarray(frame.samples, np.complex64).T for frame in frames]
            )
            for frames in task_frames
        ]
    )
    resource_grids = np.stack(
        [np.stack([frame.resource_grid for frame in frames]) for frames in task_frames]
    ).astype(np.complex64)
    schedule_task_ids, schedule_waveform_ids = balanced_task_waveform_schedule(
        schedule_cycles, schedule_seed, task_count=2
    )
    bits = np.stack(
        [
            encode_header_bits(
                waveform_id,
                sequence_id % (1 << HEADER_SEQUENCE_BITS),
                (int(session_id) << 1) | int(task_id),
            )
            for sequence_id, (task_id, waveform_id) in enumerate(
                zip(schedule_task_ids, schedule_waveform_ids, strict=True)
            )
        ]
    )
    header_symbols = OTAHeaderCodec(device="cpu").encode(bits)
    n = waveforms[0].layout.numerology
    control_samples, control_reference = build_control_samples(
        header_symbols,
        ports=waveforms[0].layout.ports,
        fft_size=n.fft_size,
        subcarriers=n.subcarriers,
        cp_len=n.normal_cp_len,
    )
    control_samples, control_reference, ota_sample_scale = _apply_common_ota_scale(
        task_frames, control_samples, control_reference, dac_headroom
    )
    payload_samples = np.stack(
        [
            np.stack(
                [np.asarray(frame.samples, np.complex64).T for frame in frames]
            )
            for frames in task_frames
        ]
    )
    if guard_samples is None:
        guard_samples = int(round(0.002 * task_frames[0][0].sample_rate_hz))
    guard_samples = int(guard_samples)
    digital_scale = float(digital_scale)
    if guard_samples < 0 or not 0.0 < digital_scale <= 1.0:
        raise ValueError("invalid guard_samples or digital_scale")
    image_metadata = dict(image_encoded.metadata)
    csi_metadata = dict(csi_encoded.metadata)
    required = {"csi_shape", "decoder_snr_db", "feedback_symbols"}
    if not required <= csi_metadata.keys():
        raise ValueError("CSI encoded metadata is incomplete")
    packed_sources = int(csi_metadata.get("packed_sources", 1))
    target_source_index = int(csi_metadata.get("target_source_index", 0))
    feedback_symbols_per_source = int(
        csi_metadata.get("feedback_symbols_per_source", csi_symbols.size)
    )
    source_metadata = list(csi_metadata.get("source_metadata", []))
    if packed_sources > 1:
        if len(source_metadata) != packed_sources:
            raise ValueError("packed CSI metadata is incomplete")
        packed_csi_rms = np.asarray(
            [float(value["csi_rms"]) for value in source_metadata], np.float32
        )
        if (
            csi_source.shape[0] != packed_sources
            or not 0 <= target_source_index < packed_sources
            or csi_symbols.size
            != packed_sources * feedback_symbols_per_source
        ):
            raise ValueError("packed CSI dimensions are inconsistent")
        csi_rms = float(packed_csi_rms[target_source_index])
    else:
        if "csi_rms" not in csi_metadata:
            raise ValueError("CSI encoded metadata has no RMS")
        packed_csi_rms = np.asarray([csi_metadata["csi_rms"]], np.float32)
        csi_rms = float(packed_csi_rms[0])
    if tuple(csi_metadata["csi_shape"]) != csi_source.shape:
        raise ValueError("CSI metadata shape differs from target")
    if int(csi_metadata["feedback_symbols"]) != np.asarray(csi_encoded.symbols).size:
        raise ValueError("CSI feedback size differs from encoded symbols")
    if np.any(~np.isfinite(packed_csi_rms)) or np.any(packed_csi_rms <= 0.0):
        raise ValueError("CSI decoder RMS metadata is invalid")
    bundle_id = _multi_digest(
        payload_samples, control_samples, schedule_waveform_ids, schedule_task_ids
    )
    packet_samples = control_samples.shape[2] + payload_samples.shape[3]
    period_samples = guard_samples + packet_samples
    capture_samples = period_samples + packet_samples + max(256, guard_samples // 4)
    power_audit = _bundle_power_audit(waveforms, task_frames)
    arrays = {
        "schema_version": np.asarray(COMBINED_BUNDLE_SCHEMA_VERSION, np.int32),
        "bundle_kind": np.asarray("combined_task_multi_waveform"),
        "bundle_id": np.asarray(bundle_id),
        "waveform_names": np.asarray(MULTI_WAVEFORMS),
        "task_kinds": np.asarray(task_kinds),
        "payload_tx_samples": payload_samples,
        "resource_grids": resource_grids,
        "control_samples": control_samples,
        "control_reference": control_reference,
        "schedule_task_ids": schedule_task_ids,
        "schedule_waveform_ids": schedule_waveform_ids,
        "source_image_u8": image_source,
        "source_csi": csi_source,
        "image_latent_shape": np.asarray(
            image_metadata.get("latent_shape", [np.asarray(image_encoded.symbols).size]),
            np.int64,
        ),
        "csi_shape": np.asarray(csi_metadata["csi_shape"], np.int64),
        "csi_rms": np.asarray(csi_rms, np.float32),
        "packed_sources": np.asarray(packed_sources, np.int64),
        "packed_csi_rms": packed_csi_rms,
        "feedback_symbols_per_source": np.asarray(
            feedback_symbols_per_source, np.int64
        ),
        "target_source_index": np.asarray(target_source_index, np.int64),
        "decoder_snr_db": np.asarray(csi_metadata["decoder_snr_db"], np.float32),
        "feedback_symbols": np.asarray(csi_metadata["feedback_symbols"], np.int64),
        "model_checkpoint": np.asarray(str(csi_model_checkpoint)),
        "sample_rate_hz": np.asarray(task_frames[0][0].sample_rate_hz, np.float64),
        "carrier_frequency_hz": np.asarray(carrier_frequency_hz, np.float64),
        "guard_samples": np.asarray(guard_samples, np.int64),
        "frame_samples": np.asarray(payload_samples.shape[3], np.int64),
        "control_samples_per_packet": np.asarray(control_samples.shape[2], np.int64),
        "packet_samples": np.asarray(packet_samples, np.int64),
        "tx_period_samples": np.asarray(period_samples, np.int64),
        "capture_samples": np.asarray(capture_samples, np.int64),
        "digital_scale": np.asarray(digital_scale, np.float32),
        "ota_sample_scale": np.asarray(ota_sample_scale, np.float32),
        "dac_headroom": np.asarray(dac_headroom, np.float32),
        "frame_repetitions": np.asarray(layout.frame_repetitions, np.int32),
        "reserve_last_slot": np.asarray(layout.reserve_last_slot, np.bool_),
        "secondary_sync": np.asarray(layout.secondary_sync, np.bool_),
        "fill_padding": np.asarray(True, np.bool_),
        "payload_capacity": np.asarray(payload_capacity, np.int64),
        "task_repetitions": np.asarray(repetitions_by_task, np.int64),
        "model_snr_db": np.asarray(model_snr_db, np.int32),
        "scs_khz": np.asarray(scs_khz, np.int32),
        "header_k": np.asarray(HEADER_K, np.int32),
        "header_n": np.asarray(HEADER_N, np.int32),
        "header_m": np.asarray(HEADER_M, np.int32),
        "trial_ids": np.asarray([value.trial_id for value in contexts], np.int64),
        "sample_ids": np.asarray([value.sample_id for value in contexts]),
        "condition_ids": np.asarray([value.condition_id for value in contexts]),
        "base_seeds": np.asarray([value.base_seed for value in contexts], np.int64),
        "channel_seeds": np.asarray([value.channel_seed for value in contexts], np.int64),
        "noise_seeds": np.asarray([value.noise_seed for value in contexts], np.int64),
        "transform_seeds": np.asarray([value.transform_seed for value in contexts], np.int64),
        **power_audit,
    }
    for task_id, (encoded, frames) in enumerate(
        zip(original_encoded_values, task_frames, strict=True)
    ):
        metadata = [frame.metadata for frame in frames]
        prefix = f"task_{task_id}_"
        arrays[prefix + "encoded_symbols"] = np.asarray(
            encoded.symbols, np.complex64
        ).reshape(-1)
        arrays[prefix + "payload_sizes"] = np.asarray(
            [value["payload_size"] for value in metadata], np.int64
        )
        arrays[prefix + "paddings"] = np.asarray(
            [value["padding"] for value in metadata], np.int64
        )
        arrays[prefix + "payload_scales"] = np.asarray(
            [value["payload_scale"] for value in metadata], np.float64
        )
        arrays[prefix + "permutations"] = np.stack(
            [value["permutation"] for value in metadata]
        ).astype(np.int32)
        arrays[prefix + "square_sides"] = np.asarray(
            [-1 if value["square_side"] is None else value["square_side"] for value in metadata],
            np.int64,
        )
        arrays[prefix + "transformed_sizes"] = np.asarray(
            [value["transformed_size"] for value in metadata], np.int64
        )
        arrays[prefix + "transform_block_sizes"] = np.asarray(
            [
                -1
                if value.get("transform_block_size") is None
                else value["transform_block_size"]
                for value in metadata
            ],
            np.int64,
        )
        arrays[prefix + "resource_block_offsets"] = np.stack(
            [
                np.asarray(
                    value.get("resource_block_offsets", ()), dtype=np.int64
                )
                for value in metadata
            ]
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_multi_usrp_bundle(path: str | Path) -> MultiWaveformBundle:
    with np.load(Path(path), allow_pickle=False) as values:
        if int(_scalar(values, "schema_version")) != MULTI_BUNDLE_SCHEMA_VERSION:
            raise ValueError("not a supported multi-waveform USRP bundle")
        if str(_scalar(values, "bundle_kind")) != "multi_waveform":
            raise ValueError("bundle_kind is not multi_waveform")
        names = tuple(str(value) for value in values["waveform_names"].tolist())
        if names != MULTI_WAVEFORMS:
            raise ValueError(f"unexpected waveform set: {names}")
        for field, expected in (
            ("header_k", HEADER_K),
            ("header_n", HEADER_N),
            ("header_m", HEADER_M),
        ):
            if int(_scalar(values, field)) != expected:
                raise ValueError(f"bundle {field} does not match the current header")
        model_snr_db = int(_scalar(values, "model_snr_db"))
        scs_khz = int(_scalar(values, "scs_khz"))
        waveforms = tuple(
            FramedMIMOWaveform(name, model_snr_db, scs_khz) for name in names
        )
        payload_samples = np.asarray(values["payload_tx_samples"], np.complex64)
        resource_grids = np.asarray(values["resource_grids"], np.complex64)
        if (
            payload_samples.ndim != 3
            or payload_samples.shape[0] != len(MULTI_WAVEFORMS)
            or payload_samples.shape[1] != waveforms[0].layout.ports
            or payload_samples.shape[2] != waveforms[0].layout.frame_samples
        ):
            raise ValueError("payload_tx_samples has an invalid multi-waveform shape")
        if resource_grids.shape[0] != len(MULTI_WAVEFORMS):
            raise ValueError("resource_grids does not contain all waveforms")
        context = TrialContext(
            trial_id=int(_scalar(values, "trial_id")),
            sample_id=str(_scalar(values, "sample_id")),
            condition_id=str(_scalar(values, "condition_id")),
            base_seed=int(_scalar(values, "base_seed")),
            channel_seed=int(_scalar(values, "channel_seed")),
            noise_seed=int(_scalar(values, "noise_seed")),
            transform_seed=int(_scalar(values, "transform_seed")),
        )
        frames = []
        for index, waveform in enumerate(waveforms):
            square_side = int(values["square_sides"][index])
            frames.append(
                TxFrame(
                    samples=payload_samples[index].T.copy(),
                    sample_rate_hz=float(_scalar(values, "sample_rate_hz")),
                    resource_grid=resource_grids[index].copy(),
                    metadata={
                        "preset": waveform.name,
                        "payload_size": int(values["payload_sizes"][index]),
                        "padding": int(values["paddings"][index]),
                        "payload_scale": float(values["payload_scales"][index]),
                        "permutation": np.asarray(values["permutations"][index], np.int32),
                        "square_side": None if square_side < 0 else square_side,
                        "transformed_size": int(values["transformed_sizes"][index]),
                    },
                )
            )
        control_samples = np.asarray(values["control_samples"], np.complex64)
        schedule = np.asarray(values["schedule_waveform_ids"], np.int8)
        if (
            schedule.ndim != 1
            or schedule.size == 0
            or np.any(schedule < 0)
            or np.any(schedule >= len(MULTI_WAVEFORMS))
        ):
            raise ValueError("schedule_waveform_ids is invalid")
        if (
            control_samples.ndim != 3
            or control_samples.shape[0] != schedule.size
            or control_samples.shape[1] != waveforms[0].layout.ports
        ):
            raise ValueError("control_samples does not match the schedule")
        expected_id = _multi_digest(payload_samples, control_samples, schedule)
        bundle_id = str(_scalar(values, "bundle_id"))
        if bundle_id != expected_id:
            raise ValueError("multi-waveform USRP bundle hash mismatch")
        source = np.asarray(values["source_image_u8"], np.uint8)
        csi_source = (
            np.asarray(values["source_csi"], np.complex64)
            if "source_csi" in values
            else np.empty((0,), np.complex64)
        )
        task_kind = (
            str(_scalar(values, "task_kind"))
            if "task_kind" in values
            else TASK_IMAGE_RECONSTRUCTION
            if source.size
            else TASK_NONE
        )
        latent_shape = tuple(
            int(value) for value in np.asarray(values["latent_shape"]).reshape(-1)
        )
        decoder_metadata = {"latent_shape": list(latent_shape)}
        if task_kind == TASK_CSI_COMPRESSION:
            packed_sources = (
                int(_scalar(values, "packed_sources"))
                if "packed_sources" in values
                else 1
            )
            decoder_metadata = {
                "csi_shape": [
                    int(value)
                    for value in np.asarray(values["csi_shape"]).reshape(-1)
                ],
                "csi_rms": float(_scalar(values, "csi_rms")),
                "decoder_snr_db": float(_scalar(values, "decoder_snr_db")),
                "feedback_symbols": int(_scalar(values, "feedback_symbols")),
            }
            if packed_sources > 1:
                rms_values = np.asarray(values["packed_csi_rms"], np.float32)
                symbols_per_source = int(
                    _scalar(values, "feedback_symbols_per_source")
                )
                target_source_index = int(
                    _scalar(values, "target_source_index")
                )
                source_shape = list(csi_source.shape[1:])
                decoder_metadata.update(
                    {
                        "packed_sources": packed_sources,
                        "feedback_symbols_per_source": symbols_per_source,
                        "target_source_index": target_source_index,
                        "source_metadata": [
                            {
                                "csi_shape": source_shape,
                                "csi_rms": float(rms),
                                "decoder_snr_db": decoder_metadata[
                                    "decoder_snr_db"
                                ],
                                "feedback_symbols": symbols_per_source,
                            }
                            for rms in rms_values
                        ],
                    }
                )
                if (
                    rms_values.shape != (packed_sources,)
                    or not 0 <= target_source_index < packed_sources
                ):
                    raise ValueError("packed CSI decoder metadata is invalid")
            if tuple(decoder_metadata["csi_shape"]) != csi_source.shape:
                raise ValueError("CSI target and decoder shape differ")
            if decoder_metadata["feedback_symbols"] != np.asarray(
                values["encoded_symbols"]
            ).size:
                raise ValueError("CSI feedback size differs from encoded payload")
            if (
                decoder_metadata["feedback_symbols"]
                != packed_sources
                * int(
                    decoder_metadata.get(
                        "feedback_symbols_per_source",
                        decoder_metadata["feedback_symbols"],
                    )
                )
            ):
                raise ValueError("packed CSI feedback dimensions are inconsistent")
        checkpoint_value = (
            str(_scalar(values, "model_checkpoint"))
            if "model_checkpoint" in values
            else ""
        )
        return MultiWaveformBundle(
            bundle_id=bundle_id,
            waveforms=waveforms,
            tx_frames=tuple(frames),
            context=context,
            encoded_symbols=np.asarray(values["encoded_symbols"], np.complex64).reshape(-1),
            latent_shape=latent_shape,
            task_kind=task_kind,
            source_image_u8=None if source.size == 0 else source,
            source_csi=None if csi_source.size == 0 else csi_source,
            decoder_metadata=decoder_metadata,
            model_checkpoint=checkpoint_value or None,
            control_samples=control_samples,
            control_reference=np.asarray(values["control_reference"], np.complex64),
            schedule_waveform_ids=schedule,
            carrier_frequency_hz=float(_scalar(values, "carrier_frequency_hz")),
            guard_samples=int(_scalar(values, "guard_samples")),
            digital_scale=float(_scalar(values, "digital_scale")),
        )


def load_combined_usrp_bundle(
    path: str | Path,
) -> CombinedTaskMultiWaveformBundle:
    with np.load(Path(path), allow_pickle=False) as values:
        schema_version = int(_scalar(values, "schema_version"))
        if schema_version not in {
            MULTI_BUNDLE_SCHEMA_VERSION,
            COMBINED_BUNDLE_SCHEMA_VERSION,
        }:
            raise ValueError("not a supported combined-task USRP bundle")
        if str(_scalar(values, "bundle_kind")) != "combined_task_multi_waveform":
            raise ValueError("bundle_kind is not combined_task_multi_waveform")
        names = tuple(str(value) for value in values["waveform_names"].tolist())
        task_kinds = tuple(str(value) for value in values["task_kinds"].tolist())
        if names != MULTI_WAVEFORMS or task_kinds != (
            TASK_IMAGE_RECONSTRUCTION,
            TASK_CSI_COMPRESSION,
        ):
            raise ValueError("combined bundle task/waveform set is unexpected")
        for field, expected in (
            ("header_k", HEADER_K),
            ("header_n", HEADER_N),
            ("header_m", HEADER_M),
        ):
            if int(_scalar(values, field)) != expected:
                raise ValueError(f"bundle {field} does not match the current header")
        scs_khz = int(_scalar(values, "scs_khz"))
        if schema_version >= COMBINED_BUNDLE_SCHEMA_VERSION:
            layout = FrameLayout(
                numerology=OFDMNumerology(scs_khz=scs_khz),
                frame_repetitions=int(_scalar(values, "frame_repetitions")),
                reserve_last_slot=bool(_scalar(values, "reserve_last_slot")),
                secondary_sync=bool(_scalar(values, "secondary_sync")),
            )
            fill_padding = bool(_scalar(values, "fill_padding"))
        else:
            layout = FrameLayout(numerology=OFDMNumerology(scs_khz=scs_khz))
            fill_padding = False
        waveforms = tuple(
            FramedMIMOWaveform(
                name,
                int(_scalar(values, "model_snr_db")),
                scs_khz,
                layout=layout,
                fill_padding=fill_padding,
            )
            for name in names
        )
        payload_samples = np.asarray(values["payload_tx_samples"], np.complex64)
        resource_grids = np.asarray(values["resource_grids"], np.complex64)
        expected_payload_shape = (
            len(task_kinds),
            len(names),
            waveforms[0].layout.ports,
            waveforms[0].layout.frame_samples,
        )
        if payload_samples.shape != expected_payload_shape:
            raise ValueError(
                f"combined payload shape {payload_samples.shape} != {expected_payload_shape}"
            )
        contexts = tuple(
            TrialContext(
                trial_id=int(values["trial_ids"][task_id]),
                sample_id=str(values["sample_ids"][task_id]),
                condition_id=str(values["condition_ids"][task_id]),
                base_seed=int(values["base_seeds"][task_id]),
                channel_seed=int(values["channel_seeds"][task_id]),
                noise_seed=int(values["noise_seeds"][task_id]),
                transform_seed=int(values["transform_seeds"][task_id]),
            )
            for task_id in range(len(task_kinds))
        )
        task_frames = []
        encoded_symbols = []
        for task_id in range(len(task_kinds)):
            prefix = f"task_{task_id}_"
            frames = []
            for waveform_id, waveform in enumerate(waveforms):
                square_side = int(values[prefix + "square_sides"][waveform_id])
                transform_block_size = (
                    int(values[prefix + "transform_block_sizes"][waveform_id])
                    if prefix + "transform_block_sizes" in values
                    else -1
                )
                resource_block_offsets = (
                    np.asarray(
                        values[prefix + "resource_block_offsets"][waveform_id],
                        np.int64,
                    )
                    if prefix + "resource_block_offsets" in values
                    else np.empty((0,), np.int64)
                )
                frames.append(
                    TxFrame(
                        samples=payload_samples[task_id, waveform_id].T.copy(),
                        sample_rate_hz=float(_scalar(values, "sample_rate_hz")),
                        resource_grid=resource_grids[task_id, waveform_id].copy(),
                        metadata={
                            "preset": waveform.name,
                            "payload_size": int(values[prefix + "payload_sizes"][waveform_id]),
                            "padding": int(values[prefix + "paddings"][waveform_id]),
                            "payload_scale": float(values[prefix + "payload_scales"][waveform_id]),
                            "permutation": np.asarray(
                                values[prefix + "permutations"][waveform_id], np.int32
                            ),
                            "square_side": None if square_side < 0 else square_side,
                            "transformed_size": int(
                                values[prefix + "transformed_sizes"][waveform_id]
                            ),
                            "transform_block_size": (
                                None
                                if transform_block_size < 0
                                else transform_block_size
                            ),
                            "resource_block_offsets": resource_block_offsets,
                        },
                    )
                )
            task_frames.append(tuple(frames))
            encoded_symbols.append(
                np.asarray(values[prefix + "encoded_symbols"], np.complex64).reshape(-1)
            )
        schedule_task_ids = np.asarray(values["schedule_task_ids"], np.int8)
        schedule_waveform_ids = np.asarray(values["schedule_waveform_ids"], np.int8)
        control_samples = np.asarray(values["control_samples"], np.complex64)
        if (
            schedule_task_ids.shape != schedule_waveform_ids.shape
            or schedule_task_ids.ndim != 1
            or schedule_task_ids.size == 0
            or np.any(schedule_task_ids < 0)
            or np.any(schedule_task_ids >= len(task_kinds))
            or np.any(schedule_waveform_ids < 0)
            or np.any(schedule_waveform_ids >= len(names))
            or control_samples.shape[0] != schedule_task_ids.size
        ):
            raise ValueError("combined task/waveform schedule is invalid")
        expected_id = _multi_digest(
            payload_samples,
            control_samples,
            schedule_waveform_ids,
            schedule_task_ids,
        )
        bundle_id = str(_scalar(values, "bundle_id"))
        if expected_id != bundle_id:
            raise ValueError("combined-task USRP bundle hash mismatch")
        image_source = np.asarray(values["source_image_u8"], np.uint8)
        csi_source = np.asarray(values["source_csi"], np.complex64)
        packed_sources = (
            int(_scalar(values, "packed_sources"))
            if "packed_sources" in values
            else 1
        )
        csi_metadata = {
            "csi_shape": [int(value) for value in np.asarray(values["csi_shape"])],
            "csi_rms": float(_scalar(values, "csi_rms")),
            "decoder_snr_db": float(_scalar(values, "decoder_snr_db")),
            "feedback_symbols": int(_scalar(values, "feedback_symbols")),
        }
        if packed_sources > 1:
            rms_values = np.asarray(values["packed_csi_rms"], np.float32)
            symbols_per_source = int(
                _scalar(values, "feedback_symbols_per_source")
            )
            target_source_index = int(_scalar(values, "target_source_index"))
            source_shape = list(csi_source.shape[1:])
            csi_metadata.update(
                {
                    "packed_sources": packed_sources,
                    "feedback_symbols_per_source": symbols_per_source,
                    "target_source_index": target_source_index,
                    "source_metadata": [
                        {
                            "csi_shape": source_shape,
                            "csi_rms": float(rms),
                            "decoder_snr_db": csi_metadata["decoder_snr_db"],
                            "feedback_symbols": symbols_per_source,
                        }
                        for rms in rms_values
                    ],
                }
            )
            if (
                rms_values.shape != (packed_sources,)
                or not 0 <= target_source_index < packed_sources
                or csi_metadata["feedback_symbols"]
                != packed_sources * symbols_per_source
            ):
                raise ValueError("combined packed CSI metadata is invalid")
        decoder_metadata = (
            {
                "latent_shape": [
                    int(value) for value in np.asarray(values["image_latent_shape"])
                ]
            },
            csi_metadata,
        )
        if tuple(csi_metadata["csi_shape"]) != csi_source.shape:
            raise ValueError("combined CSI target and metadata shape differ")
        if csi_metadata["feedback_symbols"] != encoded_symbols[1].size:
            raise ValueError("combined CSI feedback size differs from latent")
        repetitions_by_task = (
            tuple(int(value) for value in np.asarray(values["task_repetitions"]))
            if "task_repetitions" in values
            else (1,) * len(task_kinds)
        )
        if (
            len(repetitions_by_task) != len(task_kinds)
            or any(value <= 0 for value in repetitions_by_task)
        ):
            raise ValueError("combined task repetition metadata is invalid")
        for task_id, frames in enumerate(task_frames):
            expected = encoded_symbols[task_id].size * repetitions_by_task[task_id]
            if any(int(frame.metadata["payload_size"]) != expected for frame in frames):
                raise ValueError("packed payload size differs from task repetitions")
        checkpoint = str(_scalar(values, "model_checkpoint"))
        return CombinedTaskMultiWaveformBundle(
            bundle_id=bundle_id,
            waveforms=waveforms,
            task_kinds=task_kinds,
            task_tx_frames=tuple(task_frames),
            contexts=contexts,
            encoded_symbols_by_task=tuple(encoded_symbols),
            repetitions_by_task=repetitions_by_task,
            decoder_metadata_by_task=decoder_metadata,
            source_image_u8=image_source,
            source_csi=csi_source,
            model_checkpoint=checkpoint or None,
            control_samples=control_samples,
            control_reference=np.asarray(values["control_reference"], np.complex64),
            schedule_task_ids=schedule_task_ids,
            schedule_waveform_ids=schedule_waveform_ids,
            carrier_frequency_hz=float(_scalar(values, "carrier_frequency_hz")),
            guard_samples=int(_scalar(values, "guard_samples")),
            digital_scale=float(_scalar(values, "digital_scale")),
        )


def create_dummy_multi_usrp_bundle(
    path: str | Path,
    *,
    payload_symbols: int = 16384,
    schedule_cycles: int = 4,
    seed: int = 1234,
    model_snr_db: int = 10,
    scs_khz: int = 15,
    schedule_seed: int | None = None,
    session_id: int = 0,
    carrier_frequency_hz: float = 2.2e9,
    guard_samples: int | None = None,
    digital_scale: float = 0.1,
) -> Path:
    rng = np.random.default_rng(seed)
    symbols = (
        rng.normal(size=payload_symbols) + 1j * rng.normal(size=payload_symbols)
    ).astype(np.complex64)
    encoded = EncodedPayload(symbols, metadata={"latent_shape": [payload_symbols]})
    context = TrialContext(
        0,
        "dummy-multi",
        "dummy/multi-waveform",
        seed,
        seed + 1,
        seed + 2,
        seed,
    )
    return save_multi_usrp_bundle(
        path,
        encoded,
        context,
        model_snr_db=model_snr_db,
        scs_khz=scs_khz,
        schedule_cycles=schedule_cycles,
        schedule_seed=seed + 10 if schedule_seed is None else schedule_seed,
        session_id=session_id,
        carrier_frequency_hz=carrier_frequency_hz,
        guard_samples=guard_samples,
        digital_scale=digital_scale,
    )


class MultiWaveformMeasurementEngine:
    """Decode the common header, select a waveform, then run the shared PHY."""

    def __init__(
        self,
        bundle: MultiWaveformBundle | CombinedTaskMultiWaveformBundle,
        *,
        equalizer: str = "ZF",
        device: str = "numpy",
        remove_dc: bool = True,
        semantic_model=None,
        task_model=None,
        task_models=None,
    ):
        self.bundle = bundle
        self.equalizer = str(equalizer).upper()
        self.device = str(device)
        self.remove_dc = bool(remove_dc)
        supplied = sum(
            value is not None for value in (semantic_model, task_model, task_models)
        )
        if supplied > 1:
            raise ValueError("provide only one task model argument")
        legacy_model = task_model if task_model is not None else semantic_model
        if task_models is None:
            self.task_models = (legacy_model,) + (None,) * (bundle.task_count - 1)
        elif isinstance(task_models, dict):
            self.task_models = tuple(
                task_models.get(kind) for kind in bundle.task_kinds
            )
        else:
            self.task_models = tuple(task_models)
        if len(self.task_models) != bundle.task_count:
            raise ValueError("task model count does not match bundle task count")
        self.task_model = self.task_models[0]
        # Backward-compatible attribute for callers written for image-only OTA.
        self.semantic_model = self.task_model
        self.task_kind = bundle.task_kind
        if self.task_kind == TASK_NONE and bundle.source_image_u8 is not None:
            self.task_kind = TASK_IMAGE_RECONSTRUCTION
        if any(value is not None for value in self.task_models) and not bundle.has_task_target:
            raise ValueError("task decoding requires a target stored in the bundle")
        self.header_codec = OTAHeaderCodec(device="cpu")
        self.receivers = tuple(
            Receiver(
                layout=waveform.layout,
                equalizer=self.equalizer,
                device=self.device,
            )
            for waveform in bundle.waveforms
        )

    def _decode_control(self, capture: np.ndarray) -> tuple[dict, int, dict]:
        bundle = self.bundle
        maximum_start = capture.shape[1] - bundle.packet_samples
        if maximum_start < 0:
            raise ValueError("capture cannot contain one complete OTA packet")
        correlations = []
        reference_power = float(np.sum(np.abs(bundle.control_reference) ** 2))
        reference_length = int(bundle.control_reference.size)
        for port in range(capture.shape[0]):
            values = correlate(capture[port], bundle.control_reference)
            sample_power = np.abs(capture[port]) ** 2
            cumulative = np.concatenate(
                [np.zeros(1, np.float64), np.cumsum(sample_power, dtype=np.float64)]
            )
            window_power = (
                cumulative[reference_length:] - cumulative[:-reference_length]
            )
            normalized = values / np.sqrt(
                np.maximum(window_power * reference_power, 1e-20)
            )
            correlations.append(normalized[: maximum_start + 1])
        metric = np.sum(np.stack(correlations), axis=0)
        control_start = int(np.argmax(metric))
        control = capture[
            :, control_start : control_start + bundle.control_length
        ].copy()
        n = bundle.waveforms[0].layout.numerology
        shaped = control.reshape(control.shape[0], CONTROL_SYMBOLS, n.fft_size + n.normal_cp_len)
        cp = shaped[:, 0, : n.normal_cp_len]
        tail = shaped[:, 0, n.fft_size : n.fft_size + n.normal_cp_len]
        phase = np.angle(np.sum(np.conj(cp) * tail))
        cfo_hz = float(phase * n.sampling_rate_hz / (2 * np.pi * n.fft_size))
        control = compensate_frequency(control, cfo_hz, bundle.waveforms[0].layout)
        shaped = control.reshape(control.shape[0], CONTROL_SYMBOLS, n.fft_size + n.normal_cp_len)
        useful = shaped[..., n.normal_cp_len :]
        spectrum = np.fft.fft(useful, axis=-1, norm="ortho").astype(np.complex64)
        grid = _extract_subcarriers(spectrum, n.subcarriers)
        preamble = control_preamble(n.subcarriers)
        channel = grid[:, 0] / preamble[None, :]
        denominator = np.sum(np.abs(channel) ** 2, axis=0) + 1e-12
        equalized = np.sum(
            np.conj(channel)[:, None, :] * grid[:, 1:], axis=0
        ) / denominator[None, :]
        symbols = np.concatenate([equalized[0], equalized[1]])[:HEADER_SYMBOLS]
        unused = grid[:, 2, HEADER_SYMBOLS - n.subcarriers :]
        noise_rx = float(np.mean(np.abs(unused) ** 2)) if unused.size else 1e-5
        noise_variance = noise_rx / max(float(np.mean(denominator)), 1e-12)
        bits = self.header_codec.decode(symbols, noise_variance)[0]
        decoded = decode_header_bits(bits)
        task_id, session_id = bundle.decode_task_field(decoded["session_id"])
        if not 0 <= task_id < bundle.task_count:
            raise ValueError(f"decoded task ID {task_id} is unsupported")
        decoded["task_id"] = task_id
        decoded["task_kind"] = bundle.task_kinds[task_id]
        decoded["session_id"] = session_id
        return decoded, control_start + bundle.control_length, {
            "header_sync_idx": control_start,
            "header_sync_peak": float(metric[control_start]),
            "header_cfo_hz": cfo_hz,
            "header_noise_variance": float(noise_variance),
        }

    def _context(self, measurement_id: int, task_id: int) -> TrialContext:
        base = self.bundle.context_for_task(task_id)
        return TrialContext(
            int(measurement_id),
            base.sample_id,
            base.condition_id,
            base.base_seed,
            base.channel_seed + int(measurement_id),
            base.noise_seed + int(measurement_id),
            base.transform_seed,
        )

    def measure_captures(
        self,
        captures,
        measurement_ids,
        *,
        backend="usrp",
        decode_semantic: bool = True,
    ) -> list[dict]:
        values = np.asarray(captures, np.complex64)
        if values.ndim == 2:
            values = values[None]
        ids = [int(value) for value in measurement_ids]
        if values.ndim != 3 or values.shape[1] != self.bundle.ports:
            raise ValueError(
                f"captures must have shape [batch,{self.bundle.ports},time]"
            )
        if len(values) != len(ids):
            raise ValueError("capture batch and measurement IDs differ in length")
        if self.remove_dc:
            values = values - np.mean(values, axis=-1, keepdims=True)
        results = [None] * len(ids)
        recovered_by_owner = [None] * len(ids)
        decoded_headers = [None] * len(ids)
        payloads = [None] * len(ids)
        header_metadata = [None] * len(ids)
        for index, capture in enumerate(values):
            try:
                decoded, payload_start, metadata = self._decode_control(capture)
                end = payload_start + self.bundle.frame_samples
                if end > capture.shape[1]:
                    raise ValueError("decoded header has no complete payload frame")
                decoded_headers[index] = decoded
                payloads[index] = capture[:, payload_start:end].copy()
                header_metadata[index] = metadata
            except Exception as exc:
                results[index] = self._invalid_result(
                    ids[index], backend, "header", exc
                )

        for task_id in range(self.bundle.task_count):
          for waveform_id in range(len(self.bundle.waveforms)):
            selected = [
                index
                for index, header in enumerate(decoded_headers)
                if header is not None
                and header["task_id"] == task_id
                and header["waveform_id"] == waveform_id
            ]
            if not selected:
                continue
            waveform = self.bundle.waveforms[waveform_id]
            frame = self.bundle.frame_for_task(task_id, waveform_id)
            contexts = [self._context(ids[index], task_id) for index in selected]
            received = [
                ReceivedFrame(
                    samples=payloads[index].T.copy(),
                    metadata={"transport": str(backend)},
                )
                for index in selected
            ]
            started = time.perf_counter()
            try:
                recovered = waveform.receive_batch(
                    received,
                    self.receivers[waveform_id],
                    [frame] * len(selected),
                    contexts,
                )
            except Exception:
                # A single bad payload must not discard other valid captures
                # in the RPC batch. Retry separately to isolate failures.
                recovered = []
                for owner, received_value, context in zip(
                    selected, received, contexts, strict=True
                ):
                    try:
                        recovered.append(
                            waveform.receive_batch(
                                [received_value],
                                self.receivers[waveform_id],
                                [frame],
                                [context],
                            )[0]
                        )
                    except Exception as exc:
                        recovered.append(None)
                        results[owner] = self._invalid_result(
                            ids[owner], backend, "payload", exc,
                            decoded_headers[owner], header_metadata[owner]
                        )
            per_item_ms = (
                (time.perf_counter() - started) * 1000.0 / len(selected)
            )
            for owner, recovered_value in zip(selected, recovered, strict=True):
                if recovered_value is None:
                    continue
                metadata = recovered_value.metadata
                recovered_by_owner[owner] = recovered_value
                results[owner] = {
                    "valid": True,
                    "backend": str(backend),
                    "bundle_id": self.bundle.bundle_id,
                    "measurement_id": ids[owner],
                    "task_id": task_id,
                    "task_kind": self.bundle.task_kinds[task_id],
                    "sample_id": self.bundle.context_for_task(task_id).sample_id,
                    "sequence_id": decoded_headers[owner]["sequence_id"],
                    "session_id": decoded_headers[owner]["session_id"],
                    "waveform_id": waveform_id,
                    "waveform": waveform.name,
                    "esnr_db": compute_esnr(
                        self.bundle.encoded_for_task(task_id), recovered_value.symbols
                    ),
                    "equalizer": self.equalizer,
                    "processing_ms": float(per_item_ms),
                    **header_metadata[owner],
                    **{
                        key: metadata[key]
                        for key in (
                            "sync_idx",
                            "sync_peak",
                            "coarse_sync_idx",
                            "cfo_refinement_enabled",
                            "cfo_cp_skip",
                            "ffo_hz_coarse",
                            "ffo_hz",
                            "residual_cfo_mean_hz",
                            "residual_cfo_std_hz",
                        )
                        if key in metadata
                    },
                }
                repetitions = (
                    self.bundle.repetitions_for_task(task_id)
                    if hasattr(self.bundle, "repetitions_for_task")
                    else 1
                )
                if repetitions > 1:
                    original = np.asarray(
                        self.bundle.encoded_symbols_by_task[task_id], np.complex64
                    ).reshape(-1)
                    blocks = recovered_value.symbols.reshape(repetitions, original.size)
                    block_esnr = np.asarray(
                        [compute_esnr(original, block) for block in blocks],
                        np.float64,
                    )
                    results[owner].update(
                        {
                            "packed_block_count": int(repetitions),
                            "esnr_block_mean_db": float(np.mean(block_esnr)),
                            "esnr_block_median_db": float(np.median(block_esnr)),
                            "esnr_block_std_db": float(np.std(block_esnr)),
                        }
                    )
        if any(value is None for value in results):
            raise RuntimeError("one or more waveform headers were not dispatched")
        if decode_semantic:
          for task_id, model in enumerate(self.task_models):
            if model is None:
                continue
            owners = [
                index
                for index, recovered in enumerate(recovered_by_owner)
                if recovered is not None
                and results[index]["valid"]
                and results[index]["task_id"] == task_id
            ]
            if owners:
                task_kind = self.bundle.task_kinds[task_id]
                if task_kind == TASK_CSI_COMPRESSION:
                    decoder_metadata = self.bundle.decoder_metadata_for_task(task_id)
                    packed_sources = int(decoder_metadata.get("packed_sources", 1))
                    decode_all_sources = packed_sources > 1
                    target = (
                        np.asarray(self.bundle.targets_for_task(task_id))
                        if decode_all_sources
                        else self.bundle.target_for_task(task_id)
                    )
                    repetitions = (
                        self.bundle.repetitions_for_task(task_id)
                        if hasattr(self.bundle, "repetitions_for_task")
                        else 1
                    )
                    block_size = int(decoder_metadata["feedback_symbols"])
                    block_owners = []
                    block_recovered = []
                    for owner in owners:
                        symbols = np.asarray(
                            recovered_by_owner[owner].symbols, np.complex64
                        ).reshape(repetitions, block_size)
                        for block in symbols:
                            block_owners.append(owner)
                            block_recovered.append(
                                RecoveredSymbols(
                                    block.copy(),
                                    dict(recovered_by_owner[owner].metadata),
                                )
                            )
                    started = time.perf_counter()
                    predictions = []
                    # Repeated CSI packets within an OTA frame are decoded
                    # independently. Use bounded chunks so GPU memory does not
                    # depend on the RPC capture batch size.
                    for start in range(0, len(block_recovered), 64):
                        chunk = block_recovered[start : start + 64]
                        metadata = [dict(decoder_metadata) for _ in chunk]
                        decode = (
                            model.decode_all_sources_batch
                            if decode_all_sources
                            else model.decode_batch
                        )
                        predictions.extend(decode(chunk, metadata))
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    predictions_by_owner = {owner: [] for owner in owners}
                    for owner, prediction in zip(
                        block_owners, predictions, strict=True
                    ):
                        predictions_by_owner[owner].append(prediction)
                    for owner in owners:
                        if decode_all_sources:
                            source_pairs = [
                                (target[source_index], prediction[source_index])
                                for prediction in predictions_by_owner[owner]
                                for source_index in range(packed_sources)
                            ]
                        else:
                            source_pairs = [
                                (target, prediction)
                                for prediction in predictions_by_owner[owner]
                            ]
                        linear_nmse = np.asarray(
                            [compute_nmse(a, b, db=False) for a, b in source_pairs],
                            np.float64,
                        )
                        nmse_db = np.asarray(
                            [compute_nmse(a, b, db=True) for a, b in source_pairs],
                            np.float64,
                        )
                        mean_linear = float(np.mean(linear_nmse))
                        results[owner].update(
                            {
                                "nmse": mean_linear,
                                "nmse_db": float(
                                    10.0 * np.log10(max(mean_linear, 1e-12))
                                ),
                                "nmse_block_mean_db": float(np.mean(nmse_db)),
                                "nmse_block_median_db": float(np.median(nmse_db)),
                                "nmse_block_std_db": float(np.std(nmse_db)),
                                "csi_block_count": int(len(nmse_db)),
                                "csi_sources_per_packet": int(packed_sources),
                                "csi_packet_repetitions": int(repetitions),
                                "task_processing_ms": float(
                                    elapsed_ms / len(owners)
                                ),
                                "csi_processing_ms": float(
                                    elapsed_ms / len(owners)
                                ),
                            }
                        )
                elif task_kind == TASK_IMAGE_RECONSTRUCTION:
                    target = self.bundle.target_for_task(task_id)
                    started = time.perf_counter()
                    predictions = model.decode_batch(
                        [recovered_by_owner[index] for index in owners],
                        [
                            dict(self.bundle.decoder_metadata_for_task(task_id))
                            for _ in owners
                        ],
                    )
                    per_item_ms = (
                        (time.perf_counter() - started) * 1000.0 / len(owners)
                    )
                    for owner, prediction in zip(owners, predictions, strict=True):
                        results[owner].update(
                            {
                                "psnr_db": compute_psnr(target, prediction),
                                "ssim": compute_ssim(target, prediction),
                                "task_processing_ms": float(per_item_ms),
                                "semantic_processing_ms": float(per_item_ms),
                            }
                        )
                else:
                    raise ValueError(f"unsupported decoded OTA task: {task_kind!r}")
        return results

    def _invalid_result(
        self,
        measurement_id: int,
        backend: str,
        stage: str,
        exc: Exception,
        decoded_header: dict | None = None,
        header_metadata: dict | None = None,
    ) -> dict:
        return {
            "valid": False,
            "backend": str(backend),
            "bundle_id": self.bundle.bundle_id,
            "measurement_id": int(measurement_id),
            "task_kind": (decoded_header or {}).get("task_kind", self.task_kind),
            "sample_id": "unknown",
            "equalizer": self.equalizer,
            "failure_stage": str(stage),
            "error_type": type(exc).__name__,
            "error": str(exc),
            **(decoded_header or {}),
            **(header_metadata or {}),
        }


def load_any_usrp_bundle(path: str | Path):
    with np.load(Path(path), allow_pickle=False) as values:
        kind = str(_scalar(values, "bundle_kind")) if "bundle_kind" in values else "single"
    if kind == "multi_waveform":
        return load_multi_usrp_bundle(path)
    if kind == "combined_task_multi_waveform":
        return load_combined_usrp_bundle(path)
    from semantic_otfs.usrp_session import load_usrp_bundle

    return load_usrp_bundle(path)
