"""Shared bundle and receive pipeline for simulated and physical USRP samples.

The hardware-facing programs only move complex samples.  This module keeps the
actual PHY receive path identical for simulation, dummy captures, and USRP
captures by converting every source into :class:`ReceivedFrame` and invoking
the existing waveform/receiver implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Iterable

import numpy as np

from semantic_otfs.metrics import compute_esnr
from semantic_otfs.receiver import Receiver
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import (
    EncodedPayload,
    ReceivedFrame,
    TrialContext,
    TxFrame,
)
from semantic_otfs.waveforms import FramedMIMOWaveform


BUNDLE_SCHEMA_VERSION = 1


def _scalar(values, name: str):
    value = values[name]
    if np.asarray(value).size != 1:
        raise ValueError(f"bundle field {name!r} must be scalar")
    return np.asarray(value).reshape(()).item()


def _bundle_digest(
    tx_samples: np.ndarray,
    encoded_symbols: np.ndarray,
    preset: str,
    model_snr_db: int,
    scs_khz: int,
    transform_seed: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(tx_samples).view(np.uint8))
    digest.update(np.ascontiguousarray(encoded_symbols).view(np.uint8))
    digest.update(
        f"{preset}|{model_snr_db}|{scs_khz}|{transform_seed}".encode("utf-8")
    )
    return digest.hexdigest()[:20]


@dataclass(frozen=True)
class USRPSessionBundle:
    """Everything needed to transmit and recover one deterministic frame."""

    bundle_id: str
    waveform: FramedMIMOWaveform
    tx_frame: TxFrame
    context: TrialContext
    encoded_symbols: np.ndarray
    source_image_u8: np.ndarray | None
    carrier_frequency_hz: float
    guard_samples: int
    digital_scale: float

    @property
    def tx_samples(self) -> np.ndarray:
        """Return host/UHD-oriented samples shaped ``[tx_port, time]``."""

        return np.asarray(self.tx_frame.samples, dtype=np.complex64).T.copy()

    @property
    def frame_samples(self) -> int:
        return int(self.tx_samples.shape[1])

    @property
    def tx_period_samples(self) -> int:
        return int(self.guard_samples + self.frame_samples)

    @property
    def capture_samples(self) -> int:
        # From any point in a repeated [guard, frame] stream, this contains one
        # complete frame plus a small search margin.
        margin = max(256, self.guard_samples // 4)
        return int(self.tx_period_samples + self.frame_samples + margin)


def save_usrp_bundle(
    path: str | Path,
    waveform: FramedMIMOWaveform,
    tx_frame: TxFrame,
    encoded: EncodedPayload,
    context: TrialContext,
    *,
    carrier_frequency_hz: float = 2.2e9,
    guard_samples: int | None = None,
    digital_scale: float = 0.1,
    source_image_u8: np.ndarray | None = None,
) -> Path:
    """Write a pickle-free NPZ that both standalone hosts can inspect."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tx_samples = np.asarray(tx_frame.samples, dtype=np.complex64).T.copy()
    if tx_samples.ndim != 2 or tx_samples.shape[0] != waveform.layout.ports:
        raise ValueError("transmit samples must have shape [waveform ports, time]")
    encoded_symbols = np.asarray(encoded.symbols, dtype=np.complex64).reshape(-1)
    if guard_samples is None:
        guard_samples = int(round(0.002 * tx_frame.sample_rate_hz))
    guard_samples = int(guard_samples)
    if guard_samples < 0:
        raise ValueError("guard_samples must be non-negative")
    digital_scale = float(digital_scale)
    if not 0.0 < digital_scale <= 1.0:
        raise ValueError("digital_scale must be in (0, 1]")

    metadata = tx_frame.metadata
    permutation = np.asarray(metadata["permutation"], dtype=np.int32)
    square_side = metadata.get("square_side")
    square_side_value = -1 if square_side is None else int(square_side)
    source = (
        np.empty((0,), dtype=np.uint8)
        if source_image_u8 is None
        else np.asarray(source_image_u8, dtype=np.uint8)
    )
    bundle_id = _bundle_digest(
        tx_samples,
        encoded_symbols,
        waveform.name,
        waveform.model_snr_db,
        waveform.layout.numerology.scs_khz,
        context.transform_seed,
    )
    period_samples = guard_samples + tx_samples.shape[1]
    capture_samples = period_samples + tx_samples.shape[1] + max(
        256, guard_samples // 4
    )

    np.savez_compressed(
        path,
        schema_version=np.asarray(BUNDLE_SCHEMA_VERSION, dtype=np.int32),
        bundle_id=np.asarray(bundle_id),
        tx_samples=tx_samples,
        resource_grid=np.asarray(tx_frame.resource_grid, dtype=np.complex64),
        encoded_symbols=encoded_symbols,
        source_image_u8=source,
        sync_reference=np.asarray(waveform.reference, dtype=np.complex64),
        dmrs=np.asarray(waveform.dmrs, dtype=np.complex64),
        dmrs_symbol=np.asarray(waveform.dmrs_symbol, dtype=np.int32),
        preset=np.asarray(waveform.name),
        model_snr_db=np.asarray(waveform.model_snr_db, dtype=np.int32),
        scs_khz=np.asarray(
            waveform.layout.numerology.scs_khz, dtype=np.int32
        ),
        sample_rate_hz=np.asarray(tx_frame.sample_rate_hz, dtype=np.float64),
        carrier_frequency_hz=np.asarray(carrier_frequency_hz, dtype=np.float64),
        guard_samples=np.asarray(guard_samples, dtype=np.int64),
        frame_samples=np.asarray(tx_samples.shape[1], dtype=np.int64),
        tx_period_samples=np.asarray(period_samples, dtype=np.int64),
        capture_samples=np.asarray(capture_samples, dtype=np.int64),
        digital_scale=np.asarray(digital_scale, dtype=np.float32),
        payload_size=np.asarray(metadata["payload_size"], dtype=np.int64),
        padding=np.asarray(metadata["padding"], dtype=np.int64),
        payload_scale=np.asarray(metadata["payload_scale"], dtype=np.float64),
        permutation=permutation,
        square_side=np.asarray(square_side_value, dtype=np.int64),
        transformed_size=np.asarray(metadata["transformed_size"], dtype=np.int64),
        latent_shape=np.asarray(
            encoded.metadata.get("latent_shape", [encoded_symbols.size]),
            dtype=np.int64,
        ),
        trial_id=np.asarray(context.trial_id, dtype=np.int64),
        sample_id=np.asarray(context.sample_id),
        condition_id=np.asarray(context.condition_id),
        base_seed=np.asarray(context.base_seed, dtype=np.int64),
        channel_seed=np.asarray(context.channel_seed, dtype=np.int64),
        noise_seed=np.asarray(context.noise_seed, dtype=np.int64),
        transform_seed=np.asarray(context.transform_seed, dtype=np.int64),
    )
    return path


def load_usrp_bundle(path: str | Path) -> USRPSessionBundle:
    """Load and validate a bundle without enabling NumPy pickle support."""

    with np.load(Path(path), allow_pickle=False) as values:
        version = int(_scalar(values, "schema_version"))
        if version != BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported USRP bundle schema {version}; "
                f"expected {BUNDLE_SCHEMA_VERSION}"
            )
        preset = str(_scalar(values, "preset"))
        model_snr_db = int(_scalar(values, "model_snr_db"))
        scs_khz = int(_scalar(values, "scs_khz"))
        waveform = FramedMIMOWaveform(preset, model_snr_db, scs_khz)
        tx_samples = np.asarray(values["tx_samples"], dtype=np.complex64)
        if tx_samples.ndim != 2 or tx_samples.shape[0] != waveform.layout.ports:
            raise ValueError(
                f"tx_samples must be [{waveform.layout.ports}, time], "
                f"got {tx_samples.shape}"
            )
        frame_samples = int(_scalar(values, "frame_samples"))
        if tx_samples.shape[1] != frame_samples:
            raise ValueError("bundle frame_samples does not match tx_samples")
        if frame_samples != waveform.layout.frame_samples:
            raise ValueError("bundle frame length does not match current waveform")
        np.testing.assert_allclose(
            values["sync_reference"], waveform.reference, rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(values["dmrs"], waveform.dmrs, rtol=0.0, atol=0.0)

        square_side = int(_scalar(values, "square_side"))
        metadata = {
            "preset": preset,
            "payload_size": int(_scalar(values, "payload_size")),
            "padding": int(_scalar(values, "padding")),
            "payload_scale": float(_scalar(values, "payload_scale")),
            "permutation": np.asarray(values["permutation"], dtype=np.int32),
            "square_side": None if square_side < 0 else square_side,
            "transformed_size": int(_scalar(values, "transformed_size")),
        }
        tx_frame = TxFrame(
            samples=tx_samples.T.copy(),
            sample_rate_hz=float(_scalar(values, "sample_rate_hz")),
            resource_grid=np.asarray(values["resource_grid"], dtype=np.complex64),
            metadata=metadata,
        )
        context = TrialContext(
            trial_id=int(_scalar(values, "trial_id")),
            sample_id=str(_scalar(values, "sample_id")),
            condition_id=str(_scalar(values, "condition_id")),
            base_seed=int(_scalar(values, "base_seed")),
            channel_seed=int(_scalar(values, "channel_seed")),
            noise_seed=int(_scalar(values, "noise_seed")),
            transform_seed=int(_scalar(values, "transform_seed")),
        )
        encoded_symbols = np.asarray(
            values["encoded_symbols"], dtype=np.complex64
        ).reshape(-1)
        expected_id = _bundle_digest(
            tx_samples,
            encoded_symbols,
            preset,
            model_snr_db,
            scs_khz,
            context.transform_seed,
        )
        bundle_id = str(_scalar(values, "bundle_id"))
        if bundle_id != expected_id:
            raise ValueError("USRP bundle hash mismatch")
        source = np.asarray(values["source_image_u8"], dtype=np.uint8)
        return USRPSessionBundle(
            bundle_id=bundle_id,
            waveform=waveform,
            tx_frame=tx_frame,
            context=context,
            encoded_symbols=encoded_symbols,
            source_image_u8=None if source.size == 0 else source,
            carrier_frequency_hz=float(_scalar(values, "carrier_frequency_hz")),
            guard_samples=int(_scalar(values, "guard_samples")),
            digital_scale=float(_scalar(values, "digital_scale")),
        )


def create_dummy_usrp_bundle(
    path: str | Path,
    *,
    preset: str = "raw",
    model_snr_db: int = 10,
    scs_khz: int = 15,
    payload_symbols: int = 16384,
    seed: int = 1234,
) -> Path:
    """Create a deterministic model-free bundle for protocol/hardware tests."""

    rng = np.random.default_rng(seed)
    symbols = (
        rng.normal(size=payload_symbols) + 1j * rng.normal(size=payload_symbols)
    ).astype(np.complex64)
    encoded = EncodedPayload(
        symbols=symbols,
        metadata={"latent_shape": [payload_symbols]},
    )
    context = TrialContext(
        trial_id=0,
        sample_id="dummy",
        condition_id=f"dummy/{preset}",
        base_seed=seed,
        channel_seed=seed + 1,
        noise_seed=seed + 2,
        transform_seed=seed,
    )
    waveform = FramedMIMOWaveform(preset, model_snr_db, scs_khz)
    frame = waveform.transmit(encoded, context)
    return save_usrp_bundle(path, waveform, frame, encoded, context)


class MeasurementEngine:
    """One common receive engine for simulations and captured USRP samples."""

    def __init__(
        self,
        bundle: USRPSessionBundle,
        *,
        equalizer: str = "ZF",
        device: str = "numpy",
        remove_dc: bool = True,
    ):
        self.bundle = bundle
        self.receiver = Receiver(
            layout=bundle.waveform.layout,
            equalizer=equalizer,
            device=device,
        )
        self.equalizer = str(equalizer).upper()
        self.remove_dc = bool(remove_dc)

    def _context(self, measurement_id: int, snr_db: float | None = None):
        base = self.bundle.context
        metadata = {} if snr_db is None else {"snr_db": float(snr_db)}
        return TrialContext(
            trial_id=int(measurement_id),
            sample_id=base.sample_id,
            condition_id=base.condition_id,
            base_seed=base.base_seed,
            channel_seed=base.channel_seed + int(measurement_id),
            noise_seed=base.noise_seed + int(measurement_id),
            transform_seed=base.transform_seed,
            metadata=metadata,
        )

    def _measure_received_batch(
        self,
        received_batch: Iterable[ReceivedFrame],
        measurement_ids: Iterable[int],
        *,
        backend: str,
    ) -> list[dict]:
        received_values = list(received_batch)
        ids = [int(value) for value in measurement_ids]
        if len(received_values) != len(ids):
            raise ValueError("received batch and measurement IDs differ in length")
        contexts = [self._context(value) for value in ids]
        started = time.perf_counter()
        recovered = self.bundle.waveform.receive_batch(
            received_values,
            self.receiver,
            [self.bundle.tx_frame] * len(received_values),
            contexts,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        per_item_ms = elapsed_ms / max(len(recovered), 1)
        output = []
        for measurement_id, value in zip(ids, recovered, strict=True):
            metadata = dict(value.metadata)
            output.append(
                {
                    "backend": str(backend),
                    "bundle_id": self.bundle.bundle_id,
                    "measurement_id": measurement_id,
                    "esnr_db": compute_esnr(
                        self.bundle.encoded_symbols, value.symbols
                    ),
                    "equalizer": self.equalizer,
                    "processing_ms": float(per_item_ms),
                    **{
                        key: metadata[key]
                        for key in (
                            "sync_idx",
                            "sync_peak",
                            "coarse_sync_idx",
                            "ffo_hz_coarse",
                            "ffo_hz",
                            "residual_cfo_mean_hz",
                            "residual_cfo_std_hz",
                        )
                        if key in metadata
                    },
                }
            )
        return output

    def measure_captures(
        self,
        captures: np.ndarray,
        measurement_ids: Iterable[int],
        *,
        backend: str = "usrp",
    ) -> list[dict]:
        """Measure captures shaped ``[batch, rx_port, time]``."""

        values = np.asarray(captures, dtype=np.complex64)
        if values.ndim == 2:
            values = values[None, ...]
        ports = self.bundle.waveform.layout.ports
        if values.ndim != 3 or values.shape[1] != ports:
            raise ValueError(f"captures must have shape [batch,{ports},time]")
        if values.shape[2] < self.bundle.frame_samples:
            raise ValueError("capture is shorter than one transmit frame")
        if self.remove_dc:
            values = values - np.mean(values, axis=-1, keepdims=True)
        received = [
            ReceivedFrame(
                samples=value.T.copy(),
                metadata={"transport": str(backend)},
            )
            for value in values
        ]
        return self._measure_received_batch(
            received, measurement_ids, backend=backend
        )

    def measure_simulation(
        self,
        transport: SimulationTransport,
        measurement_ids: Iterable[int],
        *,
        snr_db: float,
    ) -> list[dict]:
        """Run a SimulationTransport through the exact same receive engine."""

        ids = [int(value) for value in measurement_ids]
        contexts = [self._context(value, snr_db) for value in ids]
        received = transport.transmit_batch(
            [self.bundle.tx_frame] * len(contexts), contexts
        )
        return self._measure_received_batch(
            received, ids, backend=f"simulation:{transport.channel.name}"
        )
