"""Existing-runner adapter for compatible neural CSI feedback models."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from semantic_otfs.models.base import ModelAdapter
from semantic_otfs.types import EncodedPayload, RecoveredSymbols


class ADJSCCCsiCodec(ModelAdapter):
    """Expose a checkpoint's CSI encoder/decoder through payload symbols.

    AWGN is deliberately not applied here. During training it lives inside the
    differentiable model; during evaluation it is supplied by either
    ``SemanticAWGNWaveform`` or ``FramedMIMOWaveform`` and the existing channel
    benchmark.
    """

    name = "adjscc_csinet_plus"

    def __init__(self, checkpoint: str | Path, snr_db: float = 0.0):
        self.checkpoint = Path(checkpoint)
        self.snr_db = float(snr_db)
        self.model = None
        self.device = None

    def load(self, device: str | None = None) -> None:
        if self.model is not None:
            return
        import torch

        from models.csi_feedback import build_csi_feedback_model

        selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        architecture = state.get("model_architecture", "adjscc_csinet_plus")
        self.model = build_csi_feedback_model(architecture, state["model_config"])
        self.name = self.model.architecture_name
        self.model.load_state_dict(state["model_state_dict"])
        self.model.to(self.device).eval()

    def encode(self, model_input) -> EncodedPayload:
        return self.encode_batch([model_input])[0]

    def encode_batch(self, model_inputs) -> list[EncodedPayload]:
        import torch

        if self.model is None:
            raise RuntimeError("model is not loaded")
        values = np.stack(
            [np.asarray(value, dtype=np.complex64) for value in model_inputs]
        )
        csi = torch.as_tensor(values, device=self.device)
        snr = torch.full((csi.shape[0],), self.snr_db, device=self.device)
        with torch.inference_mode():
            symbols, rms = self.model.encode_csi(csi, snr)
        symbol_values = symbols.detach().cpu().numpy().astype(np.complex64)
        rms_values = rms.detach().cpu().numpy().reshape(-1)
        return [
            EncodedPayload(
                symbols=value.reshape(-1),
                metadata={
                    "csi_shape": list(values[index].shape),
                    "csi_rms": float(rms_values[index]),
                    "decoder_snr_db": self.snr_db,
                    "feedback_symbols": int(value.size),
                },
            )
            for index, value in enumerate(symbol_values)
        ]

    def decode(self, recovered: RecoveredSymbols, encoded_metadata: dict) -> np.ndarray:
        return self.decode_batch([recovered], [encoded_metadata])[0]

    def decode_batch(self, recovered_batch, encoded_metadata_batch) -> list[np.ndarray]:
        import torch

        if self.model is None:
            raise RuntimeError("model is not loaded")
        sizes = {int(metadata["feedback_symbols"]) for metadata in encoded_metadata_batch}
        shapes = {tuple(metadata["csi_shape"]) for metadata in encoded_metadata_batch}
        if len(sizes) != 1 or len(shapes) != 1:
            raise ValueError("one decoder batch must use a common CSI and feedback shape")
        symbol_values = np.stack(
            [
                np.asarray(value.symbols, dtype=np.complex64).reshape(next(iter(sizes)))
                for value in recovered_batch
            ]
        )
        symbols = torch.as_tensor(symbol_values, device=self.device)
        rms = torch.as_tensor(
            [float(value["csi_rms"]) for value in encoded_metadata_batch],
            device=self.device,
            dtype=symbols.real.dtype,
        ).reshape(-1, 1, 1)
        snr = torch.as_tensor(
            [float(value.get("decoder_snr_db", self.snr_db)) for value in encoded_metadata_batch],
            device=self.device,
            dtype=symbols.real.dtype,
        )
        with torch.inference_mode():
            csi = self.model.decode_symbols(symbols, rms, snr)
        output = csi.detach().cpu().numpy().astype(np.complex64)
        shape = next(iter(shapes))
        return [value.reshape(shape) for value in output]

    def close(self) -> None:
        self.model = None
        self.device = None


class PackedADJSCCCsiCodec(ModelAdapter):
    """Pack several independently encoded CSI samples into one symbol stream.

    The neural codec still operates on one CSI matrix at a time.  Only the
    resulting complex feedback symbols are concatenated, allowing a waveform
    transform to span a continuous multi-source packet without zero padding.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        snr_db: float = 0.0,
        *,
        sources_per_packet: int,
        model_batch_size: int = 32,
    ):
        if int(sources_per_packet) < 1:
            raise ValueError("sources_per_packet must be positive")
        if int(model_batch_size) < 1:
            raise ValueError("model_batch_size must be positive")
        self.base = ADJSCCCsiCodec(checkpoint, snr_db=snr_db)
        self.sources_per_packet = int(sources_per_packet)
        self.model_batch_size = int(model_batch_size)
        self.name = "packed_csi"

    def load(self, device: str | None = None) -> None:
        self.base.load(device)
        self.name = f"{self.base.name}_packed_{self.sources_per_packet}"

    def _encode_values(self, values) -> list[EncodedPayload]:
        output = []
        for start in range(0, len(values), self.model_batch_size):
            output.extend(
                self.base.encode_batch(values[start : start + self.model_batch_size])
            )
        return output

    def encode(self, model_input) -> EncodedPayload:
        return self.encode_batch([model_input])[0]

    def encode_batch(self, model_inputs) -> list[EncodedPayload]:
        packets = []
        target_indices = []
        for value in model_inputs:
            if not isinstance(value, dict) or "csi" not in value:
                raise ValueError("packed CSI model input must contain csi and target_index")
            packets.append(np.asarray(value["csi"], dtype=np.complex64))
            target_indices.append(int(value["target_index"]))
        for packet in packets:
            if packet.ndim != 3 or packet.shape[0] != self.sources_per_packet:
                raise ValueError(
                    "packed CSI input must have shape "
                    f"({self.sources_per_packet}, num_subcarriers, num_antennas); "
                    f"got {packet.shape}"
                )
        flat_inputs = [source for packet in packets for source in packet]
        encoded = self._encode_values(flat_inputs)
        output = []
        cursor = 0
        for packet, target_index in zip(packets, target_indices, strict=True):
            if not 0 <= target_index < self.sources_per_packet:
                raise ValueError(f"invalid packed target index: {target_index}")
            parts = encoded[cursor : cursor + self.sources_per_packet]
            cursor += self.sources_per_packet
            sizes = {int(part.symbols.size) for part in parts}
            if len(sizes) != 1:
                raise RuntimeError("packed sources produced different feedback sizes")
            output.append(
                EncodedPayload(
                    symbols=np.concatenate(
                        [np.asarray(part.symbols, dtype=np.complex64).reshape(-1) for part in parts]
                    ),
                    metadata={
                        "packed_sources": self.sources_per_packet,
                        "feedback_symbols_per_source": sizes.pop(),
                        "source_metadata": [part.metadata for part in parts],
                        "target_source_index": target_index,
                        "csi_shape": list(packet.shape),
                        "decoder_snr_db": self.base.snr_db,
                        "feedback_symbols": int(
                            sum(np.asarray(part.symbols).size for part in parts)
                        ),
                    },
                )
            )
        return output

    def decode(self, recovered: RecoveredSymbols, encoded_metadata: dict) -> np.ndarray:
        return self.decode_batch([recovered], [encoded_metadata])[0]

    def decode_all_sources_batch(
        self, recovered_batch, encoded_metadata_batch
    ) -> list[np.ndarray]:
        """Decode every CSI source carried by each packed symbol stream."""
        source_recovered = []
        source_metadata_flat = []
        packet_sizes = []
        for recovered, metadata in zip(
            recovered_batch, encoded_metadata_batch, strict=True
        ):
            sources = int(metadata["packed_sources"])
            symbols_per_source = int(metadata["feedback_symbols_per_source"])
            if sources != self.sources_per_packet:
                raise ValueError("packed source count changed between encode and decode")
            values = np.asarray(recovered.symbols, dtype=np.complex64).reshape(
                sources, symbols_per_source
            )
            source_metadata = list(metadata["source_metadata"])
            if len(source_metadata) != sources:
                raise ValueError("incomplete packed source metadata")
            packet_sizes.append(sources)
            source_recovered.extend(RecoveredSymbols(value) for value in values)
            source_metadata_flat.extend(source_metadata)

        decoded_flat = []
        for start in range(0, len(source_recovered), self.model_batch_size):
            decoded_flat.extend(
                self.base.decode_batch(
                    source_recovered[start : start + self.model_batch_size],
                    source_metadata_flat[start : start + self.model_batch_size],
                )
            )

        decoded_packets = []
        cursor = 0
        for sources in packet_sizes:
            decoded_packets.append(
                np.stack(
                    [
                        np.asarray(value, dtype=np.complex64)
                        for value in decoded_flat[cursor : cursor + sources]
                    ]
                )
            )
            cursor += sources
        return decoded_packets

    def decode_batch(self, recovered_batch, encoded_metadata_batch) -> list[np.ndarray]:
        target_recovered = []
        target_metadata = []
        for recovered, metadata in zip(
            recovered_batch, encoded_metadata_batch, strict=True
        ):
            sources = int(metadata["packed_sources"])
            symbols_per_source = int(metadata["feedback_symbols_per_source"])
            if sources != self.sources_per_packet:
                raise ValueError("packed source count changed between encode and decode")
            values = np.asarray(recovered.symbols, dtype=np.complex64).reshape(
                sources, symbols_per_source
            )
            source_metadata = list(metadata["source_metadata"])
            if len(source_metadata) != sources:
                raise ValueError("incomplete packed source metadata")
            target_index = int(metadata["target_source_index"])
            if not 0 <= target_index < sources:
                raise ValueError(f"invalid packed target index: {target_index}")
            target_recovered.append(RecoveredSymbols(values[target_index]))
            target_metadata.append(source_metadata[target_index])

        decoded = []
        for start in range(0, len(target_recovered), self.model_batch_size):
            decoded.extend(
                self.base.decode_batch(
                    target_recovered[start : start + self.model_batch_size],
                    target_metadata[start : start + self.model_batch_size],
                )
            )
        return [np.asarray(value, dtype=np.complex64) for value in decoded]

    def close(self) -> None:
        self.base.close()
