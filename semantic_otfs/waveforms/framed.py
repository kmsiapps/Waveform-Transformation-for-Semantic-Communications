"""One framed MIMO waveform class for all paper transform presets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from semantic_otfs.types import EncodedPayload, ReceivedFrame, RecoveredSymbols, TrialContext, TxFrame
from semantic_otfs.waveforms.base import Waveform
from semantic_otfs.waveforms.framing import (
    apply_payload_block_offsets,
    apply_resource_dft_spreading,
    build_resource_grid,
    extract_payload,
    insert_payload,
    modulate,
    payload_indices,
    sync_reference,
    WOLA_WINDOW_LEN,
)
from semantic_otfs.waveforms.numerology import FrameLayout, OFDMNumerology
from semantic_otfs.waveforms.transforms import apply_transform_sequence


@dataclass(frozen=True)
class TransformPreset:
    name: str
    baseband_mod: str
    op_order: str
    use_square_grid: bool = True
    tx_shaping: str = "OFDM"
    resource_dft_spreading: bool = False


PRESETS = {
    "raw": TransformPreset("raw", "OFDM", ""),
    "D": TransformPreset("D", "OFDM", "D"),
    "P": TransformPreset("P", "OFDM", "P"),
    "U": TransformPreset("U", "SFFT", "U"),
    "UP": TransformPreset("UP", "SFFT", "UP"),
    "DUP": TransformPreset("DUP", "SFFT", "DUP"),
    "DFT-S-OFDM": TransformPreset(
        "DFT-S-OFDM",
        "OFDM",
        "",
        use_square_grid=False,
        resource_dft_spreading=True,
    ),
    "Tx-WOLA OFDM": TransformPreset(
        "Tx-WOLA OFDM", "OFDM", "", use_square_grid=False, tx_shaping="WOLA"
    ),
    "Tx-f-OFDM": TransformPreset(
        "Tx-f-OFDM", "OFDM", "", use_square_grid=False, tx_shaping="FOFDM"
    ),
}


class FramedMIMOWaveform(Waveform):
    """Pilot-framed OFDM carrying raw or transformed semantic symbols."""

    def __init__(
        self,
        preset: str,
        model_snr_db: int,
        scs_khz: int = 15,
        *,
        layout: FrameLayout | None = None,
        fill_padding: bool = False,
    ):
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose {tuple(PRESETS)}")
        self.preset = PRESETS[preset]
        self.name = self.preset.name
        self.model_snr_db = int(model_snr_db)
        self.layout = (
            FrameLayout(numerology=OFDMNumerology(scs_khz=scs_khz))
            if layout is None
            else layout
        )
        if self.layout.numerology.scs_khz != int(scs_khz):
            raise ValueError("layout and scs_khz use different numerologies")
        self.fill_padding = bool(fill_padding)
        self.resource_grid, self.data_mask, self.dmrs, self.dmrs_symbol = build_resource_grid(self.layout)
        self.indices = payload_indices(self.data_mask)
        self.reference = sync_reference(
            self.resource_grid, self.layout, self.preset.tx_shaping
        )

    def _transform_config(self):
        return {
            "encoding_snr": self.model_snr_db,
            "pilot_power": self.layout.pilot_power,
            "baseband_mod": self.preset.baseband_mod,
            "op_order": self.preset.op_order,
            "use_square_grid": self.preset.use_square_grid,
        }

    def transmit(
        self,
        payload: EncodedPayload,
        context: TrialContext,
        *,
        transform_block_size: int | None = None,
        resource_block_offsets: np.ndarray | None = None,
    ) -> TxFrame:
        symbols = np.asarray(payload.symbols, dtype=np.complex64).reshape(-1)
        scale = np.sqrt(max(float(np.mean(np.abs(symbols) ** 2)), 1e-12))
        normalized = (symbols / scale).astype(np.complex64)
        subcarriers = self.layout.numerology.subcarriers
        padding = (subcarriers - normalized.size % subcarriers) % subcarriers
        padded = np.pad(normalized, (0, padding)).astype(np.complex64)
        if self.fill_padding and padding:
            # Compact OTA frames use deterministic unit-power filler instead
            # of zero padding. It is discarded after the inverse transform and
            # does not rotate, scramble, or combine the semantic symbols.
            padded[-padding:] = np.complex64(1.0 + 0.0j)
        block_size = None if transform_block_size is None else int(transform_block_size)
        if block_size is not None and (
            block_size <= 0 or padded.size % block_size != 0
        ):
            raise ValueError("transform block size must divide the padded payload")
        permutation = np.arange(
            symbols.size if block_size is None else block_size, dtype=np.int32
        )
        np.random.default_rng(context.transform_seed).shuffle(permutation)
        if block_size is None:
            transformed, square_side = apply_transform_sequence(
                padded,
                self._transform_config(),
                permutation,
                context.transform_seed,
            )
        else:
            transformed_blocks = []
            square_side = None
            for block in padded.reshape(-1, block_size):
                transformed_block, block_square_side = apply_transform_sequence(
                    block,
                    self._transform_config(),
                    permutation,
                    context.transform_seed,
                )
                if square_side is None:
                    square_side = block_square_side
                elif square_side != block_square_side:
                    raise RuntimeError("block transforms produced different shapes")
                transformed_blocks.append(transformed_block)
            transformed = np.concatenate(transformed_blocks).astype(np.complex64)
        grid = insert_payload(self.resource_grid, self.indices, transformed)
        if self.preset.resource_dft_spreading:
            grid = apply_resource_dft_spreading(grid, self.data_mask)
        resource_offsets = (
            np.empty((0,), dtype=np.int64)
            if resource_block_offsets is None
            else np.asarray(resource_block_offsets, dtype=np.int64).reshape(-1)
        )
        if resource_offsets.size:
            if (
                block_size is None
                or transformed.size != block_size * resource_offsets.size
            ):
                raise ValueError(
                    "resource block offsets must match all transformed payload blocks"
                )
            grid = apply_payload_block_offsets(
                grid,
                self.indices,
                block_size,
                resource_offsets,
            )
        return TxFrame(
            samples=modulate(grid, self.layout, self.preset.tx_shaping).T,
            sample_rate_hz=self.layout.numerology.sampling_rate_hz,
            resource_grid=grid,
            metadata={
                "preset": self.name,
                "payload_size": int(symbols.size),
                "padding": int(padding),
                "payload_scale": float(scale),
                "permutation": permutation,
                "square_side": square_side,
                "transformed_size": int(transformed.size),
                "transform_block_size": block_size,
                "resource_block_offsets": resource_offsets.astype(np.int64),
            },
        )

    def receive(self, received: ReceivedFrame, receiver, tx_frame: TxFrame, context: TrialContext) -> RecoveredSymbols:
        synchronized = receiver.synchronize(
            np.asarray(received.samples).T,
            sync_reference=self.reference,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
            cfo_cp_skip=(
                WOLA_WINDOW_LEN if self.preset.tx_shaping == "WOLA" else 0
            ),
        )
        if isinstance(synchronized, tuple):
            received_grid, sync_metadata = synchronized
        else:
            from semantic_otfs.waveforms.framing import demodulate

            received_grid = demodulate(synchronized, self.layout)
            sync_metadata = {}
        received_grid = receiver.add_resource_grid_noise(
            received_grid, tx_frame.resource_grid, context
        )
        channel = receiver.estimate_channel(
            received_grid,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
            channel_truth=received.channel_truth,
        )
        detected = receiver.detect(
            received_grid,
            channel,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
        )
        if isinstance(detected, tuple):
            equalized_grid, detection_metadata = detected
        else:
            equalized_grid, detection_metadata = detected, {}
        return self.recover_equalized_grid(
            equalized_grid,
            tx_frame,
            context,
            metadata={**sync_metadata, **detection_metadata},
        )

    def recover_equalized_grid(
        self,
        equalized_grid,
        tx_frame: TxFrame,
        context: TrialContext,
        metadata=None,
    ) -> RecoveredSymbols:
        """Invert framing/transforms after detection (also used by diagnostics)."""
        resource_offsets = np.asarray(
            tx_frame.metadata.get("resource_block_offsets", ()), dtype=np.int64
        ).reshape(-1)
        if resource_offsets.size:
            block_size = tx_frame.metadata.get("transform_block_size")
            if block_size is None:
                raise ValueError("resource block offsets have no block size")
            equalized_grid = apply_payload_block_offsets(
                equalized_grid,
                self.indices,
                int(block_size),
                resource_offsets,
                inverse=True,
            )
        if self.preset.resource_dft_spreading:
            equalized_grid = apply_resource_dft_spreading(
                equalized_grid, self.data_mask, inverse=True
            )
        transformed = extract_payload(
            equalized_grid,
            self.indices,
            tx_frame.metadata["transformed_size"],
        )
        block_size = tx_frame.metadata.get("transform_block_size")
        if block_size is None:
            symbols, _ = apply_transform_sequence(
                transformed,
                self._transform_config(),
                tx_frame.metadata["permutation"],
                context.transform_seed,
                inverse=True,
                sqr_len=tx_frame.metadata["square_side"],
            )
        else:
            recovered_blocks = [
                apply_transform_sequence(
                    block,
                    self._transform_config(),
                    tx_frame.metadata["permutation"],
                    context.transform_seed,
                    inverse=True,
                    sqr_len=tx_frame.metadata["square_side"],
                )[0]
                for block in transformed.reshape(-1, int(block_size))
            ]
            symbols = np.concatenate(recovered_blocks).astype(np.complex64)
        if tx_frame.metadata["padding"]:
            symbols = symbols[: -tx_frame.metadata["padding"]]
        symbols = symbols[: tx_frame.metadata["payload_size"]]
        symbols *= np.sqrt(self.layout.pilot_power)
        symbols *= tx_frame.metadata["payload_scale"]
        return RecoveredSymbols(
            symbols=symbols.astype(np.complex64),
            metadata=dict(metadata or {}),
        )

    def receive_batch(self, received_batch, receiver, tx_frames, contexts):
        samples = np.stack(
            [np.asarray(received.samples).T for received in received_batch]
        )
        synchronized = receiver.synchronize_batch(
            samples,
            sync_reference=self.reference,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
            cfo_cp_skip=(
                WOLA_WINDOW_LEN if self.preset.tx_shaping == "WOLA" else 0
            ),
        )
        if isinstance(synchronized, tuple):
            received_grids, sync_metadata = synchronized
        else:
            from semantic_otfs.waveforms.framing import demodulate_batch

            received_grids = demodulate_batch(synchronized, self.layout)
            sync_metadata = [{} for _ in received_batch]
        received_grids = receiver.add_resource_grid_noise_batch(
            received_grids,
            [frame.resource_grid for frame in tx_frames],
            contexts,
        )
        channels = receiver.estimate_channel_batch(
            received_grids,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
            channel_truth=[value.channel_truth for value in received_batch],
        )
        detected = receiver.detect_batch(
            received_grids,
            channels,
            dmrs=self.dmrs,
            dmrs_symbol=self.dmrs_symbol,
        )
        if isinstance(detected, tuple):
            equalized_grids, detection_metadata = detected
        else:
            equalized_grids = detected
            detection_metadata = [{} for _ in received_batch]

        output = []
        for equalized_grid, tx_frame, context, sync_meta, detection_meta in zip(
            equalized_grids,
            tx_frames,
            contexts,
            sync_metadata,
            detection_metadata,
            strict=True,
        ):
            output.append(
                self.recover_equalized_grid(
                    equalized_grid,
                    tx_frame,
                    context,
                    metadata={**sync_meta, **detection_meta},
                )
            )
        return output
