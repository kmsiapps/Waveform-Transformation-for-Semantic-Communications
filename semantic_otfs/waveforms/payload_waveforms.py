"""Class adapters for the payload-only waveform implementation from Magazine.

These classes cover invertible waveform/statistics experiments.  The existing
pilot-framed MIMO experiment is migrated separately so its historical numerics
remain unchanged.
"""

from __future__ import annotations

from semantic_otfs.types import EncodedPayload, ReceivedFrame, RecoveredSymbols, TrialContext, TxFrame
from semantic_otfs.waveforms.base import Waveform
from semantic_otfs.waveforms.payload import (
    WaveformConfig,
    payload_to_tx_waveform,
    recover_payload_from_waveform,
)


class PayloadWaveform(Waveform):
    def __init__(self, config: WaveformConfig, sample_rate_hz: float = 1.92e6):
        self.config = config
        self.name = config.name
        self.sample_rate_hz = float(sample_rate_hz)

    def transmit(self, payload: EncodedPayload, context: TrialContext) -> TxFrame:
        state = payload_to_tx_waveform(
            payload.symbols,
            self.config,
            base_seed=context.transform_seed,
        )
        return TxFrame(
            samples=state["waveform"],
            sample_rate_hz=self.sample_rate_hz,
            metadata={"payload_waveform_state": state, "waveform": self.config.to_dict()},
        )

    def receive(
        self,
        received: ReceivedFrame,
        receiver,
        tx_frame: TxFrame,
        context: TrialContext,
    ) -> RecoveredSymbols:
        del context
        samples = receiver.synchronize(
            received.samples,
            sync_reference=tx_frame.metadata.get("sync_reference"),
        )
        samples = receiver.compensate_cfo(samples, metadata=tx_frame.metadata)
        state = tx_frame.metadata["payload_waveform_state"]
        symbols = recover_payload_from_waveform(samples, state)
        return RecoveredSymbols(symbols=symbols, metadata={"waveform": self.name})


_PAYLOAD_WAVEFORM_CONFIGS = {
    "OFDM": WaveformConfig(name="OFDM", baseband_mod="OFDM", op_order="", use_square_grid=False),
    "DFT-S-OFDM": WaveformConfig(
        name="DFT-S-OFDM",
        baseband_mod="DFT_S_OFDM",
        op_order="U",
        use_square_grid=False,
    ),
    "OTFS": WaveformConfig(name="OTFS", baseband_mod="SFFT", op_order="U", use_square_grid=True),
    "DUP": WaveformConfig(name="DUP", baseband_mod="SFFT", op_order="DUP", use_square_grid=True),
}


def build_payload_waveform(name: str, sample_rate_hz: float = 1.92e6) -> PayloadWaveform:
    try:
        config = _PAYLOAD_WAVEFORM_CONFIGS[str(name)]
    except KeyError as exc:
        raise KeyError(f"unknown payload waveform {name!r}; available={sorted(_PAYLOAD_WAVEFORM_CONFIGS)}") from exc
    return PayloadWaveform(config=config, sample_rate_hz=sample_rate_hz)
