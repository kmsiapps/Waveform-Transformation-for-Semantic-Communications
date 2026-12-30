"""Physical transport for Ettus USRP devices."""

from __future__ import annotations

import numpy as np

from semantic_otfs.transports.base import Transport
from semantic_otfs.types import ReceivedFrame


class USRPTransport(Transport):
    name = "usrp"

    def __init__(
        self,
        device_address: str,
        carrier_frequency_hz: float = 2.2e9,
        tx_gain_db: float = 0.0,
        rx_gain_db: float = 0.0,
    ):
        self.device_address = str(device_address)
        self.carrier_frequency_hz = float(carrier_frequency_hz)
        self.tx_gain_db = float(tx_gain_db)
        self.rx_gain_db = float(rx_gain_db)
        self._device = None

    def open(self) -> None:
        if self._device is not None:
            return
        try:
            import uhd
        except ImportError as exc:
            raise RuntimeError("USRP transport requires the Ettus UHD Python package") from exc
        self._device = uhd.usrp.MultiUSRP(self.device_address)

    def transmit(self, frame, context) -> ReceivedFrame:
        del context
        if self._device is None:
            raise RuntimeError("USRP transport is not open")
        from semantic_otfs.transports.uhd_backend import sendAndReceive

        samples = np.asarray(frame.samples, dtype=np.complex64)
        if samples.ndim == 1:
            samples = samples[:, None]
        received = sendAndReceive(
            self._device,
            samples.T.copy(),
            power=1.0,
            Fc=self.carrier_frequency_hz,
            Fs=frame.sample_rate_hz,
            Tx_gain=self.tx_gain_db,
            Rx_gain=self.rx_gain_db,
            tx_delay_samples=1000,
            rx_trailing_samples=1000,
        )
        return ReceivedFrame(
            samples=np.asarray(received.T, dtype=np.complex64),
            metadata={"transport": self.name},
        )

    def close(self) -> None:
        self._device = None

