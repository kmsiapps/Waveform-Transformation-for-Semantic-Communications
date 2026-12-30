import unittest

import numpy as np

from semantic_otfs.receiver import Receiver
from semantic_otfs.types import EncodedPayload, ReceivedFrame, TrialContext
from semantic_otfs.waveforms import build_payload_waveform


def context():
    return TrialContext(
        trial_id=0,
        sample_id="sample",
        condition_id="condition",
        base_seed=1234,
        channel_seed=1235,
        noise_seed=1236,
        transform_seed=1237,
    )


class PayloadWaveformTest(unittest.TestCase):
    def test_all_waveforms_round_trip(self):
        rng = np.random.default_rng(42)
        symbols = (rng.normal(size=512) + 1j * rng.normal(size=512)).astype(np.complex64)
        for name in ("OFDM", "DFT-S-OFDM", "OTFS", "DUP"):
            with self.subTest(name=name):
                waveform = build_payload_waveform(name)
                frame = waveform.transmit(EncodedPayload(symbols), context())
                recovered = waveform.receive(
                    ReceivedFrame(frame.samples.copy()),
                    Receiver(),
                    frame,
                    context(),
                )
                np.testing.assert_allclose(recovered.symbols, symbols, atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
