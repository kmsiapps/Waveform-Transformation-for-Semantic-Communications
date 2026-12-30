import unittest

import numpy as np

from semantic_otfs.channels.simple import (
    AWGNChannel,
    TappedChannel,
    apply_mimo_taps,
    apply_mimo_taps_batch,
)
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext, TxFrame


def context():
    return TrialContext(0, "sample", "condition", 1, 2, 3, 4)


class ChannelsTest(unittest.TestCase):
    def test_batched_fft_convolution_matches_scalar_convolution(self):
        rng = np.random.default_rng(17)
        samples = (
            rng.normal(size=(4, 48, 2)) + 1j * rng.normal(size=(4, 48, 2))
        ).astype(np.complex64)
        taps = (
            rng.normal(size=(4, 5, 3, 2))
            + 1j * rng.normal(size=(4, 5, 3, 2))
        ).astype(np.complex64)
        expected = np.stack(
            [
                apply_mimo_taps(sample, tap)
                for sample, tap in zip(samples, taps, strict=True)
            ]
        )
        actual = apply_mimo_taps_batch(samples, taps, device="numpy")
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_single_tap_is_identity(self):
        samples = np.array([1 + 1j, 2 - 1j], dtype=np.complex64)
        output = apply_mimo_taps(samples, np.ones((1, 1, 1), dtype=np.complex64))
        np.testing.assert_array_equal(output, samples)

    def test_tapped_transport_is_deterministic(self):
        channel = TappedChannel(np.array([1.0, 0.5], dtype=np.complex64), snr_db=20.0)
        transport = SimulationTransport(channel)
        frame = TxFrame(np.ones(32, dtype=np.complex64), sample_rate_hz=1.0)
        first = transport.transmit(frame, context())
        second = transport.transmit(frame, context())
        np.testing.assert_array_equal(first.samples, second.samples)

    def test_awgn_channel_records_truth(self):
        frame = TxFrame(np.ones(32, dtype=np.complex64), sample_rate_hz=1.0)
        received = SimulationTransport(AWGNChannel(10.0)).transmit(frame, context())
        self.assertEqual(received.channel_truth.metadata["snr_db"], 10.0)


if __name__ == "__main__":
    unittest.main()
