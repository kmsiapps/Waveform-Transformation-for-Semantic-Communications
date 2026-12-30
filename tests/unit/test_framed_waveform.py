import unittest

import numpy as np

from semantic_otfs.receiver import Receiver
from semantic_otfs.types import EncodedPayload, ReceivedFrame, TrialContext
from semantic_otfs.waveforms.framed import FramedMIMOWaveform, PRESETS
from semantic_otfs.waveforms.framing import apply_resource_dft_spreading


class FramedWaveformTest(unittest.TestCase):
    def test_packed_k32_payload_uses_no_padding(self):
        rng = np.random.default_rng(17)
        symbols = (
            rng.normal(size=9 * 32) + 1j * rng.normal(size=9 * 32)
        ).astype(np.complex64)
        context = TrialContext(0, "packet", "packet", 1, 2, 3, 1234)
        waveform = FramedMIMOWaveform("U", model_snr_db=10)
        frame = waveform.transmit(EncodedPayload(symbols), context)
        self.assertEqual(frame.metadata["payload_size"], 288)
        self.assertEqual(frame.metadata["padding"], 0)
        self.assertEqual(frame.metadata["transformed_size"], 288)
        self.assertEqual(frame.metadata["square_side"], 16)

    def test_all_paper_presets_build_the_same_frame_shape(self):
        rng = np.random.default_rng(1)
        payload = EncodedPayload(
            (rng.normal(size=1024) + 1j * rng.normal(size=1024)).astype(np.complex64)
        )
        context = TrialContext(0, "x", "x", 1, 2, 3, 1234)
        shapes = set()
        for name in PRESETS:
            waveform = FramedMIMOWaveform(name, model_snr_db=10)
            frame = waveform.transmit(payload, context)
            shapes.add(frame.samples.shape)
            self.assertEqual(frame.sample_rate_hz, 1.92e6)
        self.assertEqual(len(shapes), 1)

    def test_noiseless_perfect_grid_roundtrip(self):
        rng = np.random.default_rng(7)
        symbols = (rng.normal(size=1024) + 1j * rng.normal(size=1024)).astype(np.complex64)
        context = TrialContext(0, "x", "x", 1, 2, 3, 1234)
        for name in PRESETS:
            with self.subTest(name=name):
                waveform = FramedMIMOWaveform(name, model_snr_db=10)
                frame = waveform.transmit(EncodedPayload(symbols), context)
                receiver = Receiver(
                    synchronize_fn=lambda samples, **kwargs: (frame.resource_grid, {}),
                    estimate_channel_fn=lambda grid, **kwargs: None,
                    detect_fn=lambda grid, channel, **kwargs: grid,
                )
                recovered = waveform.receive(
                    ReceivedFrame(frame.samples.copy()), receiver, frame, context
                )
                np.testing.assert_allclose(
                    recovered.symbols, symbols, rtol=2e-6, atol=2e-6
                )

    def test_common_resource_offsets_roundtrip_for_all_presets(self):
        rng = np.random.default_rng(19)
        block_size = 288
        offsets = np.asarray([0, 33, 64, 97], np.int64)
        symbols = (
            rng.normal(size=block_size * len(offsets))
            + 1j * rng.normal(size=block_size * len(offsets))
        ).astype(np.complex64)
        context = TrialContext(0, "offset", "offset", 1, 2, 3, 1234)
        for name in PRESETS:
            with self.subTest(name=name):
                waveform = FramedMIMOWaveform(name, model_snr_db=10)
                frame = waveform.transmit(
                    EncodedPayload(symbols),
                    context,
                    transform_block_size=block_size,
                    resource_block_offsets=offsets,
                )
                recovered = waveform.recover_equalized_grid(
                    frame.resource_grid.copy(), frame, context
                )
                np.testing.assert_allclose(
                    recovered.symbols, symbols, rtol=3e-6, atol=3e-6
                )

    def test_conventional_baselines_change_the_intended_tx_stage(self):
        rng = np.random.default_rng(11)
        symbols = (
            rng.normal(size=4096) + 1j * rng.normal(size=4096)
        ).astype(np.complex64)
        payload = EncodedPayload(symbols)
        context = TrialContext(0, "x", "x", 1, 2, 3, 1234)
        waveforms = {
            name: FramedMIMOWaveform(name, model_snr_db=10)
            for name in ("raw", "DFT-S-OFDM", "Tx-WOLA OFDM", "Tx-f-OFDM")
        }
        frames = {
            name: waveform.transmit(payload, context)
            for name, waveform in waveforms.items()
        }

        raw_grid = frames["raw"].resource_grid
        dfts = waveforms["DFT-S-OFDM"]
        expected = apply_resource_dft_spreading(raw_grid, dfts.data_mask)
        np.testing.assert_allclose(frames["DFT-S-OFDM"].resource_grid, expected)
        np.testing.assert_allclose(
            frames["DFT-S-OFDM"].resource_grid[~dfts.data_mask],
            raw_grid[~dfts.data_mask],
        )
        np.testing.assert_allclose(
            apply_resource_dft_spreading(expected, dfts.data_mask, inverse=True),
            raw_grid,
            atol=2e-6,
            rtol=2e-6,
        )

        for name in ("Tx-WOLA OFDM", "Tx-f-OFDM"):
            self.assertEqual(frames[name].samples.shape, frames["raw"].samples.shape)
            self.assertTrue(np.all(np.isfinite(frames[name].samples)))
            self.assertFalse(np.allclose(frames[name].samples, frames["raw"].samples))


if __name__ == "__main__":
    unittest.main()
