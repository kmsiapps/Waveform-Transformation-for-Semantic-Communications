import unittest

import numpy as np

from semantic_otfs.synchronization import (
    compensate_frequency,
    demodulate,
    dmrs_metric,
    estimate_fractional_cfo,
    estimate_residual_cfo,
    refine_cfo,
    synchronize,
    synchronize_batch,
    timing_synchronize,
)
from semantic_otfs.waveforms.framing import (
    WOLA_WINDOW_LEN,
    build_resource_grid,
    demodulate_batch,
    insert_payload,
    modulate,
    payload_indices,
    sync_reference,
)
from semantic_otfs.waveforms.numerology import FrameLayout


def scalar_refine(frame, coarse_hz, dmrs, dmrs_symbol, layout):
    search_range_hz = 250.0
    coarse_corrected = compensate_frequency(frame, coarse_hz, layout)
    coarse_mean = float(np.mean(estimate_residual_cfo(coarse_corrected, layout)))
    center = coarse_hz + float(np.clip(coarse_mean, -search_range_hz, search_range_hz))
    candidates = np.concatenate(
        [np.asarray([coarse_hz]), np.linspace(center - search_range_hz, center + search_range_hz, 21)]
    )
    best = (coarse_hz, -np.inf, np.inf, coarse_mean)
    for candidate in candidates:
        corrected = compensate_frequency(frame, candidate, layout)
        residual = estimate_residual_cfo(corrected, layout)
        mean = float(np.mean(residual))
        cost = abs(mean) + 0.25 * float(np.std(residual))
        metric = dmrs_metric(demodulate(corrected, layout), dmrs, dmrs_symbol, layout)
        if cost < best[2] - 1e-6 or (abs(cost - best[2]) <= 1e-6 and metric > best[1]):
            best = (float(candidate), metric, cost, mean)
    return best


class SynchronizationBatchTest(unittest.TestCase):
    def test_wola_cfo_ignores_windowed_cp_prefix(self):
        layout = FrameLayout(
            frame_repetitions=1,
            reserve_last_slot=False,
            secondary_sync=False,
        )
        grid, data_mask, dmrs, dmrs_symbol = build_resource_grid(layout)
        indices = payload_indices(data_mask)
        rng = np.random.default_rng(1)
        block = (
            rng.normal(size=32) + 1j * rng.normal(size=32)
        ).astype(np.complex64)
        block /= np.sqrt(np.mean(np.abs(block) ** 2))
        payload = np.resize(block, len(indices[0])).astype(np.complex64)
        grid = insert_payload(grid, indices, payload)
        frame = modulate(grid, layout, tx_shaping="WOLA")
        cfo_hz = -1000.0
        sample = np.arange(frame.shape[-1], dtype=np.float64)
        impaired = frame * np.exp(
            1j
            * 2
            * np.pi
            * cfo_hz
            * sample
            / layout.numerology.sampling_rate_hz
        ).astype(np.complex64)
        reference = sync_reference(grid, layout, tx_shaping="WOLA")

        contaminated = estimate_fractional_cfo(impaired, layout)
        _, scalar_metadata = synchronize(
            impaired,
            reference,
            dmrs,
            dmrs_symbol,
            layout,
            cfo_cp_skip=WOLA_WINDOW_LEN,
        )
        _, batch_metadata = synchronize_batch(
            impaired[None],
            reference,
            dmrs,
            dmrs_symbol,
            layout,
            cfo_cp_skip=WOLA_WINDOW_LEN,
        )

        self.assertGreater(abs(contaminated - cfo_hz), 20.0)
        self.assertAlmostEqual(scalar_metadata["ffo_hz"], cfo_hz, delta=0.1)
        self.assertAlmostEqual(batch_metadata[0]["ffo_hz"], cfo_hz, delta=0.1)
        self.assertEqual(batch_metadata[0]["cfo_cp_skip"], WOLA_WINDOW_LEN)

    def test_timing_search_rejects_impossible_internal_frame_peaks(self):
        layout = FrameLayout()
        grid, _, _, _ = build_resource_grid(layout)
        frame = modulate(grid, layout)
        reference = sync_reference(grid, layout)
        received = np.pad(frame, ((0, 0), (6, 14))).astype(np.complex64)

        # Create an overwhelmingly strong copy at a correlation location that
        # would imply an impossible start well inside the received frame.
        offset = (
            layout.numerology.fft_size * 5
            + layout.numerology.first_cp_len
            + layout.numerology.normal_cp_len * 4
        )
        invalid_correlation_index = offset + 5000
        received[0, invalid_correlation_index : invalid_correlation_index + reference.size] += 100 * reference

        synchronized, metadata = timing_synchronize(received, reference, layout)
        self.assertEqual(synchronized.shape[-1], layout.frame_samples)
        self.assertGreaterEqual(metadata["sync_idx"], 0)
        self.assertLessEqual(metadata["sync_idx"], 20)
        self.assertEqual(metadata["sync_search_max_start"], 20)

    def test_complete_batched_synchronization_matches_scalar_path(self):
        layout = FrameLayout()
        grid, _, dmrs, dmrs_symbol = build_resource_grid(layout)
        frame = modulate(grid, layout)
        reference = sync_reference(grid, layout)
        received = np.pad(frame, ((0, 0), (7, 15)))
        scalar_grid, scalar_metadata = synchronize(
            received, reference, dmrs, dmrs_symbol, layout
        )
        grids, metadata = synchronize_batch(
            np.stack([received, received]),
            reference,
            dmrs,
            dmrs_symbol,
            layout,
        )
        np.testing.assert_allclose(grids[0], scalar_grid, rtol=3e-7, atol=1e-15)
        self.assertEqual(metadata[0]["sync_idx"], scalar_metadata["sync_idx"])
        self.assertAlmostEqual(
            metadata[0]["ffo_hz"], scalar_metadata["ffo_hz"], places=7
        )

    def test_batched_demodulation_and_cfo_search_match_scalar_path(self):
        layout = FrameLayout()
        grid, _, dmrs, dmrs_symbol = build_resource_grid(layout)
        frame = modulate(grid, layout)
        index = np.arange(frame.shape[-1], dtype=np.float64)
        impaired = frame * np.exp(
            1j * 2 * np.pi * 347.0 * index / layout.numerology.sampling_rate_hz
        ).astype(np.complex64)

        np.testing.assert_array_equal(
            demodulate_batch(np.stack([impaired, impaired]), layout)[0],
            demodulate(impaired, layout),
        )
        coarse = estimate_fractional_cfo(impaired, layout)
        expected = scalar_refine(impaired, coarse, dmrs, dmrs_symbol, layout)
        actual_hz, metadata = refine_cfo(impaired, coarse, dmrs, dmrs_symbol, layout)
        self.assertAlmostEqual(actual_hz, expected[0], places=7)
        self.assertAlmostEqual(metadata["ffo_refine_metric"], expected[1], places=5)
        self.assertAlmostEqual(metadata["ffo_residual_cost"], expected[2], places=5)


if __name__ == "__main__":
    unittest.main()
