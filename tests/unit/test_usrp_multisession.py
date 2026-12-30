import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import usrp_rx_host, usrp_tx_host
from semantic_otfs.usrp_multisession import (
    MULTI_WAVEFORMS,
    TASK_CSI_COMPRESSION,
    TASK_IMAGE_RECONSTRUCTION,
    CombinedTaskMultiWaveformBundle,
    MultiWaveformMeasurementEngine,
    balanced_schedule,
    create_dummy_multi_usrp_bundle,
    decode_header_bits,
    encode_header_bits,
    save_combined_usrp_bundle,
    save_multi_usrp_bundle,
    load_multi_usrp_bundle,
)
from semantic_otfs.types import EncodedPayload, TrialContext


class MultiWaveformHeaderTest(unittest.TestCase):
    def test_header_roundtrip_and_balanced_random_schedule(self):
        schedule = balanced_schedule(7, 2026)

        self.assertEqual(len(schedule), 7 * len(MULTI_WAVEFORMS))
        np.testing.assert_array_equal(
            np.bincount(schedule, minlength=len(MULTI_WAVEFORMS)),
            np.full(len(MULTI_WAVEFORMS), 7),
        )
        for sequence_id, waveform_id in enumerate(schedule):
            decoded = decode_header_bits(
                encode_header_bits(waveform_id, sequence_id, session_id=2)
            )
            self.assertEqual(decoded["waveform"], MULTI_WAVEFORMS[waveform_id])
            self.assertEqual(decoded["sequence_id"], sequence_id)
            self.assertEqual(decoded["session_id"], 2)


class MultiWaveformDummyIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.bundle_path = Path(cls.temporary_directory.name) / "multi.npz"
        create_dummy_multi_usrp_bundle(
            cls.bundle_path,
            payload_symbols=1024,
            schedule_cycles=1,
            seed=1234,
        )
        cls.bundle = load_multi_usrp_bundle(cls.bundle_path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary_directory.cleanup()

    def test_pickle_free_host_bundle_contains_five_waveforms_and_headers(self):
        info = usrp_rx_host.load_bundle_info(self.bundle_path)
        transmission = usrp_tx_host.load_transmission(self.bundle_path, None)

        self.assertEqual(info["kind"], "multi_waveform")
        self.assertEqual(tuple(info["waveform_names"]), MULTI_WAVEFORMS)
        self.assertEqual(info["control_samples"].shape[0], len(MULTI_WAVEFORMS))
        self.assertEqual(transmission["ports"], 2)
        period, waveform_id = usrp_tx_host.build_period(transmission, 0)
        self.assertEqual(
            period.shape,
            (2, self.bundle.tx_period_samples),
        )
        self.assertEqual(waveform_id, int(self.bundle.schedule_waveform_ids[0]))

    def test_dummy_ota_header_dispatches_all_waveforms_through_zf_receiver(self):
        info = usrp_rx_host.load_bundle_info(self.bundle_path)
        args = SimpleNamespace(
            dummy_lag=431,
            dummy_cfo_hz=375.0,
            dummy_snr_db=35.0,
            seed=9000,
        )
        captures = np.stack(
            [
                usrp_rx_host.dummy_capture(info, measurement_id, args)
                for measurement_id in range(len(MULTI_WAVEFORMS))
            ]
        )

        engine = MultiWaveformMeasurementEngine(
            self.bundle, equalizer="ZF", device="numpy"
        )
        results = engine.measure_captures(
            captures,
            range(len(MULTI_WAVEFORMS)),
            backend="dummy",
        )

        self.assertEqual({value["waveform"] for value in results}, set(MULTI_WAVEFORMS))
        self.assertEqual(
            [value["sequence_id"] for value in results],
            list(range(len(MULTI_WAVEFORMS))),
        )
        for value in results:
            self.assertTrue(value["valid"])
            self.assertEqual(value["equalizer"], "ZF")
            self.assertEqual(value["header_sync_idx"], args.dummy_lag)
            # The DMRS CFO candidate search is deliberately disabled.  The
            # payload keeps its CP estimate and applies slot-wise residual
            # correction, avoiding false locks at the OTA search boundary.
            self.assertAlmostEqual(value["header_cfo_hz"], args.dummy_cfo_hz, delta=20.0)
            self.assertFalse(value["cfo_refinement_enabled"])
            self.assertEqual(value["ffo_hz"], value["ffo_hz_coarse"])
            self.assertAlmostEqual(
                value["ffo_hz"] + value["residual_cfo_mean_hz"],
                args.dummy_cfo_hz,
                delta=1.0,
            )
            self.assertGreater(value["esnr_db"], 30.0)

        invalid = engine.measure_captures(
            np.zeros_like(captures[:1]), [99], backend="dummy"
        )[0]
        self.assertFalse(invalid["valid"])
        self.assertEqual(invalid["failure_stage"], "header")

    def test_optional_semantic_decoder_adds_psnr_and_ssim(self):
        class FakeSemanticModel:
            def decode_batch(self, recovered, metadata):
                self.metadata = metadata
                return [np.zeros((8, 8, 3), np.float32) for _ in recovered]

        info = usrp_rx_host.load_bundle_info(self.bundle_path)
        args = SimpleNamespace(
            dummy_lag=431,
            dummy_cfo_hz=375.0,
            dummy_snr_db=35.0,
            seed=9100,
        )
        capture = usrp_rx_host.dummy_capture(info, 0, args)
        model = FakeSemanticModel()
        bundle = replace(
            self.bundle,
            source_image_u8=np.zeros((8, 8, 3), np.uint8),
        )

        result = MultiWaveformMeasurementEngine(
            bundle,
            equalizer="ZF",
            device="numpy",
            semantic_model=model,
        ).measure_captures(capture, [0], backend="dummy")[0]

        self.assertTrue(np.isinf(result["psnr_db"]))
        self.assertAlmostEqual(result["ssim"], 1.0)
        self.assertEqual(tuple(model.metadata[0]["latent_shape"]), bundle.latent_shape)

    def test_optional_csi_decoder_adds_linear_and_db_nmse(self):
        target = np.ones((256, 32), np.complex64)

        class FakeCsiModel:
            def decode_batch(self, recovered, metadata):
                self.metadata = metadata
                return [target.copy() for _ in recovered]

        info = usrp_rx_host.load_bundle_info(self.bundle_path)
        args = SimpleNamespace(
            dummy_lag=431,
            dummy_cfo_hz=375.0,
            dummy_snr_db=35.0,
            seed=9200,
        )
        capture = usrp_rx_host.dummy_capture(info, 0, args)
        model = FakeCsiModel()
        decoder_metadata = {
            "csi_shape": [256, 32],
            "csi_rms": 1.0,
            "decoder_snr_db": 10.0,
            "feedback_symbols": len(self.bundle.encoded_symbols),
        }
        bundle = replace(
            self.bundle,
            task_kind=TASK_CSI_COMPRESSION,
            source_csi=target,
            decoder_metadata=decoder_metadata,
        )

        result = MultiWaveformMeasurementEngine(
            bundle,
            equalizer="ZF",
            device="numpy",
            task_model=model,
        ).measure_captures(capture, [0], backend="dummy")[0]

        self.assertEqual(result["nmse"], 0.0)
        self.assertEqual(result["nmse_db"], -120.0)
        self.assertEqual(model.metadata[0], decoder_metadata)

    def test_packed_csi_decoder_averages_every_source(self):
        targets = np.stack(
            [
                np.ones((4, 2), np.complex64),
                np.full((4, 2), 2.0, np.complex64),
            ]
        )

        class FakePackedCsiModel:
            def decode_all_sources_batch(self, recovered, metadata):
                self.metadata = metadata
                return [targets.copy() for _ in recovered]

            def decode_batch(self, recovered, metadata):
                raise AssertionError("packed OTA decoding must use every source")

        info = usrp_rx_host.load_bundle_info(self.bundle_path)
        args = SimpleNamespace(
            dummy_lag=431,
            dummy_cfo_hz=375.0,
            dummy_snr_db=35.0,
            seed=9250,
        )
        capture = usrp_rx_host.dummy_capture(info, 0, args)
        model = FakePackedCsiModel()
        source_metadata = [
            {
                "csi_shape": [4, 2],
                "csi_rms": 1.0,
                "decoder_snr_db": 10.0,
                "feedback_symbols": 512,
            }
            for _ in range(2)
        ]
        decoder_metadata = {
            "csi_shape": [2, 4, 2],
            "csi_rms": 1.0,
            "decoder_snr_db": 10.0,
            "feedback_symbols": len(self.bundle.encoded_symbols),
            "packed_sources": 2,
            "feedback_symbols_per_source": 512,
            "target_source_index": 0,
            "source_metadata": source_metadata,
        }
        bundle = replace(
            self.bundle,
            task_kind=TASK_CSI_COMPRESSION,
            source_csi=targets,
            decoder_metadata=decoder_metadata,
        )

        result = MultiWaveformMeasurementEngine(
            bundle,
            equalizer="ZF",
            device="numpy",
            task_model=model,
        ).measure_captures(capture, [0], backend="dummy")[0]

        self.assertEqual(result["nmse"], 0.0)
        self.assertEqual(result["nmse_db"], -120.0)
        self.assertEqual(result["csi_block_count"], 2)
        self.assertEqual(result["csi_sources_per_packet"], 2)
        self.assertEqual(result["csi_packet_repetitions"], 1)

    def test_packed_csi_bundle_roundtrip_has_no_padding_and_selects_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed_csi.npz"
            sources = np.stack(
                [
                    np.full((256, 32), index + 1j * index, np.complex64)
                    for index in range(9)
                ]
            )
            source_metadata = [
                {
                    "csi_shape": [256, 32],
                    "csi_rms": float(index + 1),
                    "decoder_snr_db": 10.0,
                    "feedback_symbols": 32,
                }
                for index in range(9)
            ]
            encoded = EncodedPayload(
                np.ones(288, np.complex64),
                {
                    "packed_sources": 9,
                    "feedback_symbols_per_source": 32,
                    "source_metadata": source_metadata,
                    "target_source_index": 4,
                    "csi_shape": [9, 256, 32],
                    "decoder_snr_db": 10.0,
                    "feedback_symbols": 288,
                },
            )
            context = TrialContext(0, "packed", "usrp/csi", 1, 2, 3, 4)
            save_multi_usrp_bundle(
                path,
                encoded,
                context,
                source_csi=sources,
                task_kind=TASK_CSI_COMPRESSION,
                model_checkpoint="analogdeepcmc.pt",
                schedule_cycles=1,
            )
            bundle = load_multi_usrp_bundle(path)

            self.assertEqual(bundle.decoder_metadata["packed_sources"], 9)
            self.assertEqual(bundle.decoder_metadata["target_source_index"], 4)
            self.assertEqual(bundle.decoder_metadata["feedback_symbols"], 288)
            self.assertEqual(len(bundle.decoder_metadata["source_metadata"]), 9)
            self.assertTrue(
                all(frame.metadata["padding"] == 0 for frame in bundle.tx_frames)
            )
            np.testing.assert_array_equal(bundle.target_for_task(0), sources[4])
            np.testing.assert_array_equal(bundle.targets_for_task(0), sources)


class CombinedTaskDummyIntegrationTest(unittest.TestCase):
    def test_all_ten_task_waveform_combinations_dispatch_from_random_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "combined.npz"
            image_encoded = EncodedPayload(
                np.ones(16384, np.complex64), {"latent_shape": [16, 16, 64]}
            )
            csi_encoded = EncodedPayload(
                np.ones(32, np.complex64),
                {
                    "csi_shape": [256, 32],
                    "csi_rms": 1.0,
                    "decoder_snr_db": 10.0,
                    "feedback_symbols": 32,
                },
            )
            contexts = (
                TrialContext(0, "image", "combined/image", 1, 2, 3, 4),
                TrialContext(0, "csi", "combined/csi", 1, 5, 6, 4),
            )
            save_combined_usrp_bundle(
                path,
                image_encoded,
                csi_encoded,
                contexts[0],
                contexts[1],
                source_image_u8=np.zeros((8, 8, 3), np.uint8),
                source_csi=np.ones((256, 32), np.complex64),
                csi_model_checkpoint="best.pt",
                schedule_cycles=1,
                schedule_seed=44,
            )
            from semantic_otfs.usrp_multisession import load_any_usrp_bundle

            bundle = load_any_usrp_bundle(path)
            self.assertIsInstance(bundle, CombinedTaskMultiWaveformBundle)
            transmission = usrp_tx_host.load_transmission(path, None)
            info = usrp_rx_host.load_bundle_info(path)
            args = SimpleNamespace(
                dummy_lag=431,
                dummy_cfo_hz=375.0,
                dummy_snr_db=35.0,
                seed=9300,
            )
            captures = np.stack(
                [usrp_rx_host.dummy_capture(info, index, args) for index in range(10)]
            )
            results = MultiWaveformMeasurementEngine(
                bundle, equalizer="ZF", device="numpy"
            ).measure_captures(captures, range(10), backend="dummy")

            expected = {
                (task, waveform)
                for task in (TASK_IMAGE_RECONSTRUCTION, TASK_CSI_COMPRESSION)
                for waveform in MULTI_WAVEFORMS
            }
            self.assertEqual(
                {(value["task_kind"], value["waveform"]) for value in results},
                expected,
            )
            self.assertTrue(all(value["valid"] for value in results))
            self.assertEqual(bundle.frame_samples, 19200)
            self.assertEqual(bundle.repetitions_by_task, (1, 513))
            self.assertTrue(
                all(
                    value.get("packed_block_count") == 513
                    for value in results
                    if value["task_kind"] == TASK_CSI_COMPRESSION
                )
            )
            with np.load(path, allow_pickle=False) as values:
                occupancy = np.asarray(values["resource_occupancy"])
                payload_power = np.asarray(values["payload_re_power"])
                pilot_power = np.asarray(values["pilot_re_power"])
                self.assertGreater(float(np.min(occupancy)), 0.89)
                np.testing.assert_allclose(payload_power, 1.0, atol=2e-5)
                np.testing.assert_allclose(pilot_power, 1.0, atol=2e-5)
                self.assertLessEqual(
                    float(np.max(values["payload_component_peak"])), 0.90001
                )
            period, task_id, waveform_id = usrp_tx_host.build_period_details(
                transmission, 0
            )
            self.assertEqual(period.shape, (2, bundle.tx_period_samples))
            self.assertEqual(task_id, int(bundle.schedule_task_ids[0]))
            self.assertEqual(waveform_id, int(bundle.schedule_waveform_ids[0]))

    def test_packed_csi_uses_288_symbol_transform_blocks_in_combined_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "combined_pack9.npz"
            image_encoded = EncodedPayload(
                np.ones(16384, np.complex64), {"latent_shape": [16, 16, 64]}
            )
            sources = np.stack(
                [
                    np.full((256, 32), index + 1, np.complex64)
                    for index in range(9)
                ]
            )
            source_metadata = [
                {
                    "csi_shape": [256, 32],
                    "csi_rms": float(index + 1),
                    "decoder_snr_db": 10.0,
                    "feedback_symbols": 32,
                }
                for index in range(9)
            ]
            csi_encoded = EncodedPayload(
                np.ones(288, np.complex64),
                {
                    "packed_sources": 9,
                    "feedback_symbols_per_source": 32,
                    "source_metadata": source_metadata,
                    "target_source_index": 3,
                    "csi_shape": [9, 256, 32],
                    "decoder_snr_db": 10.0,
                    "feedback_symbols": 288,
                },
            )
            contexts = (
                TrialContext(0, "image", "combined/image", 1, 2, 3, 4),
                TrialContext(0, "csi-pack9", "combined/csi", 1, 5, 6, 4),
            )
            save_combined_usrp_bundle(
                path,
                image_encoded,
                csi_encoded,
                contexts[0],
                contexts[1],
                source_image_u8=np.zeros((8, 8, 3), np.uint8),
                source_csi=sources,
                csi_model_checkpoint="analogdeepcmc.pt",
                schedule_cycles=1,
            )
            from semantic_otfs.usrp_multisession import load_any_usrp_bundle

            bundle = load_any_usrp_bundle(path)
            self.assertEqual(bundle.repetitions_by_task, (1, 57))
            self.assertEqual(
                bundle.decoder_metadata_for_task(1)["packed_sources"], 9
            )
            self.assertEqual(
                bundle.decoder_metadata_for_task(1)["target_source_index"], 3
            )
            np.testing.assert_array_equal(bundle.target_for_task(1), sources[3])
            np.testing.assert_array_equal(bundle.targets_for_task(1), sources)
            self.assertTrue(
                all(
                    frame.metadata["transform_block_size"] == 288
                    for frame in bundle.task_tx_frames[1]
                )
            )
            self.assertTrue(
                all(
                    frame.metadata["padding"] == 0
                    for frame in bundle.task_tx_frames[1]
                )
            )
            expected_offsets = np.asarray(
                [
                    32 * (repetition % 9) + (repetition % 2)
                    for repetition in range(57)
                ]
            )
            for frame in bundle.task_tx_frames[1]:
                np.testing.assert_array_equal(
                    frame.metadata["resource_block_offsets"], expected_offsets
                )


if __name__ == "__main__":
    unittest.main()
