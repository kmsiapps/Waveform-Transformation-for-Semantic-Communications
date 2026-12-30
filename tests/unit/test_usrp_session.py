import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import usrp_rx_host, usrp_tx_host
from semantic_otfs.channels import AWGNChannel
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.usrp_rpc import recv_packet, send_packet
from semantic_otfs.usrp_session import (
    MeasurementEngine,
    create_dummy_usrp_bundle,
    load_usrp_bundle,
)


class USRPSessionTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.bundle_path = Path(self.temporary_directory.name) / "tx_bundle.npz"
        create_dummy_usrp_bundle(
            self.bundle_path,
            payload_symbols=1024,
            seed=1234,
        )
        self.bundle = load_usrp_bundle(self.bundle_path)

    def test_bundle_is_pickle_free_and_has_two_host_layout(self):
        with np.load(self.bundle_path, allow_pickle=False) as values:
            self.assertEqual(int(values["schema_version"]), 1)
            self.assertEqual(values["tx_samples"].shape[0], 2)
            self.assertEqual(values["tx_samples"].dtype, np.complex64)
        self.assertEqual(self.bundle.tx_samples.shape[0], 2)
        self.assertEqual(
            self.bundle.frame_samples,
            self.bundle.waveform.layout.frame_samples,
        )

        rx_info = usrp_rx_host.load_bundle_info(self.bundle_path)
        transmission = usrp_tx_host.load_transmission(self.bundle_path, None)
        period, waveform_id = usrp_tx_host.build_period(transmission, 0)
        self.assertEqual(rx_info["kind"], "single")
        self.assertEqual(transmission["kind"], "single")
        self.assertEqual(waveform_id, 0)
        self.assertEqual(period.shape[0], 2)

    def test_dummy_capture_uses_current_sync_cfo_and_esnr_path(self):
        lag = 431
        cfo_hz = 375.0
        tx = self.bundle.tx_samples
        channel = np.asarray(
            [[1.0 + 0.0j, 0.15 + 0.04j], [0.08 - 0.03j, 0.9 + 0.02j]],
            dtype=np.complex64,
        )
        capture = np.zeros(
            (2, lag + tx.shape[1] + 512), dtype=np.complex64
        )
        capture[:, lag : lag + tx.shape[1]] = channel @ tx
        index = np.arange(capture.shape[1], dtype=np.float64)
        capture *= np.exp(
            1j
            * 2.0
            * np.pi
            * cfo_hz
            * index
            / self.bundle.tx_frame.sample_rate_hz
        ).astype(np.complex64)[None, :]

        result = MeasurementEngine(self.bundle).measure_captures(
            capture, [7], backend="dummy"
        )[0]

        self.assertEqual(result["backend"], "dummy")
        self.assertEqual(result["measurement_id"], 7)
        self.assertEqual(result["sync_idx"], lag)
        self.assertAlmostEqual(result["ffo_hz"], cfo_hz, delta=1.0)
        self.assertGreater(result["esnr_db"], 50.0)

    def test_simulation_transport_uses_same_measurement_engine(self):
        result = MeasurementEngine(self.bundle).measure_simulation(
            SimulationTransport(AWGNChannel(20.0)),
            [3],
            snr_db=20.0,
        )[0]

        self.assertEqual(result["backend"], "simulation:AWGN")
        self.assertEqual(result["sync_idx"], 0)
        self.assertTrue(np.isfinite(result["esnr_db"]))
        self.assertTrue(np.isfinite(result["ffo_hz"]))


class USRPRPCTest(unittest.TestCase):
    def test_json_header_and_complex_payload_roundtrip(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        samples = np.arange(12, dtype=np.float32).view(np.complex64)

        send_packet(left, {"operation": "measure", "shape": [1, 2, 3]}, samples.tobytes())
        header, payload = recv_packet(right)

        self.assertEqual(header["operation"], "measure")
        np.testing.assert_array_equal(np.frombuffer(payload, np.complex64), samples)


if __name__ == "__main__":
    unittest.main()
