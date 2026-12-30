import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts import usrp_rx_host, usrp_tx_host


class FakeDevice:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("set_"):
            def setter(*args):
                self.calls.append((name, args))

            return setter
        raise AttributeError(name)

    def get_num_mboards(self):
        return 1

    def get_tx_num_channels(self):
        return 2

    def get_rx_num_channels(self):
        return 2

    def get_tx_subdev_spec(self, mboard):
        return "A:0 B:0"

    def get_rx_subdev_spec(self, mboard):
        return "A:0 B:0"

    def get_tx_antenna(self, channel):
        return "TX/RX"

    def get_rx_antenna(self, channel):
        return "TX/RX"

    def get_tx_rate(self, channel):
        return 1.92e6

    def get_rx_rate(self, channel):
        return 1.92e6

    def get_tx_freq(self, channel):
        return 2.2e9

    def get_rx_freq(self, channel):
        return 2.2e9

    def get_tx_gain(self, channel):
        return 0.0

    def get_rx_gain(self, channel):
        return 30.0


class FakeUHD:
    class types:
        @staticmethod
        def TimeSpec(value):
            return ("time", value)

    class usrp:
        @staticmethod
        def SubdevSpec(value):
            return ("subdev", value)

    class libpyuhd:
        class types:
            @staticmethod
            def tune_request(frequency, lo_offset):
                return ("tune", frequency, lo_offset)


class USRPHostConfigurationTest(unittest.TestCase):
    def test_tx_configuration_applies_subdevice_antennas_and_rf(self):
        args = SimpleNamespace(
            mboard=0,
            clock_source="internal",
            time_source="internal",
            subdev_spec="A:0 B:0",
            time_initialization="now",
            channels=[0, 1],
            antennas=["TX/RX", "TX/RX"],
            lo_offset_hz=1.0e6,
            tx_gain_db=4.0,
            rf_bandwidth_hz=1.4e6,
        )
        device = FakeDevice()

        usrp_tx_host.configure_tx_usrp(device, FakeUHD, args, 1.92e6, 2.2e9)

        names = [name for name, _ in device.calls]
        self.assertLess(names.index("set_tx_subdev_spec"), names.index("set_tx_rate"))
        self.assertEqual(names.count("set_tx_antenna"), 2)
        self.assertEqual(names.count("set_tx_bandwidth"), 2)
        self.assertIn(("set_time_now", (("time", 0.0), 0)), device.calls)

    def test_rx_configuration_applies_subdevice_antennas_dc_and_rf(self):
        args = SimpleNamespace(
            mboard=0,
            clock_source="internal",
            time_source="internal",
            subdev_spec="A:0 B:0",
            time_initialization="unknown_pps",
            channels=[0, 1],
            antennas=["RX2", "RX2"],
            carrier_frequency_hz=None,
            lo_offset_hz=0.0,
            rx_gain_db=30.0,
            rf_bandwidth_hz=None,
            disable_dc_correction=True,
        )
        info = {"sample_rate_hz": 1.92e6, "carrier_frequency_hz": 2.2e9}
        device = FakeDevice()

        usrp_rx_host.configure_rx_usrp(device, FakeUHD, args, info)

        names = [name for name, _ in device.calls]
        self.assertLess(names.index("set_rx_subdev_spec"), names.index("set_rx_rate"))
        self.assertEqual(names.count("set_rx_antenna"), 2)
        self.assertEqual(names.count("set_rx_dc_offset"), 2)
        self.assertNotIn("set_rx_bandwidth", names)
        self.assertIn(
            ("set_time_unknown_pps", (("time", 0.0),)),
            device.calls,
        )


class AutoRxGainTest(unittest.TestCase):
    def test_balanced_target_plan_splits_total_and_shuffles_blocks(self):
        targets = usrp_rx_host.parse_esnr_grid("9,9.5,10,10.5,11")
        quotas, order = usrp_rx_host.balanced_target_plan(targets, 30, 1234)

        self.assertEqual(quotas, (6, 6, 6, 6, 6))
        self.assertEqual(sorted(order), list(range(5)))
        self.assertNotEqual(order, tuple(range(5)))

    def test_balanced_target_plan_distributes_remainder_by_at_most_one(self):
        quotas, order = usrp_rx_host.balanced_target_plan(
            (9.0, 10.0, 11.0), 10, 7
        )

        self.assertEqual(sum(quotas), 10)
        self.assertEqual(max(quotas) - min(quotas), 1)
        self.assertEqual(sorted(order), [0, 1, 2])

    def test_gain_grid_includes_non_aligned_upper_endpoint(self):
        self.assertEqual(
            usrp_rx_host.gain_grid(0.0, 11.0, 5.0),
            [0.0, 5.0, 10.0, 11.0],
        )

    def test_probe_selection_rejects_clipped_candidate(self):
        safe = usrp_rx_host.summarize_gain_probe(
            20.0,
            [
                {
                    "valid": True,
                    "esnr_db": 9.9,
                    "rx_gain_db": 20.0,
                    "rx_peak_dbfs": -8.0,
                    "rx_clipping_fraction": 0.0,
                },
                {
                    "valid": True,
                    "esnr_db": 10.1,
                    "rx_gain_db": 20.0,
                    "rx_peak_dbfs": -7.0,
                    "rx_clipping_fraction": 0.0,
                },
            ],
            target_esnr_db=10.0,
            target_tolerance_db=0.5,
            maximum_peak_dbfs=-3.0,
            maximum_clipping_fraction=1e-4,
        )
        clipped = {
            **safe,
            "actual_gain_db": 21.0,
            "median_esnr_db": 10.0,
            "esnr_error_db": 0.0,
            "adc_safe": False,
        }

        selected = usrp_rx_host.select_gain_probe([clipped, safe], 2, 0.5)

        self.assertEqual(selected["actual_gain_db"], 20.0)
        self.assertAlmostEqual(selected["median_esnr_db"], 10.0)

    def test_adaptive_gain_uses_rolling_median_and_bounded_step(self):
        args = SimpleNamespace(
            rx_gain_db=20.0,
            target_esnr_db=10.0,
            target_esnr_tolerance_db=0.5,
            auto_rx_gain_fine_step_db=1.0,
            adaptive_rx_gain_max_step_db=5.0,
            auto_rx_gain_min_db=0.0,
            auto_rx_gain_max_db=40.0,
            auto_rx_gain_max_peak_dbfs=-3.0,
            auto_rx_gain_max_clipping_fraction=1e-4,
        )
        values = [
            {
                "valid": True,
                "esnr_db": 2.0 + 0.02 * index,
                "rx_gain_db": 20.0,
                "rx_peak_dbfs": -10.0,
                "rx_clipping_fraction": 0.0,
            }
            for index in range(10)
        ]

        decision = usrp_rx_host.adaptive_gain_decision(values, args)

        self.assertEqual(decision["reason"], "esnr_low")
        self.assertEqual(decision["requested_gain_db"], 25.0)

        for value in values:
            value["esnr_db"] = 10.1
        self.assertIsNone(usrp_rx_host.adaptive_gain_decision(values, args))

        retargeted = usrp_rx_host.adaptive_gain_decision(
            values, args, target_esnr_db=9.0
        )
        self.assertEqual(retargeted["reason"], "esnr_high")
        self.assertEqual(retargeted["target_esnr_db"], 9.0)

    def test_bisection_calibration_selects_target_gain(self):
        class FakeSource:
            gain_db = 0.0

            def set_gain(self, gain_db):
                self.gain_db = float(gain_db)
                return self.gain_db

            def capture(self, num_samples):
                return np.zeros((2, num_samples), np.complex64), {}

        source = FakeSource()
        args = SimpleNamespace(
            auto_rx_gain_discard_captures=1,
            auto_rx_gain_probe_captures=4,
            auto_rx_gain_min_db=0.0,
            auto_rx_gain_max_db=30.0,
            auto_rx_gain_coarse_step_db=10.0,
            auto_rx_gain_fine_step_db=1.0,
            auto_rx_gain_max_peak_dbfs=-3.0,
            auto_rx_gain_max_clipping_fraction=1e-4,
            target_esnr_db=10.0,
            target_esnr_tolerance_db=0.5,
            batch_size=1,
            label="gain-test",
        )

        def fake_request(
            sock, request_args, info, start_id, capture_source, size, **kwargs
        ):
            esnr = capture_source.gain_db / 2.0
            return [
                {
                    "valid": True,
                    "measurement_id": start_id + index,
                    "waveform": "raw",
                    "esnr_db": esnr + (index - 1.5) * 0.02,
                    "rx_gain_db": capture_source.gain_db,
                    "rx_peak_dbfs": -12.0 + capture_source.gain_db / 10.0,
                    "rx_clipping_fraction": 0.0,
                }
                for index in range(size)
            ]

        with mock.patch.object(
            usrp_rx_host,
            "request_measurement_batch",
            side_effect=fake_request,
        ):
            selected, values = usrp_rx_host.auto_calibrate_rx_gain(
                object(), args, {"capture_samples": 32}, source
            )

        self.assertEqual(selected["selected_gain_db"], 20.0)
        self.assertAlmostEqual(selected["median_esnr_db"], 10.0)
        self.assertGreater(len(values), 0)
        # Seven four-capture probes instead of the former 25-probe sweep.
        self.assertLessEqual(len(values), 7 * args.auto_rx_gain_probe_captures)

        args.target_esnr_tolerance_db = 0.01
        with mock.patch.object(
            usrp_rx_host,
            "request_measurement_batch",
            side_effect=fake_request,
        ):
            approximate, _ = usrp_rx_host.auto_calibrate_rx_gain(
                object(),
                args,
                {"capture_samples": 32},
                source,
                target_esnr_db=10.25,
            )

        self.assertFalse(approximate["target_tolerance_met"])
        self.assertIn(approximate["selected_gain_db"], (20.0, 21.0))


if __name__ == "__main__":
    unittest.main()
