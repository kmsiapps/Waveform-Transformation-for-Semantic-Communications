import numpy as np

from semantic_otfs.channels.impairments import (
    add_frequency_selective_noise,
    apply_legacy_time_impairments,
    frequency_selective_profile,
)


LEGACY = {
    "timing_lag_samples": 3,
    "trailing_samples": 2,
    "cfo_hz": 500.0,
    "phase_noise_wiener_std_rad": 1e-3,
    "fsn_alpha": 0.9,
    "fsn_f0": 1.0,
}


def test_time_impairments_are_deterministic_and_pad_the_frame():
    samples = np.ones((8, 2), dtype=np.complex64)
    first = apply_legacy_time_impairments(
        samples, 1.92e6, np.random.default_rng(7), LEGACY
    )
    second = apply_legacy_time_impairments(
        samples, 1.92e6, np.random.default_rng(7), LEGACY
    )
    assert first.shape == (13, 2)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:3], 0.0)
    np.testing.assert_array_equal(first[-2:], 0.0)
    np.testing.assert_allclose(first[:, 0], first[:, 1])


def test_fsn_matches_the_legacy_mean_one_profile_and_seed_pairing():
    transmitted = np.ones((2, 1, 1, 1, 72), dtype=np.complex64)
    received = 2.0 * transmitted
    profile = frequency_selective_profile(0.9, 1.0, 72)
    np.testing.assert_allclose(np.mean(profile), 1.0, rtol=1e-12)
    first = add_frequency_selective_noise(
        received, transmitted, 10.0, np.random.default_rng(11), 0.9, 1.0
    )
    second = add_frequency_selective_noise(
        received, transmitted, 10.0, np.random.default_rng(11), 0.9, 1.0
    )
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, received)
