"""Channel classes around the retained, validated 3GPP generators."""

from __future__ import annotations

import hashlib

import numpy as np

from semantic_otfs.channels.base import Channel
from semantic_otfs.channels.impairments import apply_legacy_time_impairments
from semantic_otfs.channels.simple import add_awgn, apply_mimo_taps, apply_mimo_taps_batch
from semantic_otfs.channels.threegpp import generate_channel as generate_tdl_cdl
from semantic_otfs.channels.threegpp import generate_channels as generate_tdl_cdl_batch
from semantic_otfs.channels.scenarios import generate_channel as generate_scenario
from semantic_otfs.channels.scenarios import generate_channels as generate_scenario_batch
from semantic_otfs.types import ChannelRealization, TrialContext, TxFrame


class _ThreeGPPChannel(Channel):
    supports_batch_generation = True

    def propagate_clean(self, tx_frame, realization, context):
        output = apply_mimo_taps(tx_frame.samples, realization.taps)
        if self.time_impairments is not None:
            output = apply_legacy_time_impairments(
                output,
                tx_frame.sample_rate_hz,
                np.random.default_rng(context.channel_seed),
                self.time_impairments,
            )
        return output

    def propagate(self, tx_frame, realization, context, noise_rng):
        output = self.propagate_clean(tx_frame, realization, context)
        snr_db = context.metadata.get("snr_db", self.snr_db)
        if not self.add_time_domain_awgn or snr_db is None:
            return output
        return add_awgn(output, snr_db, noise_rng)

    def propagate_batch(self, tx_frames, realizations, contexts, noise_rngs):
        return _propagate_batch(
            tx_frames,
            realizations,
            contexts,
            noise_rngs,
            self.snr_db,
            self.device,
            self.time_impairments,
            self.add_time_domain_awgn,
        )


def _deterministic_batch_seed(seeds):
    values = np.asarray([int(value) for value in seeds], dtype="<u8")
    digest = hashlib.blake2s(
        values.tobytes(), digest_size=4, person=b"SOTFS"
    ).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


class TDLCDLChannel(_ThreeGPPChannel):
    def __init__(
        self,
        family: str,
        profile: str,
        delay_spread_s: float,
        carrier_frequency_hz: float,
        num_rx_ant: int = 1,
        num_tx_ant: int = 1,
        snr_db: float | None = None,
        normalize: bool = True,
        direction: str = "downlink",
        antenna_pattern: str = "omni",
        device: str = "auto",
        generation_device: str | None = None,
        generation_batch_size: int = 512,
        time_impairments: dict | None = None,
        add_time_domain_awgn: bool = True,
    ):
        self.family = str(family).upper()
        self.profile = str(profile).upper()
        self.delay_spread_s = float(delay_spread_s)
        self.carrier_frequency_hz = float(carrier_frequency_hz)
        self.num_rx_ant = int(num_rx_ant)
        self.num_tx_ant = int(num_tx_ant)
        self.snr_db = None if snr_db is None else float(snr_db)
        self.normalize = bool(normalize)
        self.direction = str(direction)
        self.antenna_pattern = str(antenna_pattern)
        self.device = str(device)
        self.generation_device = str(generation_device or device)
        self.generation_batch_size = int(generation_batch_size)
        self.time_impairments = None if time_impairments is None else dict(time_impairments)
        self.add_time_domain_awgn = bool(add_time_domain_awgn)
        self.name = f"{self.family}-{self.profile}"
        self._realizations = {}

    def realize(self, tx_frame: TxFrame, context: TrialContext, rng: np.random.Generator):
        del rng
        cache_key = (float(tx_frame.sample_rate_hz), int(context.channel_seed))
        if cache_key in self._realizations:
            return self._realizations[cache_key]
        generated = generate_tdl_cdl(
            family=self.family,
            profile=self.profile,
            delay_spread_s=self.delay_spread_s,
            carrier_frequency_hz=self.carrier_frequency_hz,
            sampling_rate_hz=tx_frame.sample_rate_hz,
            num_rx_ant=self.num_rx_ant,
            num_tx_ant=self.num_tx_ant,
            seed=context.channel_seed,
            normalize=self.normalize,
            direction=self.direction,
            antenna_pattern=self.antenna_pattern,
            device=self.generation_device,
        )
        metadata = dict(generated.metadata)
        metadata["reference_delay_samples"] = int(generated.reference_delay_samples)
        metadata["snr_db"] = self.snr_db
        realization = ChannelRealization(taps=generated.taps, metadata=metadata)
        self._realizations[cache_key] = realization
        return realization

    def realize_batch(self, tx_frames, contexts, rngs):
        del rngs
        keys = [
            (float(frame.sample_rate_hz), int(context.channel_seed))
            for frame, context in zip(tx_frames, contexts, strict=True)
        ]
        missing = {}
        for key, frame, context in zip(keys, tx_frames, contexts, strict=True):
            if key not in self._realizations and key not in missing:
                missing[key] = (frame, context)
        if missing:
            sample_rates = {key[0] for key in missing}
            if len(sample_rates) != 1:
                raise ValueError("one channel batch must use one sampling rate")
            seeds = [key[1] for key in missing]
            generated = generate_tdl_cdl_batch(
                family=self.family,
                profile=self.profile,
                delay_spread_s=self.delay_spread_s,
                carrier_frequency_hz=self.carrier_frequency_hz,
                sampling_rate_hz=next(iter(sample_rates)),
                num_rx_ant=self.num_rx_ant,
                num_tx_ant=self.num_tx_ant,
                seeds=seeds,
                batch_seed=_deterministic_batch_seed(seeds),
                normalize=self.normalize,
                direction=self.direction,
                antenna_pattern=self.antenna_pattern,
                device=self.generation_device,
            )
            for key, value in zip(missing, generated, strict=True):
                metadata = dict(value.metadata)
                metadata["reference_delay_samples"] = int(
                    value.reference_delay_samples
                )
                metadata["snr_db"] = self.snr_db
                self._realizations[key] = ChannelRealization(
                    taps=value.taps, metadata=metadata
                )
        return [self._realizations[key] for key in keys]

class ScenarioChannel(_ThreeGPPChannel):
    def __init__(
        self,
        scenario: str,
        carrier_frequency_hz: float,
        num_rx_ant: int = 1,
        num_tx_ant: int = 1,
        snr_db: float | None = None,
        normalize: bool = True,
        direction: str = "downlink",
        antenna_pattern: str = "omni",
        device: str = "auto",
        generation_device: str | None = None,
        generation_batch_size: int = 512,
        time_impairments: dict | None = None,
        add_time_domain_awgn: bool = True,
    ):
        self.scenario = str(scenario)
        self.carrier_frequency_hz = float(carrier_frequency_hz)
        self.num_rx_ant = int(num_rx_ant)
        self.num_tx_ant = int(num_tx_ant)
        self.snr_db = None if snr_db is None else float(snr_db)
        self.normalize = bool(normalize)
        self.direction = str(direction)
        self.antenna_pattern = str(antenna_pattern)
        self.device = str(device)
        self.generation_device = str(generation_device or device)
        self.generation_batch_size = int(generation_batch_size)
        self.time_impairments = None if time_impairments is None else dict(time_impairments)
        self.add_time_domain_awgn = bool(add_time_domain_awgn)
        self.name = self.scenario
        self._realizations = {}

    def realize(self, tx_frame: TxFrame, context: TrialContext, rng: np.random.Generator):
        del rng
        cache_key = (float(tx_frame.sample_rate_hz), int(context.channel_seed))
        if cache_key in self._realizations:
            return self._realizations[cache_key]
        generated = generate_scenario(
            scenario=self.scenario,
            carrier_frequency_hz=self.carrier_frequency_hz,
            sampling_rate_hz=tx_frame.sample_rate_hz,
            num_rx_ant=self.num_rx_ant,
            num_tx_ant=self.num_tx_ant,
            seed=context.channel_seed,
            normalize=self.normalize,
            direction=self.direction,
            antenna_pattern=self.antenna_pattern,
            device=self.generation_device,
        )
        metadata = dict(generated.metadata)
        metadata["reference_delay_samples"] = int(generated.reference_delay_samples)
        metadata["snr_db"] = self.snr_db
        realization = ChannelRealization(taps=generated.taps, metadata=metadata)
        self._realizations[cache_key] = realization
        return realization

    def realize_batch(self, tx_frames, contexts, rngs):
        del rngs
        keys = [
            (float(frame.sample_rate_hz), int(context.channel_seed))
            for frame, context in zip(tx_frames, contexts, strict=True)
        ]
        missing = {}
        for key, frame, context in zip(keys, tx_frames, contexts, strict=True):
            if key not in self._realizations and key not in missing:
                missing[key] = (frame, context)
        if missing:
            sample_rates = {key[0] for key in missing}
            if len(sample_rates) != 1:
                raise ValueError("one channel batch must use one sampling rate")
            seeds = [key[1] for key in missing]
            generated = generate_scenario_batch(
                scenario=self.scenario,
                carrier_frequency_hz=self.carrier_frequency_hz,
                sampling_rate_hz=next(iter(sample_rates)),
                num_rx_ant=self.num_rx_ant,
                num_tx_ant=self.num_tx_ant,
                seeds=seeds,
                batch_seed=_deterministic_batch_seed(seeds),
                normalize=self.normalize,
                direction=self.direction,
                antenna_pattern=self.antenna_pattern,
                device=self.generation_device,
            )
            for key, value in zip(missing, generated, strict=True):
                metadata = dict(value.metadata)
                metadata["reference_delay_samples"] = int(
                    value.reference_delay_samples
                )
                metadata["snr_db"] = self.snr_db
                self._realizations[key] = ChannelRealization(
                    taps=value.taps, metadata=metadata
                )
        return [self._realizations[key] for key in keys]

def _propagate_batch(
    tx_frames,
    realizations,
    contexts,
    noise_rngs,
    default_snr_db,
    device,
    time_impairments,
    add_time_domain_awgn,
):
    sample_shapes = {np.asarray(frame.samples).shape for frame in tx_frames}
    if len(sample_shapes) != 1:
        output = []
        for frame, realization, context, noise_rng in zip(
            tx_frames, realizations, contexts, noise_rngs, strict=True
        ):
            value = apply_mimo_taps(frame.samples, realization.taps)
            if time_impairments is not None:
                value = apply_legacy_time_impairments(
                    value,
                    frame.sample_rate_hz,
                    np.random.default_rng(context.channel_seed),
                    time_impairments,
                )
            snr_db = context.metadata.get("snr_db", default_snr_db)
            output.append(
                value
                if not add_time_domain_awgn or snr_db is None
                else add_awgn(value, snr_db, noise_rng)
            )
        return output
    samples = np.stack([np.asarray(frame.samples) for frame in tx_frames])
    maximum_lags = max(
        np.asarray(realization.taps).shape[0] for realization in realizations
    )
    tap_shape = np.asarray(realizations[0].taps).shape[1:]
    taps = np.zeros((len(realizations), maximum_lags, *tap_shape), dtype=np.complex64)
    for output, realization in zip(taps, realizations, strict=True):
        value = np.asarray(realization.taps, dtype=np.complex64)
        if value.shape[1:] != tap_shape:
            raise ValueError(
                "all channel realizations in a batch need the same antenna shape"
            )
        output[: value.shape[0]] = value
    propagated = apply_mimo_taps_batch(samples, taps, device=device)
    output = []
    for value, frame, context, noise_rng in zip(
        propagated, tx_frames, contexts, noise_rngs, strict=True
    ):
        if time_impairments is not None:
            value = apply_legacy_time_impairments(
                value,
                frame.sample_rate_hz,
                np.random.default_rng(context.channel_seed),
                time_impairments,
            )
        snr_db = context.metadata.get("snr_db", default_snr_db)
        output.append(
            value
            if not add_time_domain_awgn or snr_db is None
            else add_awgn(value, snr_db, noise_rng)
        )
    return output
