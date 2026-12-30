"""Readable, sequential experiment flow."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice

from semantic_otfs.types import TrialContext, TrialResult


CHANNEL_METADATA_FIELDS = (
    "standard",
    "implementation",
    "sionna_version",
    "sionna_device",
    "family",
    "profile",
    "scenario",
    "los",
    "indoor",
    "distance_2d_m",
    "distance_3d_m",
    "delay_spread_s",
    "carrier_frequency_hz",
    "sampling_rate_hz",
    "num_discrete_taps",
    "seed",
)


def _channel_metadata(received):
    truth = getattr(received, "channel_truth", None)
    metadata = getattr(truth, "metadata", {}) or {}
    return {key: metadata[key] for key in CHANNEL_METADATA_FIELDS if key in metadata}


def run_trial(
    trial: TrialContext,
    task,
    model,
    waveform,
    transport,
    receiver,
    metric_names=None,
) -> TrialResult:
    sample = task.load_sample(trial.sample_id)
    model_input = task.prepare_model_input(sample)
    encoded = model.encode(model_input)
    tx_frame = waveform.transmit(encoded, trial)
    received = transport.transmit(tx_frame, trial)
    recovered = waveform.receive(received, receiver, tx_frame, trial)
    prediction = model.decode(recovered, encoded.metadata)
    output = task.postprocess_output(prediction, sample)
    metrics = task.evaluate(
        sample,
        output,
        encoded,
        recovered,
        tx_frame,
        metric_names=metric_names,
    )
    return TrialResult(
        trial_id=trial.trial_id,
        condition_id=trial.condition_id,
        sample_id=trial.sample_id,
        metrics=metrics,
        metadata={
            "task": task.name,
            "model": model.name,
            "waveform": waveform.name,
            "transport": transport.name,
            "trial": trial.metadata,
            "channel_realization": _channel_metadata(received),
        },
    )


def run_experiment(
    trials: Iterable[TrialContext],
    task,
    model,
    waveform,
    transport,
    receiver,
    store,
    metric_names=None,
    device: str | None = None,
    batch_size: int = 1,
) -> None:
    model.load(device)
    transport.open()
    try:
        _run_pending(
            trials,
            task,
            model,
            waveform,
            transport,
            receiver,
            store,
            metric_names,
            batch_size,
            sample_cache={},
            encoded_cache={},
            frame_cache={},
        )
    finally:
        transport.close()
        model.close()
        store.finalize()


def run_study(
    conditions,
    task,
    model,
    store,
    metric_names=None,
    device: str | None = None,
    batch_size: int = 1,
) -> None:
    """Run multiple waveform/channel conditions while loading the model once.

    Each condition is ``(trials, waveform, transport, receiver)``. Caches are
    shared, so an image is encoded once and an invariant transmit frame is
    reused across all channel realizations of that condition.
    """

    sample_cache = {}
    encoded_cache = {}
    frame_cache = {}
    model.load(device)
    try:
        for trials, waveform, transport, receiver in conditions:
            transport.open()
            try:
                _run_pending(
                    trials,
                    task,
                    model,
                    waveform,
                    transport,
                    receiver,
                    store,
                    metric_names,
                    batch_size,
                    sample_cache,
                    encoded_cache,
                    frame_cache,
                )
            finally:
                transport.close()
    finally:
        model.close()
        store.finalize()


def _run_pending(
    trials,
    task,
    model,
    waveform,
    transport,
    receiver,
    store,
    metric_names,
    batch_size,
    sample_cache,
    encoded_cache,
    frame_cache,
):
    trials = list(trials)
    if not trials:
        return
    # Generate standardized channels in canonical, fixed batches before
    # filtering completed trials. Batch boundaries therefore remain identical
    # after a resume and across every paired waveform condition.
    first = trials[0]
    if first.sample_id not in sample_cache:
        sample_cache[first.sample_id] = task.load_sample(first.sample_id)
    if first.sample_id not in encoded_cache:
        model_input = task.prepare_model_input(sample_cache[first.sample_id])
        encoded_cache[first.sample_id] = model.encode(model_input)
    first_frame_key = (first.sample_id, first.condition_id, first.transform_seed)
    if first_frame_key not in frame_cache:
        frame_cache[first_frame_key] = waveform.transmit(
            encoded_cache[first.sample_id], first
        )
    prime = getattr(transport, "prime", None)
    if prime is not None:
        prime(frame_cache[first_frame_key], trials, batch_size)

    completed = store.completed_trial_keys()
    pending = (
        trial
        for trial in trials
        if (trial.condition_id, trial.trial_id) not in completed
    )
    while True:
        contexts = list(islice(pending, max(1, int(batch_size))))
        if not contexts:
            break

        for sample_id in dict.fromkeys(context.sample_id for context in contexts):
            if sample_id not in sample_cache:
                sample_cache[sample_id] = task.load_sample(sample_id)

        missing = [
            sample_id
            for sample_id in dict.fromkeys(context.sample_id for context in contexts)
            if sample_id not in encoded_cache
        ]
        if missing:
            inputs = [
                task.prepare_model_input(sample_cache[sample_id])
                for sample_id in missing
            ]
            encoded_cache.update(zip(missing, model.encode_batch(inputs), strict=True))

        frames = []
        for context in contexts:
            key = (context.sample_id, context.condition_id, context.transform_seed)
            if key not in frame_cache:
                frame_cache[key] = waveform.transmit(
                    encoded_cache[context.sample_id], context
                )
            frames.append(frame_cache[key])

        received_batch = transport.transmit_batch(frames, contexts)
        recovered_batch = waveform.receive_batch(
            received_batch, receiver, frames, contexts
        )
        predictions = model.decode_batch(
            recovered_batch,
            [encoded_cache[context.sample_id].metadata for context in contexts],
        )
        for context, frame, received, recovered, prediction in zip(
            contexts, frames, received_batch, recovered_batch, predictions, strict=True
        ):
            sample = sample_cache[context.sample_id]
            encoded = encoded_cache[context.sample_id]
            output = task.postprocess_output(prediction, sample)
            metrics = task.evaluate(
                sample,
                output,
                encoded,
                recovered,
                frame,
                metric_names=metric_names,
            )
            store.append_trial(
                TrialResult(
                    trial_id=context.trial_id,
                    condition_id=context.condition_id,
                    sample_id=context.sample_id,
                    metrics=metrics,
                    metadata={
                        "task": task.name,
                        "model": model.name,
                        "waveform": waveform.name,
                        "transport": transport.name,
                        "trial": context.metadata,
                        "channel_realization": _channel_metadata(received),
                    },
                )
            )
