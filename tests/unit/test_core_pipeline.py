from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_otfs.channels.base import Channel
from semantic_otfs.models.base import ModelAdapter
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_experiment
from semantic_otfs.store import RunStore
from semantic_otfs.tasks.base import Task
from semantic_otfs.transports.simulation import SimulationTransport
from semantic_otfs.types import (
    ChannelRealization,
    EncodedPayload,
    RecoveredSymbols,
    TaskSample,
    TrialContext,
    TxFrame,
)
from semantic_otfs.waveforms.base import Waveform


class ArrayTask(Task):
    name = "array"

    def load_sample(self, sample_id):
        value = float(sample_id)
        array = np.array([value, value + 1.0], dtype=np.float32)
        return TaskSample(sample_id=sample_id, model_input=array, target=array)

    def default_metrics(self):
        return ("mse",)

    def evaluate(self, sample, output, encoded, recovered, tx_frame, metric_names=None):
        del encoded, recovered, tx_frame, metric_names
        return {"mse": float(np.mean((sample.target - output) ** 2))}


class IdentityModel(ModelAdapter):
    name = "identity"

    def __init__(self):
        self.encode_calls = 0
        self.decode_batch_sizes = []

    def encode(self, model_input):
        self.encode_calls += 1
        return EncodedPayload(np.asarray(model_input, dtype=np.complex64))

    def decode(self, recovered, encoded_metadata):
        del encoded_metadata
        return recovered.symbols.real.astype(np.float32)

    def decode_batch(self, recovered_batch, encoded_metadata_batch):
        self.decode_batch_sizes.append(len(recovered_batch))
        return super().decode_batch(recovered_batch, encoded_metadata_batch)


class IdentityWaveform(Waveform):
    name = "identity"

    def transmit(self, payload, context):
        del context
        return TxFrame(payload.symbols.copy(), sample_rate_hz=1.0)

    def receive(self, received, receiver, tx_frame, context):
        del receiver, tx_frame, context
        return RecoveredSymbols(received.samples.copy())


class IdentityChannel(Channel):
    name = "identity"

    def realize(self, tx_frame, context, rng):
        del tx_frame, context, rng
        return ChannelRealization(metadata={"identity": True})

    def propagate(self, tx_frame, realization, context, noise_rng):
        del realization, context, noise_rng
        return tx_frame.samples.copy()


def make_trial(trial_id, condition="loopback"):
    return TrialContext(
        trial_id=trial_id,
        sample_id=str(trial_id),
        condition_id=condition,
        base_seed=100 + trial_id,
        channel_seed=200 + trial_id,
        noise_seed=300 + trial_id,
        transform_seed=400 + trial_id,
    )


class CorePipelineTest(unittest.TestCase):
    def test_sequential_runner_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore(Path(temporary) / "run")
            components = {
                "task": ArrayTask(),
                "model": IdentityModel(),
                "waveform": IdentityWaveform(),
                "transport": SimulationTransport(IdentityChannel()),
                "receiver": Receiver(),
                "store": store,
            }
            trials = [make_trial(0), make_trial(1)]
            run_experiment(trials, **components)
            run_experiment(trials, **components)

            trial_lines = store.trials_csv.read_text(encoding="utf-8").strip().splitlines()
            metric_lines = store.metrics_csv.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(trial_lines), 3)
            self.assertEqual(len(metric_lines), 3)
            self.assertEqual(store.completed_trial_keys(), {("loopback", 0), ("loopback", 1)})

    def test_batch_runner_reuses_encoding_and_tx_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = IdentityModel()
            store = RunStore(Path(temporary) / "run")
            trials = [
                TrialContext(
                    trial_id=index,
                    sample_id="1",
                    condition_id="same",
                    base_seed=1,
                    channel_seed=100 + index,
                    noise_seed=200 + index,
                    transform_seed=7,
                )
                for index in range(5)
            ]
            run_experiment(
                trials,
                task=ArrayTask(),
                model=model,
                waveform=IdentityWaveform(),
                transport=SimulationTransport(IdentityChannel()),
                receiver=Receiver(),
                store=store,
                batch_size=3,
            )
            self.assertEqual(model.encode_calls, 1)
            self.assertEqual(model.decode_batch_sizes, [3, 2])


if __name__ == "__main__":
    unittest.main()
