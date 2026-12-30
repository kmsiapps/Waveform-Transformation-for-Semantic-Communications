"""DeepMIMO spatial-frequency CSI generation for ADJSCC training."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from semantic_otfs.data.csi_tr38901 import normalize_csi_power


CHANNEL_MATRICES = (
    "aoa_az",
    "aoa_el",
    "aod_az",
    "aod_el",
    "power",
    "phase",
    "delay",
    "rx_pos",
    "tx_pos",
)


def _import_deepmimo():
    try:
        import deepmimo as dm
    except ImportError as error:
        raise RuntimeError(
            "DeepMIMO v4 is required. Install the dataset-compatible release with "
            "`python -m pip install 'deepmimo @ "
            "git+https://github.com/DeepMIMO/DeepMIMO.git@v4.0.0-alpha.3'`."
        ) from error
    version = str(getattr(dm, "__version__", "unknown"))
    if not version.startswith("4."):
        raise RuntimeError(f"DeepMIMO v4 is required, found {version}")
    return dm


@contextmanager
def _local_scenario_root(scenarios_root: Path):
    """Point DeepMIMO alpha releases at a read-only external scenario root.

    The v4 alpha loader resolves scenario paths relative to the process working
    directory and also parses scene/material metadata that is irrelevant to
    channel generation. Some downloaded v4 scenario revisions use newer
    scene/material schemas. We override only those path and visualization
    hooks while leaving the ray-path and channel generators unchanged.
    """

    import deepmimo.generator.core as core

    old_values = (
        core.get_scenario_folder,
        core.get_params_path,
        core.Scene.__dict__["from_data"],
        core.MaterialList.__dict__["from_dict"],
    )
    core.get_scenario_folder = lambda name: str(scenarios_root / name)
    core.get_params_path = lambda name: str(scenarios_root / name / "params.json")
    core.Scene.from_data = classmethod(lambda cls, *args, **kwargs: None)
    core.MaterialList.from_dict = classmethod(lambda cls, *args, **kwargs: None)
    try:
        yield
    finally:
        (
            core.get_scenario_folder,
            core.get_params_path,
            core.Scene.from_data,
            core.MaterialList.from_dict,
        ) = old_values


def build_split_plan(
    split_counts: dict[str, int],
    receiver_sizes: dict[int, int],
    transmitter_set_ids: Iterable[int],
    seed: int,
) -> dict[str, dict[int, np.ndarray]]:
    """Assign user positions without overlap and expand each over all BSs."""

    transmitter_set_ids = tuple(int(value) for value in transmitter_set_ids)
    receiver_set_ids = tuple(sorted(int(value) for value in receiver_sizes))
    expansion = len(transmitter_set_ids)
    if not expansion or not receiver_set_ids:
        raise ValueError("at least one transmitter and receiver set is required")

    users_per_split = {}
    for split, count in split_counts.items():
        if int(count) % expansion:
            raise ValueError(
                f"{split} count {count} must be divisible by {expansion} transmitter sets"
            )
        users_per_split[split] = int(count) // expansion

    allocations: dict[str, dict[int, int]] = {
        split: {} for split in split_counts
    }
    for split, user_count in users_per_split.items():
        base, remainder = divmod(user_count, len(receiver_set_ids))
        for position, receiver_set_id in enumerate(receiver_set_ids):
            allocations[split][receiver_set_id] = base + (position < remainder)

    rng = np.random.default_rng(int(seed))
    plan: dict[str, dict[int, np.ndarray]] = {
        split: {} for split in split_counts
    }
    for receiver_set_id in receiver_set_ids:
        required = sum(
            allocations[split][receiver_set_id] for split in split_counts
        )
        available = int(receiver_sizes[receiver_set_id])
        if required > available:
            raise ValueError(
                f"receiver set {receiver_set_id} needs {required} distinct users, "
                f"but only {available} are available"
            )
        permutation = rng.permutation(available)[:required]
        offset = 0
        for split in split_counts:
            count = allocations[split][receiver_set_id]
            plan[split][receiver_set_id] = np.sort(
                permutation[offset : offset + count].astype(np.int64)
            )
            offset += count
    return plan


def _channel_parameters(
    dm,
    *,
    num_tx_antennas: int,
    num_subcarriers: int,
    bandwidth_hz: float,
    max_paths: int,
):
    params = dm.ChannelGenParameters()
    params.bs_antenna.shape = np.asarray([int(num_tx_antennas), 1])
    params.bs_antenna.spacing = 0.5
    params.ue_antenna.shape = np.asarray([1, 1])
    params.ue_antenna.spacing = 0.5
    params.freq_domain = 1
    params.num_paths = int(max_paths)
    params.ofdm.subcarriers = int(num_subcarriers)
    params.ofdm.selected_subcarriers = np.arange(int(num_subcarriers))
    params.ofdm.bandwidth = float(bandwidth_hz)
    return params


def _generate_link_chunk(
    dm,
    scenarios_root: Path,
    scenario: str,
    transmitter_set_id: int,
    receiver_set_id: int,
    receiver_indices: np.ndarray,
    channel_parameters,
    max_paths: int,
) -> np.ndarray:
    with _local_scenario_root(scenarios_root):
        dataset = dm.load(
            scenario,
            max_paths=int(max_paths),
            tx_sets={int(transmitter_set_id): [0]},
            rx_sets={int(receiver_set_id): receiver_indices.tolist()},
            matrices=list(CHANNEL_MATRICES),
        )
    channel = dataset.compute_channels(channel_parameters)
    if channel.ndim != 4 or channel.shape[1] != 1:
        raise ValueError(f"expected DeepMIMO channel [user,1,tx,subcarrier], got {channel.shape}")
    # ADJSCC expects [sample, subcarrier, transmit antenna].
    channel = np.transpose(channel[:, 0], (0, 2, 1)).astype(np.complex64)
    return np.stack([normalize_csi_power(value) for value in channel])


def generate_deepmimo_splits(
    source_root: str | Path,
    output_dir: str | Path,
    split_counts: dict[str, int],
    *,
    scenario: str = "i3_2p4",
    transmitter_set_ids=(2, 3),
    receiver_sizes=None,
    num_tx_antennas: int = 32,
    num_subcarriers: int = 256,
    bandwidth_hz: float = 20e6,
    max_paths: int = 25,
    chunk_size: int = 512,
    seed: int = 20260824,
    overwrite: bool = False,
) -> dict[str, dict]:
    """Materialize deterministic, leakage-free DeepMIMO CSI NPY splits."""

    dm = _import_deepmimo()
    source_root = Path(source_root).resolve()
    scenarios_root = source_root / "scenarios"
    scenario_root = scenarios_root / str(scenario)
    if not (scenario_root / "params.json").exists():
        raise FileNotFoundError(scenario_root / "params.json")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if receiver_sizes is None:
        params = json.loads((scenario_root / "params.json").read_text())
        receiver_sizes = {
            int(value["id"]): int(value["num_active_points"])
            for value in params["txrx_sets"].values()
            if bool(value["is_rx"]) and not bool(value["is_tx"])
        }
    receiver_sizes = {int(key): int(value) for key, value in receiver_sizes.items()}
    transmitter_set_ids = tuple(int(value) for value in transmitter_set_ids)
    plan = build_split_plan(split_counts, receiver_sizes, transmitter_set_ids, seed)
    channel_parameters = _channel_parameters(
        dm,
        num_tx_antennas=num_tx_antennas,
        num_subcarriers=num_subcarriers,
        bandwidth_hz=bandwidth_hz,
        max_paths=max_paths,
    )

    manifests = {}
    for split, expected_count in split_counts.items():
        data_path = output_dir / f"{split}.npy"
        metadata_path = output_dir / f"{split}_links.npy"
        manifest_path = output_dir / f"{split}_manifest.json"
        if data_path.exists() and metadata_path.exists() and manifest_path.exists() and not overwrite:
            manifests[split] = json.loads(manifest_path.read_text())
            continue

        partial_data_path = data_path.with_suffix(".partial.npy")
        partial_metadata_path = metadata_path.with_suffix(".partial.npy")
        data = np.lib.format.open_memmap(
            partial_data_path,
            mode="w+",
            dtype=np.complex64,
            shape=(int(expected_count), int(num_subcarriers), int(num_tx_antennas)),
        )
        links = np.lib.format.open_memmap(
            partial_metadata_path,
            mode="w+",
            dtype=np.dtype([("tx_set", "i2"), ("rx_set", "i2"), ("rx_index", "i8")]),
            shape=(int(expected_count),),
        )
        cursor = 0
        try:
            for receiver_set_id, selected in plan[split].items():
                for transmitter_set_id in transmitter_set_ids:
                    for start in range(0, selected.size, int(chunk_size)):
                        indices = selected[start : start + int(chunk_size)]
                        values = _generate_link_chunk(
                            dm,
                            scenarios_root,
                            str(scenario),
                            transmitter_set_id,
                            receiver_set_id,
                            indices,
                            channel_parameters,
                            max_paths,
                        )
                        stop = cursor + values.shape[0]
                        data[cursor:stop] = values
                        links[cursor:stop] = [
                            (transmitter_set_id, receiver_set_id, int(index))
                            for index in indices
                        ]
                        cursor = stop
                        data.flush()
                        links.flush()
                        print(
                            f"[{split}] tx={transmitter_set_id} rx={receiver_set_id}: "
                            f"{min(start + len(indices), len(selected))}/{len(selected)} "
                            f"(total {cursor}/{expected_count})",
                            flush=True,
                        )
            if cursor != int(expected_count):
                raise RuntimeError(f"generated {cursor} samples, expected {expected_count}")
        except BaseException:
            del data
            del links
            raise
        del data
        del links
        os.replace(partial_data_path, data_path)
        os.replace(partial_metadata_path, metadata_path)

        manifest = {
            "split": str(split),
            "data": str(data_path.resolve()),
            "links": str(metadata_path.resolve()),
            "num_samples": int(expected_count),
            "shape": [int(expected_count), int(num_subcarriers), int(num_tx_antennas)],
            "dtype": "complex64",
            "source": "DeepMIMO ray tracing",
            "source_root": str(source_root),
            "scenario": str(scenario),
            "deepmimo_version": str(getattr(dm, "__version__", "unknown")),
            "transmitter_set_ids": list(transmitter_set_ids),
            "receiver_set_ids": sorted(receiver_sizes),
            "unique_user_positions": int(expected_count) // len(transmitter_set_ids),
            "split_by_user_position": True,
            "num_tx_antennas": int(num_tx_antennas),
            "num_rx_antennas": 1,
            "array": "32-element ULA with half-wavelength spacing",
            "num_subcarriers": int(num_subcarriers),
            "ofdm_bandwidth_hz": float(bandwidth_hz),
            "max_paths": int(max_paths),
            "normalization": "unit RMS power per spatial-frequency sample",
            "seed": int(seed),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        manifests[split] = manifest

    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifests, indent=2) + "\n"
    )
    return manifests
