"""Representative 10-dB mechanism diagnostics for the multi-image study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_otfs.metrics import compute_esnr
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.statistics import gaussianity_test
from semantic_otfs.studies.jsac_analysis import (
    _save_hessian_q_vulnerability_figure,
    _save_symbol_covariance_q_figure,
)
from semantic_otfs.studies.jsac_diagnostics import (
    COVARIANCE_CHANNELS,
    _covariances,
    _decoder_mse,
    _histogram,
    _qforms,
    _recover_noisy_and_clean,
    _save_covariance_comparison,
    _save_covariance_plots,
    _save_matrix_csv,
    _save_plots,
)
from semantic_otfs.studies.jsac_multi_image import (
    _images,
    _input_snr,
    _merged_root,
    _seed_triplet,
    resolve_run_root,
)
from semantic_otfs.studies.jsac_new import (
    CHANNELS,
    WAVEFORMS,
    _receiver_config,
    build_channel,
)
from semantic_otfs.tasks import ImageReconstructionTask
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform


DIAGNOSTIC_SNR_DB = 10
DIAGNOSTIC_SCS_KHZ = 15
DIAGNOSTIC_TRIALS_PER_CHANNEL = 16
COVARIANCE_TRIALS_PER_CHANNEL = 1


def _selected_trials(config: dict, repository_root: Path, image: str) -> dict[str, list[int]]:
    path = _merged_root(
        config, repository_root, DIAGNOSTIC_SNR_DB, "ZF", DIAGNOSTIC_SCS_KHZ
    ) / "metrics.csv"
    frame = pd.read_csv(path)
    frame = frame[
        (frame["metric_name"] == "esnr")
        & (frame["sample_id"] == image)
        & frame["condition_id"].str.endswith("/raw")
    ].copy()
    frame["channel"] = frame["condition_id"].str.split("/", n=1).str[0]
    frame["distance"] = np.abs(frame["value"] - DIAGNOSTIC_SNR_DB)
    selected = {}
    for channel in CHANNELS:
        values = (
            frame[frame["channel"] == channel]
            .nsmallest(DIAGNOSTIC_TRIALS_PER_CHANNEL, "distance")["trial_id"]
            .astype(int)
            .tolist()
        )
        if len(values) != DIAGNOSTIC_TRIALS_PER_CHANNEL:
            raise RuntimeError(f"not enough paired diagnostic trials for {channel}")
        selected[channel] = values
    return selected


def _selected_covariance_trials(
    config: dict,
    repository_root: Path,
    image: str,
    model_snr_db: int,
) -> dict[str, list[int]]:
    path = _merged_root(
        config, repository_root, int(model_snr_db), "MMSE", DIAGNOSTIC_SCS_KHZ
    ) / "metrics.csv"
    frame = pd.read_csv(path)
    frame = frame[
        (frame["metric_name"] == "esnr")
        & (frame["sample_id"] == image)
        & frame["condition_id"].str.endswith("/raw")
    ].copy()
    frame["channel"] = frame["condition_id"].str.split("/", n=1).str[0]
    frame["distance"] = np.abs(frame["value"] - int(model_snr_db))
    selected = {}
    for channel in COVARIANCE_CHANNELS:
        values = (
            frame[frame["channel"] == channel]
            .nsmallest(COVARIANCE_TRIALS_PER_CHANNEL, "distance")["trial_id"]
            .astype(int)
            .tolist()
        )
        if len(values) != COVARIANCE_TRIALS_PER_CHANNEL:
            raise RuntimeError(
                f"not enough covariance trials for {model_snr_db}/{channel}"
            )
        selected[channel] = values
    return selected


def _load_derived(output: Path):
    trace_path = output / "trace_samples.csv"
    histogram_path = output / "error_histograms.csv"
    if not trace_path.is_file() or not histogram_path.is_file():
        return None
    histogram_frame = pd.read_csv(histogram_path)
    histograms = {
        waveform: {
            "center": part["center"].to_numpy(np.float64),
            "density": part["density"].to_numpy(np.float64),
        }
        for waveform, part in histogram_frame.groupby("waveform", sort=False)
    }
    return pd.read_csv(trace_path).to_dict("records"), histograms


def generate_10db_diagnostics(config: dict, repository_root: str | Path) -> list[Path]:
    """Generate or replot the four canonical 10-dB mechanism panels.

    These panels intentionally use the first Kodak image and matched 15-kHz
    ZF trials.  They explain the mechanism; the multi-image performance curves
    and inferential tables remain based on all 24 images, channels, and SCSs.
    """

    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    output = run_root / "analysis" / "diagnostics" / "ZF"
    output.mkdir(parents=True, exist_ok=True)
    active = dict(config)
    active["model_snr_db"] = DIAGNOSTIC_SNR_DB
    image = _images(config, repository_root)[0]
    image_index = 0
    selected = _selected_trials(config, repository_root, image)
    derived = _load_derived(output)

    if derived is None:
        task = ImageReconstructionTask(repository_root)
        sample = task.load_sample(image)
        model = SemanticImageCodec(DIAGNOSTIC_SNR_DB, repository_root / "logs")
        model.load(config["device"])
        try:
            encoded = model.encode(sample.model_input)
            latent_shape = tuple(encoded.metadata["latent_shape"])
            gt = np.asarray(encoded.symbols).reshape(latent_shape)
            gt_flat = np.asarray(encoded.symbols, dtype=np.complex64)
            trace_rows = []
            histogram_by_waveform = {}
            histogram_rows = []
            gaussian_rows = []
            channel_objects = {
                name: build_channel(
                    name,
                    config["device"],
                    config.get("channel_generation_device", config["device"]),
                    int(config.get("channel_generation_batch_size", 512)),
                    config.get("legacy_phy"),
                    float(config["tdl_delay_spread_ns"]),
                )
                for name in CHANNELS
            }
            trial_count = int(config["trials_per_image_channel_scs"])
            for waveform_name in WAVEFORMS:
                recovered_values = []
                labels = []
                for channel_index, channel_name in enumerate(CHANNELS):
                    channel = channel_objects[channel_name]
                    waveform = FramedMIMOWaveform(
                        waveform_name, DIAGNOSTIC_SNR_DB, DIAGNOSTIC_SCS_KHZ
                    )
                    receiver = Receiver(
                        config=_receiver_config(config),
                        layout=waveform.layout,
                        equalizer="ZF",
                        device=config["device"],
                    )
                    for trial_id in selected[channel_name]:
                        local_trial = int(trial_id) % trial_count
                        seeds = _seed_triplet(
                            int(config["seed"]), channel_index, image_index, local_trial
                        )
                        context = TrialContext(
                            trial_id=int(trial_id),
                            sample_id=image,
                            condition_id=f"{channel_name}/{waveform_name}",
                            base_seed=int(config["seed"]),
                            channel_seed=int(seeds[1]),
                            noise_seed=int(seeds[2]),
                            transform_seed=int(config["seed"]),
                            metadata={
                                "model_snr_db": DIAGNOSTIC_SNR_DB,
                                "channel": channel_name,
                                "waveform": waveform_name,
                                "equalizer": "ZF",
                                "scs_khz": DIAGNOSTIC_SCS_KHZ,
                                "image_index": image_index,
                                "local_trial": local_trial,
                                "snr_db": _input_snr(
                                    config,
                                    DIAGNOSTIC_SNR_DB,
                                    "ZF",
                                    channel_index,
                                    image_index,
                                    local_trial,
                                ),
                            },
                        )
                        frame = waveform.transmit(encoded, context)
                        realization = channel.realize(
                            frame,
                            context,
                            np.random.default_rng(context.channel_seed),
                        )
                        noisy, _ = _recover_noisy_and_clean(
                            waveform, receiver, frame, realization, context, channel
                        )
                        recovered_values.append(noisy)
                        labels.append((channel_name, int(trial_id)))

                recovered_values = np.asarray(recovered_values, dtype=np.complex64)
                total_error = recovered_values - gt_flat[None, :]
                q_total = _qforms(gt, total_error, model.decoder, model.device)
                decoder_mse = _decoder_mse(
                    gt,
                    recovered_values,
                    sample.target,
                    model.decoder,
                    model.device,
                )
                for index, (channel_name, trial_id) in enumerate(labels):
                    trace_rows.append(
                        {
                            "equalizer": "ZF",
                            "waveform": waveform_name,
                            "channel": channel_name,
                            "trial_id": trial_id,
                            "sample_id": image,
                            "esnr_db": compute_esnr(gt_flat, recovered_values[index]),
                            "trace_q_error": q_total[index],
                            "decoder_mse": decoder_mse[index],
                        }
                    )
                standardized, centers, density = _histogram(total_error)
                histogram_by_waveform[waveform_name] = {
                    "center": centers,
                    "density": density,
                }
                histogram_rows.extend(
                    {
                        "waveform": waveform_name,
                        "center": center,
                        "density": value,
                        "standardization": "per-realization mean/std",
                    }
                    for center, value in zip(centers, density, strict=True)
                )
                sample_for_test = standardized[
                    :: max(1, standardized.size // 1_000_000)
                ]
                gaussian_rows.append(
                    {
                        "waveform": waveform_name,
                        "standardization": "per-realization mean/std",
                        **gaussianity_test(sample_for_test),
                    }
                )

            pd.DataFrame(trace_rows).to_csv(output / "trace_samples.csv", index=False)
            pd.DataFrame(histogram_rows).to_csv(
                output / "error_histograms.csv", index=False
            )
            pd.DataFrame(gaussian_rows).to_csv(
                output / "gaussianity_tests.csv", index=False
            )
        finally:
            model.close()
    else:
        trace_rows, histogram_by_waveform = derived

    _save_plots(
        run_root,
        "ZF",
        trace_rows,
        {},
        histogram_by_waveform,
        DIAGNOSTIC_SNR_DB,
    )
    hessian = _save_hessian_q_vulnerability_figure(
        active, repository_root, run_root / "figures"
    )
    covariance_q = _save_symbol_covariance_q_figure(
        active, repository_root, run_root / "figures"
    )
    provenance = {
        "status": "completed",
        "scope": "representative mechanism diagnostic",
        "model_snr_db": DIAGNOSTIC_SNR_DB,
        "equalizer": "ZF",
        "scs_khz": DIAGNOSTIC_SCS_KHZ,
        "image": image,
        "channels": list(CHANNELS),
        "trials_per_channel": DIAGNOSTIC_TRIALS_PER_CHANNEL,
        "selected_trial_ids": selected,
        "selection": "paired OFDM trials nearest 10-dB ESNR",
        "performance_inference_uses_all_images": True,
    }
    (run_root / "analysis" / "diagnostics" / "manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs = [
        run_root / "figures" / "Error_Distribution_10dB.pdf",
        run_root / "figures" / "Trace_10dB.pdf",
    ]
    if hessian is not None:
        outputs.append(hessian)
    if covariance_q is not None:
        outputs.append(covariance_q)
    return outputs


def generate_covariance_diagnostics(
    config: dict, repository_root: str | Path
) -> list[Path]:
    """Generate representative MMSE covariance panels for every model SNR.

    Each panel uses one image and one paired channel realization. Covariance
    samples are the latent spatial locations within that realization. This
    preserves realization-specific off-diagonal structure instead of averaging
    its signed entries across channel draws or heterogeneous environments.
    """

    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    image = _images(config, repository_root)[0]
    image_index = 0
    trial_count = int(config["trials_per_image_channel_scs"])
    outputs: list[Path] = []
    manifest_rows = []

    for model_snr_db in map(int, config["model_snr_db"]):
        selected = _selected_covariance_trials(
            config, repository_root, image, model_snr_db
        )
        analysis_root = (
            run_root
            / "analysis"
            / "diagnostics"
            / "MMSE"
            / f"snr_{model_snr_db}"
            / "covariance"
        )
        analysis_root.mkdir(parents=True, exist_ok=True)
        selection_path = analysis_root / "selection.json"
        selection_record = {
            "image": image,
            "model_snr_db": model_snr_db,
            "equalizer": "MMSE",
            "scs_khz": DIAGNOSTIC_SCS_KHZ,
            "selection": "one paired OFDM trial nearest model-SNR ESNR",
            "selected_trial_ids": selected,
        }
        cache_is_current = False
        if selection_path.is_file():
            try:
                cache_is_current = (
                    json.loads(selection_path.read_text(encoding="utf-8"))
                    == selection_record
                )
            except (json.JSONDecodeError, OSError):
                cache_is_current = False
        model = SemanticImageCodec(model_snr_db, repository_root / "logs")
        model.load(config["device"])
        try:
            task = ImageReconstructionTask(repository_root)
            sample = task.load_sample(image)
            encoded = model.encode(sample.model_input)
            latent_shape = tuple(encoded.metadata["latent_shape"])
            gt_flat = np.asarray(encoded.symbols, dtype=np.complex64)
            for channel_name in COVARIANCE_CHANNELS:
                channel_index = CHANNELS.index(channel_name)
                channel = build_channel(
                    channel_name,
                    config["device"],
                    config.get("channel_generation_device", config["device"]),
                    int(config.get("channel_generation_batch_size", 512)),
                    config.get("legacy_phy"),
                    float(config["tdl_delay_spread_ns"]),
                )
                channel_root = analysis_root / channel_name
                channel_root.mkdir(parents=True, exist_ok=True)
                artifacts_by_waveform = {}
                for waveform_name in WAVEFORMS:
                    required = [
                        channel_root / f"{waveform_name}_{name}.csv"
                        for name in (
                            "error_channel_cov",
                            "error_spatial_cov",
                            "error_power_map",
                            "residual_channel_cov",
                            "residual_spatial_cov",
                            "residual_power_map",
                            "noise_channel_cov",
                            "noise_spatial_cov",
                            "noise_power_map",
                        )
                    ]
                    if cache_is_current and all(path.is_file() for path in required):
                        artifacts_by_waveform[waveform_name] = {
                            path.stem[len(waveform_name) + 1 :]: np.loadtxt(
                                path, delimiter=","
                            )
                            for path in required
                        }
                        continue

                    waveform = FramedMIMOWaveform(
                        waveform_name, model_snr_db, DIAGNOSTIC_SCS_KHZ
                    )
                    receiver = Receiver(
                        config=_receiver_config(config),
                        layout=waveform.layout,
                        equalizer="MMSE",
                        device=config["device"],
                    )
                    recovered_values = []
                    clean_values = []
                    for trial_id in selected[channel_name]:
                        local_trial = int(trial_id) % trial_count
                        seeds = _seed_triplet(
                            int(config["seed"]), channel_index, image_index, local_trial
                        )
                        context = TrialContext(
                            trial_id=int(trial_id),
                            sample_id=image,
                            condition_id=f"{channel_name}/{waveform_name}",
                            base_seed=int(config["seed"]),
                            channel_seed=int(seeds[1]),
                            noise_seed=int(seeds[2]),
                            transform_seed=int(config["seed"]),
                            metadata={
                                "model_snr_db": model_snr_db,
                                "channel": channel_name,
                                "waveform": waveform_name,
                                "equalizer": "MMSE",
                                "scs_khz": DIAGNOSTIC_SCS_KHZ,
                                "image_index": image_index,
                                "local_trial": local_trial,
                                "snr_db": _input_snr(
                                    config,
                                    model_snr_db,
                                    "MMSE",
                                    channel_index,
                                    image_index,
                                    local_trial,
                                ),
                            },
                        )
                        frame = waveform.transmit(encoded, context)
                        realization = channel.realize(
                            frame,
                            context,
                            np.random.default_rng(context.channel_seed),
                        )
                        noisy, clean = _recover_noisy_and_clean(
                            waveform, receiver, frame, realization, context, channel
                        )
                        recovered_values.append(noisy)
                        clean_values.append(clean)
                    recovered = np.asarray(recovered_values, dtype=np.complex64)
                    clean = np.asarray(clean_values, dtype=np.complex64)
                    total_error = recovered - gt_flat[None, :]
                    residual_error = clean - gt_flat[None, :]
                    noise_error = recovered - clean
                    artifacts = _covariances(
                        total_error,
                        residual_error,
                        noise_error,
                        latent_shape,
                    )
                    artifacts_by_waveform[waveform_name] = artifacts
                    for name, matrix in artifacts.items():
                        _save_matrix_csv(
                            channel_root / f"{waveform_name}_{name}.csv", matrix
                        )

                outputs.extend(
                    _save_covariance_plots(
                        run_root,
                        "MMSE",
                        artifacts_by_waveform,
                        model_snr_db,
                        channel_name,
                    )
                )
                if channel_name == "UMa" and model_snr_db == DIAGNOSTIC_SNR_DB:
                    outputs.append(
                        _save_covariance_comparison(
                            run_root,
                            artifacts_by_waveform,
                            model_snr_db,
                            channel_name,
                        )
                    )
                manifest_rows.append(
                    {
                        "model_snr_db": model_snr_db,
                        "channel": channel_name,
                        "image": image,
                        "equalizer": "MMSE",
                        "scs_khz": DIAGNOSTIC_SCS_KHZ,
                        "trials": COVARIANCE_TRIALS_PER_CHANNEL,
                        "selected_trial_ids": selected[channel_name],
                    }
                )
            selection_path.write_text(
                json.dumps(selection_record, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        finally:
            model.close()

    manifest = {
        "status": "completed",
        "scope": "representative single-image, single-realization covariance",
        "covariance_samples": "latent spatial locations within one realization",
        "shared_color_scale": "within SNR/channel/component across waveforms",
        "rows": manifest_rows,
        "figures": [str(path.relative_to(run_root)) for path in outputs],
    }
    manifest_path = run_root / "analysis" / "diagnostics" / "MMSE" / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return outputs
