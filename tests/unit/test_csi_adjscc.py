import numpy as np
import torch

from models.csi_adjscc import ADJSCCCsiNetPlus, CSIModelConfig
from models.csi_analogdeepcmc import AnalogDeepCMC, AnalogDeepCMCConfig
from semantic_otfs.data.csi_tr38901 import taps_to_frequency_response
from semantic_otfs.types import RecoveredSymbols


def test_adjscc_csi_encoder_decoder_interface():
    model = ADJSCCCsiNetPlus(
        CSIModelConfig(feedback_symbols=16, adaptive_snr=True, refine_blocks=1)
    ).eval()
    csi = torch.complex(torch.randn(2, 256, 32), torch.randn(2, 256, 32))
    with torch.inference_mode():
        symbols, rms = model.encode_csi(csi, torch.tensor([-5.0, 5.0]))
        output = model.decode_symbols(symbols, rms, torch.tensor([-5.0, 5.0]))
    assert symbols.shape == (2, 16)
    assert output.shape == csi.shape
    assert torch.allclose(symbols.abs().square().mean(1), torch.ones(2), atol=1e-5)


def test_analogdeepcmc_encoder_decoder_interface():
    config = AnalogDeepCMCConfig(
        feedback_symbols=8, hidden_channels=8, residual_blocks=1
    )
    model = AnalogDeepCMC(config).eval()
    csi = torch.complex(torch.randn(2, 256, 32), torch.randn(2, 256, 32))
    with torch.inference_mode():
        symbols, rms = model.encode_csi(csi, 10.0)
        output = model.decode_symbols(symbols, rms, 10.0)
    assert config.latent_shape == (2, 8, 1)
    assert symbols.shape == (2, 8)
    assert output.shape == csi.shape
    assert torch.allclose(symbols.abs().square().mean(1), torch.ones(2), atol=1e-5)


def test_analogdeepcmc_k32_uses_eight_feature_maps():
    config = AnalogDeepCMCConfig(feedback_symbols=32)
    assert config.latent_shape == (8, 8, 1)


def test_analogdeepcmc_paper_domain_roundtrip():
    config = AnalogDeepCMCConfig(
        csi_domain="delay_spatial", input_scaling="rms"
    )
    model = AnalogDeepCMC(config)
    csi = torch.complex(torch.randn(2, 256, 32), torch.randn(2, 256, 32))
    recovered = model.from_model_domain(model.to_model_domain(csi))
    normalized, rms = model.normalize_csi(csi)
    denormalized = model.denormalize_csi(normalized, rms)
    assert config.feedback_symbols == 16
    assert config.latent_shape == (4, 8, 1)
    assert torch.allclose(recovered, csi, atol=1e-5)
    assert torch.allclose(denormalized, csi, atol=1e-5)


def test_taps_to_frequency_response_restores_reference_lag():
    class Realization:
        reference_delay_samples = 2
        taps = np.zeros((5, 1, 1), dtype=np.complex64)

    realization = Realization()
    realization.taps[2, 0, 0] = 1.0
    response = taps_to_frequency_response(realization, 16)
    np.testing.assert_allclose(response, np.ones((16, 1)), atol=1e-6)


def test_codec_checkpoint_roundtrip(tmp_path):
    from semantic_otfs.models.csi_adjscc import ADJSCCCsiCodec

    config = CSIModelConfig(feedback_symbols=8, adaptive_snr=False, refine_blocks=1)
    model = ADJSCCCsiNetPlus(config)
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"model_config": config.to_dict(), "model_state_dict": model.state_dict()},
        checkpoint,
    )
    codec = ADJSCCCsiCodec(checkpoint, snr_db=0.0)
    codec.load("cpu")
    value = (np.random.default_rng(1).normal(size=(256, 32)) + 1j * np.random.default_rng(2).normal(size=(256, 32))).astype(np.complex64)
    encoded = codec.encode(value)
    output = codec.decode(RecoveredSymbols(encoded.symbols.copy()), encoded.metadata)
    assert encoded.symbols.shape == (8,)
    assert output.shape == value.shape
    assert np.isfinite(output).all()


def test_codec_loads_analogdeepcmc_checkpoint(tmp_path):
    from semantic_otfs.models.csi_adjscc import ADJSCCCsiCodec

    config = AnalogDeepCMCConfig(
        feedback_symbols=8, hidden_channels=8, residual_blocks=1
    )
    model = AnalogDeepCMC(config)
    checkpoint = tmp_path / "analogdeepcmc.pt"
    torch.save(
        {
            "model_architecture": model.architecture_name,
            "model_config": config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        checkpoint,
    )
    codec = ADJSCCCsiCodec(checkpoint, snr_db=10.0)
    codec.load("cpu")
    rng = np.random.default_rng(3)
    value = (rng.normal(size=(256, 32)) + 1j * rng.normal(size=(256, 32))).astype(
        np.complex64
    )
    encoded = codec.encode(value)
    output = codec.decode(RecoveredSymbols(encoded.symbols.copy()), encoded.metadata)
    assert codec.name == "analog_deepcmc"
    assert encoded.symbols.shape == (8,)
    assert output.shape == value.shape
    assert np.isfinite(output).all()


def test_packed_codec_concatenates_and_restores_csi_sources(tmp_path):
    from semantic_otfs.models.csi_adjscc import PackedADJSCCCsiCodec

    config = AnalogDeepCMCConfig(
        feedback_symbols=8, hidden_channels=8, residual_blocks=1
    )
    model = AnalogDeepCMC(config)
    checkpoint = tmp_path / "analogdeepcmc.pt"
    torch.save(
        {
            "model_architecture": model.architecture_name,
            "model_config": config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        checkpoint,
    )
    codec = PackedADJSCCCsiCodec(
        checkpoint, snr_db=10.0, sources_per_packet=3, model_batch_size=2
    )
    codec.load("cpu")
    rng = np.random.default_rng(4)
    packet = (
        rng.normal(size=(3, 256, 32))
        + 1j * rng.normal(size=(3, 256, 32))
    ).astype(np.complex64)
    encoded = codec.encode({"csi": packet, "target_index": 1})
    output = codec.decode(RecoveredSymbols(encoded.symbols.copy()), encoded.metadata)
    all_outputs = codec.decode_all_sources_batch(
        [RecoveredSymbols(encoded.symbols.copy())], [encoded.metadata]
    )[0]
    assert encoded.symbols.shape == (24,)
    assert encoded.metadata["packed_sources"] == 3
    assert encoded.metadata["target_source_index"] == 1
    assert output.shape == packet.shape[1:]
    assert all_outputs.shape == packet.shape
    assert np.isfinite(output).all()
    assert np.isfinite(all_outputs).all()
    np.testing.assert_allclose(output, all_outputs[1], rtol=1e-5, atol=1e-6)
