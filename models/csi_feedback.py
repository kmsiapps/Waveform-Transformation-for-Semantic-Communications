"""Factory for CSI feedback models sharing the benchmark interface."""

from __future__ import annotations


def normalize_csi_architecture(value: str | None) -> str:
    architecture = str(value or "adjscc_csinet_plus").strip().lower().replace("-", "_")
    aliases = {
        "adjscc": "adjscc_csinet_plus",
        "adjscc_csinet+": "adjscc_csinet_plus",
        "analogdeepcmc": "analog_deepcmc",
    }
    return aliases.get(architecture, architecture)


def build_csi_feedback_model(architecture: str | None, settings: dict):
    architecture = normalize_csi_architecture(architecture)
    if architecture == "adjscc_csinet_plus":
        from models.csi_adjscc import ADJSCCCsiNetPlus, CSIModelConfig

        return ADJSCCCsiNetPlus(CSIModelConfig(**settings))
    if architecture == "analog_deepcmc":
        from models.csi_analogdeepcmc import AnalogDeepCMC, AnalogDeepCMCConfig

        return AnalogDeepCMC(AnalogDeepCMCConfig(**settings))
    raise ValueError(f"unsupported CSI feedback architecture {architecture!r}")


__all__ = ["build_csi_feedback_model", "normalize_csi_architecture"]
