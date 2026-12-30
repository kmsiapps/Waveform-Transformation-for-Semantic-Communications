"""Canonical repository, result, and temporary-output locations."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPOSITORY_ROOT / "results"
STUDIES_ROOT = RESULTS_ROOT / "studies"
TARGETS_ROOT = RESULTS_ROOT / "targets"
VALIDATION_ROOT = RESULTS_ROOT / "validation"
CATALOG_PATH = RESULTS_ROOT / "catalog.json"
TEMPORARY_ROOT = Path("/tmp/semantic_otfs")

JSAC_STUDIES = STUDIES_ROOT / "jsac"
MAGAZINE_STUDIES = STUDIES_ROOT / "magazine"
REBUTTAL_STUDIES = STUDIES_ROOT / "rebuttal"


def require_results_path(path: str | Path, label: str = "path") -> Path:
    """Resolve *path* and reject writes outside the consolidated result tree."""

    resolved = Path(path).resolve()
    root = RESULTS_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{label} must be below {root}: {resolved}")
    return resolved


def temporary_run_directory(run_id: str) -> Path:
    """Return the standard disposable directory for one run or smoke check."""

    clean = str(run_id).strip().replace("/", "-")
    if not clean or clean in {".", ".."}:
        raise ValueError("run_id must be a nonempty path-safe name")
    return TEMPORARY_ROOT / clean
