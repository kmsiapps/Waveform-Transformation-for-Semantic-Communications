"""Append-safe result storage under a single run directory."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from semantic_otfs.types import TrialResult


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.figures_dir = self.run_dir / "figures"
        self.artifacts_dir = self.run_dir / "artifacts"
        self.logs_dir = self.run_dir / "logs"
        self.records_dir = self.run_dir / "records"
        for path in (
            self.run_dir,
            self.figures_dir,
            self.artifacts_dir,
            self.logs_dir,
            self.records_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.trials_csv = self.run_dir / "trials.csv"
        self.metrics_csv = self.run_dir / "metrics.csv"

    def write_config(self, config: dict[str, Any]) -> None:
        self._write_json(self.run_dir / "config.json", config)

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self._write_json(self.run_dir / "manifest.json", manifest)

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    def completed_trial_keys(self) -> set[tuple[str, int]]:
        return {
            (str(record["condition_id"]), int(record["trial_id"]))
            for record in self._records()
        }

    def _records(self) -> list[dict[str, Any]]:
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.records_dir.glob("*.json"))
        ]

    @staticmethod
    def _record_name(condition_id: str, trial_id: int) -> str:
        digest = hashlib.sha1(str(condition_id).encode()).hexdigest()[:10]
        return f"{digest}_{int(trial_id):08d}.json"

    def append_trial(self, result: TrialResult) -> None:
        path = self.records_dir / self._record_name(
            result.condition_id, result.trial_id
        )
        self._write_json(
            path,
            {
                "trial_id": int(result.trial_id),
                "condition_id": str(result.condition_id),
                "sample_id": str(result.sample_id),
                "metrics": {name: float(value) for name, value in result.metrics.items()},
                "metadata": result.metadata,
            },
        )

    @staticmethod
    def _write_csv(path: Path, fieldnames: list[str], rows) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def finalize(self) -> None:
        records = self._records()
        self._write_csv(
            self.trials_csv,
            ["trial_id", "condition_id", "sample_id", "status", "metadata_json"],
            (
                {
                    "trial_id": record["trial_id"],
                    "condition_id": record["condition_id"],
                    "sample_id": record["sample_id"],
                    "status": "completed",
                    "metadata_json": json.dumps(record.get("metadata", {}), sort_keys=True),
                }
                for record in records
            ),
        )
        self._write_csv(
            self.metrics_csv,
            ["trial_id", "condition_id", "sample_id", "metric_name", "value"],
            (
                {
                    "trial_id": record["trial_id"],
                    "condition_id": record["condition_id"],
                    "sample_id": record["sample_id"],
                    "metric_name": name,
                    "value": value,
                }
                for record in records
                for name, value in record.get("metrics", {}).items()
            ),
        )


class JsonlRunStore(RunStore):
    """Resume-safe store for large studies without one inode per trial.

    Records are appended to one JSON-lines journal. A partially written final
    line is ignored on resume, so an interrupted batch is simply repeated.
    """

    def __init__(self, run_dir: str | Path):
        super().__init__(run_dir)
        self.journal = self.run_dir / "records.jsonl"
        self._completed = None
        self._handle = None

    def _records(self) -> list[dict[str, Any]]:
        if not self.journal.exists():
            return []
        records = []
        with self.journal.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    # Only a process interruption can leave a trailing partial line.
                    break
        return records

    def completed_trial_keys(self) -> set[tuple[str, int]]:
        if self._completed is None:
            self._completed = {
                (str(record["condition_id"]), int(record["trial_id"]))
                for record in self._records()
            }
        return self._completed

    def append_trial(self, result: TrialResult) -> None:
        record = {
            "trial_id": int(result.trial_id),
            "condition_id": str(result.condition_id),
            "sample_id": str(result.sample_id),
            "metrics": {
                name: float(value) for name, value in result.metrics.items()
            },
            "metadata": result.metadata,
        }
        if self._handle is None:
            # Line buffering makes every completed record visible to status and
            # resume checks without paying open/close cost for every trial.
            if self.journal.exists() and self.journal.stat().st_size:
                with self.journal.open("rb+") as binary:
                    binary.seek(-1, 2)
                    if binary.read(1) != b"\n":
                        binary.seek(0)
                        content = binary.read()
                        last_complete = content.rfind(b"\n")
                        binary.truncate(last_complete + 1 if last_complete >= 0 else 0)
            self._handle = self.journal.open(
                "a", encoding="utf-8", buffering=1
            )
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self._completed is not None:
            self._completed.add((record["condition_id"], record["trial_id"]))

    def finalize(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        super().finalize()
