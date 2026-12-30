import json
import tempfile
import unittest
from pathlib import Path

from semantic_otfs.store import JsonlRunStore
from semantic_otfs.types import TrialResult


class JsonlRunStoreTest(unittest.TestCase):
    def test_resume_and_trailing_partial_record_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonlRunStore(directory)
            store.append_trial(TrialResult(1, "c", "s", {"psnr": 20.0}))
            store.finalize()
            journal = Path(directory) / "records.jsonl"
            with journal.open("ab") as handle:
                handle.write(b'{"trial_id":')

            resumed = JsonlRunStore(directory)
            self.assertEqual(resumed.completed_trial_keys(), {("c", 1)})
            resumed.append_trial(TrialResult(2, "c", "s", {"psnr": 21.0}))
            resumed.finalize()
            records = [json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual([record["trial_id"] for record in records], [1, 2])


if __name__ == "__main__":
    unittest.main()
