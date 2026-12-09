"""Tests for dataset/model lineage, local run structure and opt-in behaviour."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from churn_platform.tracking import sha256_file, track_completed_run


class TrackingTests(unittest.TestCase):
    def test_hash_is_content_addressed(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bytes.txt"
            p.write_bytes(b"abc")
            self.assertEqual(sha256_file(p), hashlib.sha256(b"abc").hexdigest())
            p.write_bytes(b"abcd")
            self.assertNotEqual(sha256_file(p), hashlib.sha256(b"abc").hexdigest())

    def test_missing_inputs_fail_without_creating_tracking_backend(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                track_completed_run(
                    evaluation_path=Path(folder) / "missing.json",
                    decision_path=Path(folder) / "missing_decision.json",
                    model_path=Path(folder) / "missing.pkl",
                    tracking_dir=Path(folder) / "tracking",
                )
            self.assertFalse((Path(folder) / "tracking").exists())

    def test_git_sha_fallback(self):
        from churn_platform.tracking import repository_commit
        with patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(repository_commit(), "unavailable")


if __name__ == "__main__":
    unittest.main()
