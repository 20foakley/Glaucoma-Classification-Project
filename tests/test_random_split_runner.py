import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_random_splits import _validate_run_config


class RandomSplitRunnerTests(unittest.TestCase):
    def test_run_config_allows_resume_only_with_same_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            _validate_run_config(output_root, [42, 43], [0, 1], 15, 2000)

            saved = json.loads((output_root / "run_config.json").read_text())
            self.assertEqual(saved["split_seeds"], [42, 43])
            self.assertEqual(saved["model_seeds"], [0, 1])

            _validate_run_config(output_root, [42, 43], [0, 1], 15, 2000)
            with self.assertRaisesRegex(ValueError, "differs from requested settings"):
                _validate_run_config(output_root, [42, 43], [0, 1], 10, 2000)


if __name__ == "__main__":
    unittest.main()
