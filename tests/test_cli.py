import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from dyck.cli import main
from dyck.dataset_schema import GenerationConfig


class CliConfigTest(unittest.TestCase):
    def test_generation_from_versioned_config_file(self):
        config = GenerationConfig(
            seed=22,
            valid_count=2,
            min_length=4,
            max_length=8,
            min_depth=1,
            max_depth=4,
            corruption_types=("mismatched_close",),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config-input.json"
            output_path = root / "output"
            config_path.write_text(json.dumps(config.to_dict()))
            with redirect_stdout(StringIO()):
                exit_code = main(
                    [
                        "--config",
                        str(config_path),
                        "--output-dir",
                        str(output_path),
                    ]
                )
            self.assertEqual(0, exit_code)
            manifest = json.loads((output_path / "manifest.json").read_text())
            self.assertEqual(2, manifest["pair_count"])


if __name__ == "__main__":
    unittest.main()
