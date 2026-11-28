import json
from pathlib import Path
import tempfile
import unittest

from tools.export_bench_site import SITE, export


class StaticReviewExportTests(unittest.TestCase):
    def test_adds_selected_report_once_and_omits_local_weights_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = json.loads((SITE / "data/baseline.json").read_text())
            report["provenance"]["weights_dir"] = "/private/local/weights"
            source = root / "raw.json"
            source.write_text(json.dumps(report))
            output = root / "share"
            export(output, [source, source])
            runs = json.loads((output / "data/catalog.json").read_text())["runs"]
            bundled = json.loads((SITE / "data/catalog.json").read_text())["runs"]
            self.assertEqual(len(runs), len(bundled) + 1)
            shared = json.loads((output / runs[0]["path"]).read_text())
            self.assertEqual(shared["episodes"], report["episodes"])
            self.assertNotIn("weights_dir", shared["provenance"])
            self.assertTrue((output / "index.html").is_file())
            self.assertTrue((output / runs[1]["path"]).is_file())
            with self.assertRaises(ValueError):
                export(output, [])

    def test_invalid_input_does_not_publish_a_partial_site(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "bad.json"
            bad.write_text('{"episodes": []}')
            with self.assertRaises(ValueError):
                export(root / "share", [bad])
            self.assertFalse((root / "share").exists())
