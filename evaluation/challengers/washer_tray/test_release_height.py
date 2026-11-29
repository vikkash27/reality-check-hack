"""Guard the opt-in release patch against source drift and repeated installation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .release_height import AFTER, BEFORE, install_release_height


class ReleaseHeightTest(unittest.TestCase):
    def test_install_and_repeat_preserve_other_bytes(self):
        original = Path(__file__).with_name("washer.py").read_text()
        with TemporaryDirectory() as directory:
            target = Path(directory) / "washer.py"
            target.write_text(original)
            self.assertEqual(install_release_height(directory), target)
            self.assertEqual(target.read_text(), original.replace(BEFORE, AFTER))
            self.assertEqual(install_release_height(directory), target)
            self.assertEqual(target.read_text(), original.replace(BEFORE, AFTER))

    def test_source_drift_fails_before_write(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "washer.py"
            original = Path(__file__).with_name("washer.py").read_text() + "\n# changed\n"
            target.write_text(original)
            with self.assertRaisesRegex(ValueError, "differs"):
                install_release_height(directory)
            self.assertEqual(target.read_text(), original)


if __name__ == "__main__":
    unittest.main()
