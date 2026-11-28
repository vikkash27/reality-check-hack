import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from training.package_flux_fit import BASE, REQUIRED, UPSTREAM, blob, digest, package_weights


class FitExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        here = Path(self.temp.name)
        self.base, self.fit, self.final = here / "base", here / "fit", here / "weights"
        self.fit.mkdir()
        names = sorted(REQUIRED) + [f"text_encoder/test-{n}" for n in range(18-len(REQUIRED))]
        index = {}
        for name in names:
            path = self.base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            index[name] = blob(path)
        (self.base / "inventory.json").write_text(json.dumps(index))
        projection = self.fit / "projection.safetensors"
        projection.write_bytes(b"fixture")
        self.recipe = self.fit / "recipe.json"
        self.recipe.write_text(json.dumps({"base":BASE, "upstream":UPSTREAM, "horizon":16,
            "inventory_sha256":digest(self.base / "inventory.json"), "projection_sha256":digest(projection)}))

    def package(self):
        return package_weights(self.base, self.fit, self.final, digest(self.recipe))

    def test_copy_is_self_contained_and_reuse_detects_tampering(self):
        first = self.package()
        self.assertEqual(len(first["files"]), 22)
        self.assertEqual(first, self.package())
        config = json.loads((self.final/"policy_config.json").read_text())
        self.assertEqual(config["recipe_sha256"], digest(self.recipe))
        name = "video_vae.safetensors"
        before = (self.final/name).read_bytes()
        (self.base/name).write_bytes(b"changed")
        self.assertEqual((self.final/name).read_bytes(), before)
        (self.final/name).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Published snapshot differs"):
            self.package()

    def test_invalid_base_and_external_links_do_not_publish(self):
        path = self.base / "video_vae.safetensors"
        path.unlink()
        path.symlink_to(self.recipe)
        with self.assertRaisesRegex(ValueError, "regular snapshot file"):
            self.package()
        self.assertFalse(self.final.exists())
        path.unlink()
        path.write_bytes(b"incorrect file")
        with self.assertRaisesRegex(ValueError, "Exported bytes differ"):
            self.package()
        self.assertFalse(self.final.exists())

    def test_recipe_binding(self):
        with self.assertRaisesRegex(ValueError, "recipe checksum"):
            package_weights(self.base, self.fit, self.final, hashlib.sha256(b"other").hexdigest())
        (self.fit/"projection.safetensors").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Projection checksum"):
            self.package()
