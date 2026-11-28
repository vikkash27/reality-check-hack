import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policy.backends.flux_projection import validate_snapshot


class ProjectionSnapshotTests(unittest.TestCase):
    def test_requires_pinned_inventory_recipe_and_16_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "recipe.json").write_text("{}")
            (root / "projection.safetensors").write_bytes(b"projection")
            (root / "base.test").write_bytes(b"abc")
            inventory = json.dumps({"base.test": {"size": 3}}).encode()
            (root / "inventory.json").write_bytes(inventory)
            config = dict(chunk_size=16, recipe_sha256=hashlib.sha256(b"{}").hexdigest())
            with patch("policy.backends.flux_projection.INVENTORY_SHA", hashlib.sha256(inventory).hexdigest()):
                validate_snapshot(root, config)
                with self.assertRaisesRegex(ValueError, "16"):
                    validate_snapshot(root, dict(config, chunk_size=8))
                (root / "base.test").write_bytes(b"ab")
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    validate_snapshot(root, config)
                (root / "recipe.json").write_text('{"seed":9}')
                with self.assertRaisesRegex(ValueError, "recipe digest"):
                    validate_snapshot(root, config)
