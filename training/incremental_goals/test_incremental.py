import json
import unittest
from pathlib import Path

import numpy as np

from .cases import development, spec
from .fit import ridge_update
from .report import clean_placement, source_switch


class IncrementalTests(unittest.TestCase):
    def test_increment_uses_prior_and_rehearsal(self):
        old = [np.array([[1.0, 0.0]])]
        new = [np.array([[1.0, 1.0], [-0.2, 0.6]])]
        prior = ridge_update(np.zeros(2), old)
        update = ridge_update(prior, old + new)
        x = np.concatenate(old + new)
        np.testing.assert_allclose(
            update, np.linalg.solve(x.T @ x + np.eye(2), prior + x.T @ np.ones(len(x)))
        )
        self.assertFalse(np.allclose(update, ridge_update(prior, new)))

    def test_heldout_pairs(self):
        panel = development()
        self.assertEqual(len({c["seed"] for c in panel}), 6)
        for case in panel[:4]:
            a, b = (spec(case, v) for v in (0, 1))
            self.assertEqual(a["parts"], b["parts"])
            self.assertNotEqual(a["goals"], b["goals"])
            self.assertNotEqual(a["instructions"], b["instructions"])

    def test_fit_admits_only_unique_labels_and_trained_parents(self):
        fit = json.loads(
            (Path(__file__).with_name("evidence") / "fit.json").read_bytes()
        )
        rows = fit["rows"]
        self.assertEqual(len(rows), len({(r["seed"], r["size"]) for r in rows}))
        for r in rows:
            self.assertLess(r["distance_m"], 0.028)
            if r["domain"] == "tray":
                self.assertEqual(r["origin"]["split"], "train")
                self.assertNotEqual(r["origin"]["initial_hash"], r["reset"])
        self.assertTrue(
            set(r["seed"] for r in rows).isdisjoint(c["seed"] for c in development())
        )

    def test_target_contact_alone_is_insufficient(self):
        row = dict(
            success=False,
            stop=None,
            hold=0,
            final=[],
            goals=[["first", "tray"]],
            plan=[dict(nearest="first")],
            first_touch={"first": 1},
            wrong_move_over_10mm=[],
            max_move_mm={"first": 2},
            applied_sha256="a",
        )
        self.assertFalse(clean_placement(row))
        self.assertFalse(source_switch([row, dict(row, applied_sha256="b")]))

    def test_export_rejects_modified_head_at_load(self):
        import os
        import subprocess
        import sys
        import tempfile

        run = Path(os.environ["DEX12_RUN"])
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "selector.json").write_text('{"version":1,"coef":[]}')
            check = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from transfer_dispatch.policy import TransferDispatchPolicy; TransferDispatchPolicy().load()",
                ],
                cwd=temp,
                env=dict(
                    os.environ,
                    RC_WEIGHTS_DIR=temp,
                    PYTHONPATH=str(run / "arms/updated")
                    + os.pathsep
                    + os.environ["PYTHONPATH"],
                ),
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(check.returncode, 0)
        self.assertIn("source ranker checksum mismatch", check.stderr)

    def test_next_task_uses_distinct_size_in_both_inputs_and_spec(self):
        case = dict(development()[0], small_size=24)
        a, b = (spec(case, v) for v in (0, 1))
        self.assertIn("M24", a["instructions"][0])
        self.assertIn("M36", b["instructions"][0])
        self.assertEqual(
            [p["part"] for p in a["parts"]], ["nut_m24", "nut_m36", "washer_m16"]
        )
