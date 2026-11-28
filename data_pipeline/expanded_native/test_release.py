"""Regression tests for the independent-audit filter on released training windows."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_pipeline.expanded_native import release
from training.playground_fit_data import sha256


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


class AuditedReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shard = self.root / "shard"
        self.shard.mkdir()
        self.validation = self.root / "validation"
        self.validation.mkdir()
        write_json(self.validation / "manifest.json", {"windows": []})
        self.frozen = self.root / "frozen.json"
        write_json(
            self.frozen, {"selected_train_seeds": list(range(300)), "shards": []}
        )
        self.audit = self.root / "audit.json"

        windows, parents, episodes, verdicts = [], {}, [], {}
        for seed, name in ((800, "first"), (801, "second")):
            trajectory = self.shard / f"{name}-trajectory.npz"
            trajectory.write_bytes(name.encode())
            window = self.shard / f"{name}-window.npz"
            window.write_bytes(name.encode())
            parents[name] = {
                "replayed": True,
                "physical": {"accepted": True, "released": True},
            }
            windows.append(
                {
                    "file": window.name,
                    "sha256": sha256(window),
                    "parent": name,
                    "scene_group": name,
                }
            )
            episodes.append(
                {
                    "parent": name,
                    "scene_group": name,
                    "initial_hash": name,
                    "seed": seed,
                    "object_id": "bolt_m16x50",
                    "posture": "leaning",
                    "family": "bolt_bore",
                    "accepted": True,
                    "protective_stop": None,
                    "substep_peaks": {"tcp_force_n": 40.0},
                    "windows": 1,
                    "trajectory": trajectory.name,
                    "trajectory_sha256": sha256(trajectory),
                }
            )
            verdicts[name] = {
                "accepted": True,
                "rejection": None,
                "trajectory_sha256": sha256(trajectory),
            }
        mf = self.shard / "manifest.json"
        write_json(mf, {"source": {"episodes": parents}, "windows": windows})
        self.manifest_hash = sha256(mf)
        self.report = {
            "manifest_sha256": self.manifest_hash,
            "windows": 2,
            "accepted": 2,
            "seeds": [800, 801],
            "episodes": episodes,
            "pairs": [{"branches": ["first", "second"]}],
        }
        self.verdicts = verdicts
        self._bind_report()

    def _bind_report(self):
        report = self.shard / "report.json"
        write_json(report, self.report)
        write_json(
            self.audit,
            {
                "shards": {
                    self.manifest_hash: {
                        "report_sha256": sha256(report),
                        "episodes": self.verdicts,
                    }
                }
            },
        )

    def _assemble(self, audited=True):
        # These cases focus on release membership and raw identity. Window
        # tensor decoding has separate coverage in the real loader and replay.
        with (
            patch.object(release, "verify_loader", return_value={}),
            patch.object(release, "read", return_value=([], {}, [])),
        ):
            return release.assemble(
                self.root / "out",
                [self.shard],
                self.validation,
                self.frozen,
                audits=[self.audit] if audited else (),
            )

    def test_collector_rejected_parent_cannot_reenter_via_source_list(self):
        self.report["episodes"][0].update(accepted=False, windows=0)
        self.report["accepted"] = 1
        del self.verdicts["first"]
        self._bind_report()
        for audited in (False, True):
            with (
                self.subTest(audited=audited),
                self.assertRaisesRegex(ValueError, "membership mismatch"),
            ):
                self._assemble(audited)

    def test_changed_raw_bytes_require_new_audit(self):
        (self.shard / self.report["episodes"][0]["trajectory"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "trajectory bytes changed"):
            self._assemble()

    def test_missing_audit_parent_is_rejected(self):
        del self.verdicts["first"]
        self._bind_report()
        with self.assertRaisesRegex(ValueError, "audit membership mismatch"):
            self._assemble()

    def test_failed_verdict_excludes_window_parent_and_contrast(self):
        self.verdicts["first"].update(accepted=False, rejection="grasp lost")
        self._bind_report()
        report = self._assemble()
        self.assertEqual(
            (report["n_accepted"], report["n_attempted"], report["n_windows"]),
            (1, 2, 1),
        )
        self.assertEqual(report["pairs"], [])
        self.assertEqual(report["attempts"][0]["original_windows"], 1)
        self.assertEqual(report["attempts"][0]["windows"], 0)
        output = self.root / "out"
        self.assertFalse((output / "first-window.npz").exists())
        self.assertTrue((output / "second-window.npz").is_file())
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(set(manifest["source"]["episodes"]), {"second"})
        self.assertEqual([row["parent"] for row in manifest["windows"]], ["second"])
