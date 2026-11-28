import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.planner_trial import run_trial


class PlannerTrialTests(unittest.TestCase):
    def setUp(self):
        self.valid = dict(planner="neon", task="bolt_to_tray", seed=4)

    def test_bad_request_fails_before_creating_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for update in ({"seed": True}, {"seed": -1}, {"seed": 2**32}, {"seed": "4"},
                           {"task": "../escape"}, {"planner": []}, {"extra": True}):
                with self.subTest(update=update), self.assertRaises(ValueError):
                    run_trial(root, dict(self.valid, **update))
            self.assertEqual(list(root.iterdir()), [])

    def test_busy_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / ".local/planner-trials"
            directory.mkdir(parents=True)
            with (directory / "active.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaisesRegex(BlockingIOError, "running"):
                    run_trial(root, self.valid)

    def test_missing_engine_releases_lock(self):
        with TemporaryDirectory() as tmp, patch("evaluation.planner_trial.engine_dir",
                                                side_effect=FileNotFoundError("set RC_ENGINE_DIR")):
            for seed in (0, 2**32 - 1):
                with self.assertRaisesRegex(RuntimeError, "RC_ENGINE_DIR"):
                    run_trial(Path(tmp), dict(self.valid, seed=seed))
