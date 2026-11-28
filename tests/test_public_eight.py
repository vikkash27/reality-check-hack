import hashlib
import os
import sys
import unittest
from unittest.mock import Mock, patch

from evaluation.public_eight.compare import HERE, LOCK, first_delta, unique
from evaluation.public_eight.router import BOLT_TRAY, FIELDS, PublicParticipant


class PublicEightTests(unittest.TestCase):
    def test_banks_and_router_are_locked(self):
        self.assertFalse(set(LOCK["primary"]) & set(LOCK["confirmation"]))
        for bank in ("primary", "confirmation"):
            seeds = LOCK[bank]
            self.assertEqual(seeds, list(range(seeds[0], seeds[0] + 4)))
        self.assertEqual(
            hashlib.sha256((HERE / "router.py").read_bytes()).hexdigest(),
            LOCK["router_sha256"],
        )

    def test_all_native_phrasings_and_no_evaluator_fields(self):
        policy = PublicParticipant()
        policy.learned, policy.incumbent = Mock(), Mock()
        policy.learned.stage = "act_pickup"
        policy.last_trace = None
        policy.learned.act.return_value = 1
        policy.incumbent.act.return_value = 0
        rules = (HERE.parents[1] / "docs/competition/contestants/RULES.md").read_text()
        pools = rules.split("## Public instruction pools")[1]
        parts = pools.split("\n\n")
        groups = [
            [s[2:] for s in block.splitlines()]
            for block in parts
            if block.startswith("- ")
        ]
        self.assertEqual([len(g) for g in groups], [8, 8, 9])
        self.assertEqual(set(groups[0]), BOLT_TRAY)
        for group_index, instructions in enumerate(
            [*groups, ["Put the M24 bolt in the tray.", "Put the nut in the tray."]]
        ):
            for instruction in instructions:
                packet = dict.fromkeys(FIELDS)
                packet.update(
                    instruction=instruction,
                    step=0,
                    episode_id="ep",
                    task_id="unrelated",
                    seed=3,
                    simulator_state={},
                    score=99,
                )
                with patch("builtins.print"):
                    self.assertEqual(policy.act(packet), int(group_index == 0))
                selected = policy.learned if group_index == 0 else policy.incumbent
                self.assertEqual(set(selected.act.call_args.args[0]), set(FIELDS))

    def test_learned_load_error_is_fatal_even_for_scripted_cases(self):
        learned, incumbent = Mock(), Mock()
        learned.Participant.return_value.load.side_effect = ValueError("checkpoint")
        with (
            patch.dict(
                sys.modules,
                {
                    "training.act_flux_bolt.participant": learned,
                    "transfer_dispatch.policy": incumbent,
                },
            ),
            patch.dict(os.environ),
        ):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                PublicParticipant().load()
            incumbent.TransferDispatchPolicy.assert_not_called()

    def test_first_acted_difference_including_early_end(self):
        self.assertIsNone(first_delta([0, 1], [0, 1]))
        self.assertEqual(
            first_delta([0, 1], [0, 2]), {"step": 1, "baseline": 1, "candidate": 2}
        )
        self.assertEqual(
            first_delta([0, 1], [0]), {"step": 1, "baseline": 1, "candidate": None}
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            unique([2, 2], int)
