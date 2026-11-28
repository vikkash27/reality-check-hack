"""Unit tests for the transferable fixture language/goal intent router."""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from evaluation import planner_bench as bench
from evaluation.challengers.fixture.intent import (
    CANONICAL_ROUTER_INSTRUCTIONS,
    LEGACY_SKILL_MAP,
    Part,
    PartSelector,
    RouteFamily,
    RoutingStatus,
    Seat,
    Skill,
    map_step_to_legacy_skill,
    plan_instruction,
    route_instruction,
    route_observation,
)
from evaluation.challengers.hybrid.planner import (
    Plan as HybridPlan,
    Skill as HybridSkill,
    parse_plan,
    plan_instruction as hybrid_plan_instruction,
)

ROOT = Path(__file__).resolve().parents[1]


class PublicAndBenchmarkCompatibilityTests(unittest.TestCase):
    def test_reuses_exact_hybrid_skill_enum(self):
        self.assertIs(Skill, HybridSkill)
        self.assertEqual(
            LEGACY_SKILL_MAP,
            {
                (Part.BOLT, Seat.TRAY): HybridSkill.BOLT_TRAY,
                (Part.WASHER, Seat.TRAY): HybridSkill.WASHER_TRAY,
                (Part.BOLT, Seat.BORE_M16): HybridSkill.BOLT_HOLE,
                (Part.NUT, Seat.HEX_M30): HybridSkill.NUT_POCKET,
            },
        )
        self.assertEqual(map_step_to_legacy_skill(Part.NUT, Seat.TRAY), None)
        self.assertEqual(
            map_step_to_legacy_skill(Part.BOLT, Seat.TRAY, PartSelector.SMALLER),
            None,
        )
        self.assertEqual(
            set(CANONICAL_ROUTER_INSTRUCTIONS),
            set(HybridSkill),
        )

    def test_preserves_all_25_public_phrasings_and_order(self):
        rules = (ROOT / "docs/competition/contestants/RULES.md").read_text()
        pool = rules.split("## Public instruction pools")[1]
        phrases = re.findall(r"^- (.+)$", pool, re.MULTILINE)
        self.assertEqual(len(phrases), 25)

        for instruction in phrases:
            with self.subTest(instruction=instruction):
                intent = route_instruction(instruction)
                self.assertEqual(intent.status, RoutingStatus.RESOLVED)
                self.assertTrue(intent.ok)
                for step in intent.steps:
                    self.assertEqual(step.phases, ("acquire", "place"))

                legacy = plan_instruction(instruction)
                self.assertIsInstance(legacy, HybridPlan)
                self.assertEqual(legacy, hybrid_plan_instruction(instruction))
                self.assertEqual(parse_plan(legacy.as_dict()), legacy)

                dispatch = intent.router_compatibility()
                self.assertTrue(dispatch.executable_in_legacy_router)
                if "hole" in instruction:
                    self.assertEqual(dispatch.route, RouteFamily.FIXTURE)
                    self.assertEqual(set(legacy.skills), {Skill.BOLT_HOLE, Skill.NUT_POCKET})
                    self.assertEqual(
                        legacy.skills[0] is Skill.NUT_POCKET,
                        instruction.index("nut") < instruction.index("bolt"),
                    )
                    self.assertEqual(intent.ordered, ", then " in instruction)
                else:
                    self.assertEqual(dispatch.route, RouteFamily.TRAY_BASELINE)
                    self.assertFalse(intent.ordered)
                    expected_skill = Skill.WASHER_TRAY if "washer" in instruction else Skill.BOLT_TRAY
                    self.assertEqual(legacy.skills, (expected_skill,))

                # Ensure full dict representation is strict JSON.
                json.dumps(intent.as_dict(), allow_nan=False)

    def test_planner_bench_31_cases_with_and_without_scene_description(self):
        packet = bench.get_packet()
        with_scene = {
            "suite_sha256": packet["suite_sha256"],
            "model": "fixture-intent",
            "revision": "with-scene",
            "predictions": [
                {
                    "case_id": case["case_id"],
                    "plan": plan_instruction(
                        case["instruction"],
                        scene_description=case.get("scene_description"),
                    ).as_dict(),
                }
                for case in packet["cases"]
            ],
        }
        instruction_only = {
            "suite_sha256": packet["suite_sha256"],
            "model": "fixture-intent",
            "revision": "instruction-only",
            "predictions": [
                {
                    "case_id": case["case_id"],
                    "plan": plan_instruction(case["instruction"]).as_dict(),
                }
                for case in packet["cases"]
            ],
        }
        report = bench.compare([with_scene, instruction_only])
        scored_with_scene = report["planners"][1]["summary"]
        scored_instr_only = report["planners"][2]["summary"]
        self.assertEqual(scored_with_scene["correct"], 31)
        self.assertEqual(scored_with_scene["total"], 31)
        self.assertEqual(scored_instr_only["correct"], 29)
        self.assertEqual(scored_instr_only["abstained"], 6)


class PublishedFourCustomTasksTests(unittest.TestCase):
    def setUp(self):
        pack = json.loads((ROOT / "configs/playground_tasks/fastener_skills.json").read_text())
        self.tasks = {task["task_id"]: task for task in pack["tasks"]}
        self.assertEqual(len(self.tasks), 4)

    def test_lab_bolt_insertion_instructions(self):
        for text in self.tasks["lab_bolt_insertion"]["instructions"]:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertFalse(plan.ordered)
                self.assertEqual(len(plan.steps), 1)
                self.assertEqual((plan.steps[0].part, plan.steps[0].seat), (Part.BOLT, Seat.BORE_M16))
                self.assertEqual(plan.legacy_skills, (Skill.BOLT_HOLE,))
                dispatch = plan.router_compatibility()
                self.assertEqual(dispatch.route, RouteFamily.FIXTURE)
                self.assertTrue(dispatch.executable_in_legacy_router)

    def test_lab_nut_alignment_instructions(self):
        for text in self.tasks["lab_nut_alignment"]["instructions"]:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertFalse(plan.ordered)
                self.assertEqual(len(plan.steps), 1)
                self.assertEqual((plan.steps[0].part, plan.steps[0].seat), (Part.NUT, Seat.HEX_M30))
                self.assertEqual(plan.legacy_skills, (Skill.NUT_POCKET,))
                dispatch = plan.router_compatibility()
                self.assertEqual(dispatch.route, RouteFamily.FIXTURE)
                self.assertTrue(dispatch.executable_in_legacy_router)

    def test_lab_nut_sort_instructions_typed_compositional_and_decoy(self):
        instructions = self.tasks["lab_nut_sort"]["instructions"]
        self.assertEqual(len(instructions), 2)
        for text in instructions:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertFalse(plan.ordered)
                self.assertEqual(len(plan.steps), 1)
                step = plan.steps[0]
                self.assertEqual((step.part, step.seat), (Part.NUT, Seat.TRAY))
                self.assertIsNone(step.legacy_skill)
                self.assertEqual([d.part for d in plan.decoys], [Part.WASHER])

                # Legacy 4-skill router has no nut_to_tray enum; must abstain cleanly.
                self.assertEqual(plan.to_legacy_plan().skills, ())
                dispatch = plan.router_compatibility()
                self.assertEqual(dispatch.route, RouteFamily.COMPOSITIONAL_ONLY)
                self.assertFalse(dispatch.executable_in_legacy_router)

        # Second phrasing explicitly forbids placing washer into the tray ("into it").
        second = route_instruction(instructions[1])
        self.assertEqual(second.decoys[0].forbidden_seats, (Seat.TRAY,))

    def test_lab_ordered_fixture_instructions(self):
        instructions = self.tasks["lab_ordered_fixture"]["instructions"]
        self.assertEqual(len(instructions), 2)
        for text in instructions:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertTrue(plan.ordered)
                self.assertEqual(
                    [(s.part, s.seat) for s in plan.steps],
                    [(Part.NUT, Seat.HEX_M30), (Part.BOLT, Seat.BORE_M16)],
                )
                self.assertEqual(plan.legacy_skills, (Skill.NUT_POCKET, Skill.BOLT_HOLE))
                dispatch = plan.router_compatibility()
                self.assertEqual(dispatch.route, RouteFamily.FIXTURE)
                self.assertTrue(dispatch.executable_in_legacy_router)

        first = route_instruction(instructions[0])
        self.assertEqual(len(first.decoys), 1)
        self.assertEqual((first.decoys[0].part, first.decoys[0].selector), (Part.BOLT, PartSelector.LARGER))


class NovelWordingAndOrderingTests(unittest.TestCase):
    def test_unseen_single_step_wordings(self):
        cases = [
            ("Grab the M16 bolt and fit it upright inside the M16 bore.", (Part.BOLT, Seat.BORE_M16), (Skill.BOLT_HOLE,)),
            ("Please collect the M33 washer and deposit it inside the tray.", (Part.WASHER, Seat.TRAY), (Skill.WASHER_TRAY,)),
            ("Lower the hex nut squarely into the M30 hex pocket.", (Part.NUT, Seat.HEX_M30), (Skill.NUT_POCKET,)),
            ("Take the M30x100 bolt off the table and deliver it to the tray.", (Part.BOLT, Seat.TRAY), (Skill.BOLT_TRAY,)),
            ("Lift the shorter bolt and install it head-up in its matching bore.", (Part.BOLT, Seat.BORE_M16), (Skill.BOLT_HOLE,)),
            ("Position the nut flat into its matching pocket and let it go.", (Part.NUT, Seat.HEX_M30), (Skill.NUT_POCKET,)),
        ]
        for text, expected_pair, expected_legacy in cases:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertEqual(len(plan.steps), 1)
                self.assertEqual((plan.steps[0].part, plan.steps[0].seat), expected_pair)
                self.assertEqual(plan.legacy_skills, expected_legacy)

    def test_temporal_ordering_before_after_first_then(self):
        ordered_nut_then_bolt = [
            "Before inserting the smaller bolt into its bore, place the nut in its matching pocket.",
            "Insert the smaller bolt into its hole after seating the nut in its hex pocket.",
            "After seating the nut in its matching hex pocket, insert the smaller bolt into its hole.",
            "Once seating the nut in its hex pocket, stand the M16 bolt in the M16 bore.",
            "First seat the nut in its hex pocket. Then stand the smaller bolt in its matching hole.",
            "Place the nut in its matching pocket prior to inserting the M16x50 bolt into the M16 bore.",
        ]
        for text in ordered_nut_then_bolt:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertTrue(plan.ordered)
                self.assertEqual(plan.legacy_skills, (Skill.NUT_POCKET, Skill.BOLT_HOLE))

        ordered_bolt_then_nut = [
            "Before seating the nut in its hex pocket, insert the smaller bolt into its matching hole.",
            "Seat the nut in its pocket after standing the shorter bolt in its bore.",
            "Pick up the smaller bolt and insert it into its hole, then pick up the nut and seat it in its pocket.",
        ]
        for text in ordered_bolt_then_nut:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.RESOLVED)
                self.assertTrue(plan.ordered)
                self.assertEqual(plan.legacy_skills, (Skill.BOLT_HOLE, Skill.NUT_POCKET))

    def test_compositional_two_step_outside_legacy_pair(self):
        plan = route_instruction("Put the bolt and the washer in the tray.")
        self.assertEqual(plan.status, RoutingStatus.RESOLVED)
        self.assertFalse(plan.ordered)
        self.assertEqual(
            [(s.part, s.seat) for s in plan.steps],
            [(Part.BOLT, Seat.TRAY), (Part.WASHER, Seat.TRAY)],
        )
        dispatch = plan.router_compatibility()
        self.assertEqual(dispatch.route, RouteFamily.MIXED)
        self.assertEqual(dispatch.legacy_skills, ())
        self.assertEqual(dispatch.step_legacy_skills, (Skill.BOLT_TRAY, Skill.WASHER_TRAY))
        self.assertFalse(dispatch.executable_in_legacy_router)

        mixed = route_instruction("After dropping the washer into the tray, insert the smaller bolt into the M16 bore.")
        self.assertEqual(mixed.status, RoutingStatus.RESOLVED)
        self.assertTrue(mixed.ordered)
        self.assertEqual(
            [(s.part, s.seat) for s in mixed.steps],
            [(Part.WASHER, Seat.TRAY), (Part.BOLT, Seat.BORE_M16)],
        )
        self.assertEqual(mixed.router_compatibility().route, RouteFamily.MIXED)
        self.assertEqual(mixed.to_legacy_plan().skills, ())

    def test_shorter_bolt_to_tray_is_compositional_only_and_abstains_in_legacy(self):
        plan = route_instruction("Put the shorter bolt in the tray.")
        self.assertEqual(plan.status, RoutingStatus.RESOLVED)
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].part, Part.BOLT)
        self.assertEqual(plan.steps[0].seat, Seat.TRAY)
        self.assertEqual(plan.steps[0].selector, PartSelector.SMALLER)
        self.assertTrue(plan.steps[0].requires_visual_grounding)
        self.assertIsNone(plan.steps[0].legacy_skill)
        self.assertEqual(plan.to_legacy_plan().skills, ())
        self.assertEqual(plan.router_compatibility().route, RouteFamily.COMPOSITIONAL_ONLY)


class DestinationVsReferenceTests(unittest.TestCase):
    def test_reference_tray_is_not_mistaken_for_destination(self):
        text = "Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size."
        plan = route_instruction(text)
        self.assertEqual(plan.status, RoutingStatus.RESOLVED)
        self.assertEqual(plan.steps[0].seat, Seat.BORE_M16)
        self.assertEqual(plan.steps[0].selector, PartSelector.NEARER_TRAY)
        self.assertTrue(plan.steps[0].requires_visual_grounding)
        self.assertEqual(plan.steps[0].visual_cue, "nearer_tray")

    def test_reference_hole_is_not_mistaken_for_destination(self):
        # "next to the hole" modifies "the washer"; destination is "the tray".
        plan = route_instruction("Put the washer next to the hole in the tray.")
        self.assertEqual(plan.status, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION)
        self.assertEqual(len(plan.disambiguation), 1)
        self.assertEqual(plan.disambiguation[0].part, Part.WASHER)
        self.assertEqual(plan.disambiguation[0].seat, Seat.TRAY)
        self.assertEqual(plan.disambiguation[0].selector, PartSelector.NEARER_FIXTURE)
        self.assertEqual(plan.to_legacy_plan().skills, ())

    def test_destination_hole_with_reference_tray_is_rejected_for_washer(self):
        # "near the tray" modifies destination "the hole"; washer cannot go into a hole.
        plan = route_instruction("Put the washer in the hole near the tray.")
        self.assertEqual(plan.status, RoutingStatus.UNSUPPORTED)
        self.assertIn("incompatible_part_seat", plan.reason or "")
        self.assertEqual(plan.steps, ())

    def test_source_locations_are_not_destinations(self):
        for text in (
            "Transfer the bolt from the tray.",
            "Remove the nut from the hex pocket.",
            "Take the washer out of the tray.",
            "Lift the bolt off the table.",
        ):
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.UNSUPPORTED)
                self.assertEqual(plan.steps, ())

        moved = route_instruction("Move the bolt from the table to the tray.")
        self.assertEqual(moved.status, RoutingStatus.RESOLVED)
        self.assertEqual(moved.legacy_skills, (Skill.BOLT_TRAY,))

        transferred = route_instruction("Take the M16 bolt out of the tray and insert it into its matching bore.")
        self.assertEqual(transferred.status, RoutingStatus.RESOLVED)
        self.assertEqual(transferred.legacy_skills, (Skill.BOLT_HOLE,))

    def test_non_seat_and_proximity_destinations_abstain(self):
        for text in (
            "Put the bolt next to the tray.",
            "Seat the washer above the hole.",
            "Seat the washer on the bolt.",
            "Place the nut on the table.",
            "Move the washer beside the pocket.",
        ):
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.UNSUPPORTED)
                self.assertEqual(plan.steps, ())


class NegationAndDecoyTests(unittest.TestCase):
    def test_pure_negation_and_leave_alone_abstain(self):
        for text in (
            "Do not put the bolt in the tray.",
            "Don't drop the washer into the tray.",
            "Never insert the smaller bolt into its hole.",
            "Leave the washer on the table.",
            "Keep the nut out of the tray.",
        ):
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.NEGATED)
                self.assertEqual(plan.steps, ())
                self.assertEqual(plan.to_legacy_plan().skills, ())

    def test_positive_placement_with_explicit_decoys(self):
        inline_not = route_instruction("Put the nut, not the washer, in the tray.")
        self.assertEqual(inline_not.status, RoutingStatus.RESOLVED)
        self.assertEqual([(s.part, s.seat) for s in inline_not.steps], [(Part.NUT, Seat.TRAY)])
        self.assertEqual(inline_not.decoys[0].part, Part.WASHER)
        self.assertEqual(inline_not.decoys[0].forbidden_seats, (Seat.TRAY,))

        rather_than = route_instruction("Put the bolt in the tray rather than the washer.")
        self.assertEqual(rather_than.status, RoutingStatus.RESOLVED)
        self.assertEqual(rather_than.legacy_skills, (Skill.BOLT_TRAY,))
        self.assertEqual(rather_than.decoys[0].part, Part.WASHER)

        instead_of = route_instruction("Insert the smaller bolt instead of the larger bolt into its matching hole.")
        self.assertEqual(instead_of.status, RoutingStatus.RESOLVED)
        self.assertEqual(instead_of.legacy_skills, (Skill.BOLT_HOLE,))
        self.assertEqual((instead_of.decoys[0].part, instead_of.decoys[0].selector), (Part.BOLT, PartSelector.LARGER))

        neg_then_pos = route_instruction("Do not put the washer in the tray; put the bolt in the tray.")
        self.assertEqual(neg_then_pos.status, RoutingStatus.RESOLVED)
        self.assertEqual(neg_then_pos.legacy_skills, (Skill.BOLT_TRAY,))
        self.assertEqual(neg_then_pos.decoys[0].part, Part.WASHER)
        self.assertEqual(neg_then_pos.decoys[0].forbidden_seats, (Seat.TRAY,))

        different_seat_neg = route_instruction("Do not put the bolt in the tray; insert the bolt into its matching hole.")
        self.assertEqual(different_seat_neg.status, RoutingStatus.RESOLVED)
        self.assertEqual(different_seat_neg.legacy_skills, (Skill.BOLT_HOLE,))
        self.assertEqual(different_seat_neg.decoys[0].forbidden_seats, (Seat.TRAY,))

        multi_decoy = route_instruction("Move the nut to the tray and leave the washer and the larger bolt on the table.")
        self.assertEqual(multi_decoy.status, RoutingStatus.RESOLVED)
        self.assertEqual([(s.part, s.seat) for s in multi_decoy.steps], [(Part.NUT, Seat.TRAY)])
        self.assertEqual(
            [(d.part, d.selector) for d in multi_decoy.decoys],
            [(Part.WASHER, PartSelector.NONE), (Part.BOLT, PartSelector.LARGER)],
        )

    def test_contradictory_negation_or_ambiguous_same_kind_decoy(self):
        for text in (
            "Put the bolt in the tray and do not put the bolt in the tray.",
            "Put the nut in the tray without moving the nut.",
            "Put the bolt in the tray, not in the tray.",
        ):
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.NEGATED)
                self.assertEqual(plan.steps, ())

        # Unqualified bolt to tray + larger bolt decoy implies two bolts; cannot route blindly.
        ambiguous = route_instruction("Put the bolt in the tray. Leave the larger bolt on the table.")
        self.assertEqual(ambiguous.status, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION)
        self.assertEqual(ambiguous.steps, ())


class UnderspecifiedLeftRightAndDisambiguationTests(unittest.TestCase):
    def test_underspecified_left_right_requests_pixel_disambiguation(self):
        cases = [
            ("Move the part on the left into the tray.", Part.UNKNOWN, PartSelector.LEFT, Seat.TRAY),
            ("Put the bolt on the left in the tray.", Part.BOLT, PartSelector.LEFT, Seat.TRAY),
            ("Place the right washer into the tray.", Part.WASHER, PartSelector.RIGHT, Seat.TRAY),
            ("Insert the bolt on the right into its matching hole.", Part.BOLT, PartSelector.RIGHT, Seat.BORE_M16),
            ("Put the part nearest the tray into its hole.", Part.UNKNOWN, PartSelector.NEARER_TRAY, Seat.BORE_M16),
        ]
        for text, expected_part, expected_selector, expected_seat in cases:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION)
                self.assertTrue(plan.needs_pixel_disambiguation)
                self.assertEqual(plan.steps, ())
                self.assertEqual(plan.to_legacy_plan().skills, ())
                self.assertEqual(len(plan.disambiguation), 1)
                req = plan.disambiguation[0]
                self.assertEqual(req.part, expected_part)
                self.assertEqual(req.selector, expected_selector)
                self.assertEqual(req.seat, expected_seat)

    def test_underspecified_left_right_multi_slot_seats_request_pixels(self):
        for text in (
            "Insert the smaller bolt into the hole on the left.",
            "Seat the nut in the right pocket.",
            "If the bolt is small, put it in the tray.",
        ):
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION)
                self.assertEqual(plan.steps, ())
                self.assertTrue(plan.disambiguation)

    def test_explicit_scene_description_grounding_and_ambiguity(self):
        bolt_left = route_instruction(
            "Move the part on the left into the tray.",
            scene_description="The bolt is on the left. The washer is on the right.",
        )
        self.assertEqual(bolt_left.status, RoutingStatus.RESOLVED)
        self.assertEqual(bolt_left.legacy_skills, (Skill.BOLT_TRAY,))
        self.assertTrue(bolt_left.steps[0].requires_visual_grounding)

        washer_right = route_instruction(
            "Move the part on the right into the tray.",
            scene_description="The bolt is on the left. The washer is on the right.",
        )
        self.assertEqual(washer_right.status, RoutingStatus.RESOLVED)
        self.assertEqual(washer_right.legacy_skills, (Skill.WASHER_TRAY,))

        ambiguous_two = route_instruction(
            "Move the part on the left into the tray.",
            scene_description="Two identical bolts sit side by side on the left and the washer sits on the right.",
        )
        self.assertEqual(ambiguous_two.status, RoutingStatus.AMBIGUOUS)
        self.assertEqual(ambiguous_two.steps, ())

        mismatch = route_instruction(
            "Move the bolt on the left into the tray.",
            scene_description="The washer is on the left. The bolt is on the right.",
        )
        self.assertEqual(mismatch.status, RoutingStatus.AMBIGUOUS)
        self.assertEqual(mismatch.steps, ())


class UnsupportedAmbiguousAndNoPrivilegeTests(unittest.TestCase):
    def test_unsupported_sizes_pairs_and_incomplete_compositions_abstain(self):
        unsupported = [
            "Insert the larger bolt into the hole that matches its size.",
            "Insert the M24 bolt into its bore.",
            "Seat the M24 nut in its hex pocket.",
            "Insert the bolt into the M24 bore.",
            "Seat the nut in the M36 hex pocket.",
            "Put the washer in its hex pocket.",
            "Insert the nut into the matching hole.",
            "Seat the bolt in the hex pocket.",
            "Put the bolt in the tray and pick up the nut.",
            "Put the bolt in the tray, put the washer in the tray, and seat the nut in its pocket.",
            "Put the screw in the tray.",
            "Pick up the nut.",
        ]
        for text in unsupported:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.UNSUPPORTED)
                self.assertEqual(plan.steps, ())
                self.assertEqual(plan.to_legacy_plan().skills, ())

    def test_ambiguous_empty_questions_disjunctions_and_plurals_abstain(self):
        ambiguous = [
            "",
            "   ",
            "Is the bolt in the tray?",
            "Move one of the parts.",
            "Put the bolt or the washer in the tray.",
            "Put both bolts in the tray.",
            "Move the bolts to the tray.",
            "Put it in the tray.",
            "Put the bolt in the tray and put the bolt in the tray.",
        ]
        for text in ambiguous:
            with self.subTest(instruction=text):
                plan = route_instruction(text)
                self.assertEqual(plan.status, RoutingStatus.AMBIGUOUS)
                self.assertEqual(plan.steps, ())
                self.assertEqual(plan.to_legacy_plan().skills, ())

    def test_never_infers_from_seed_task_id_or_privileged_state(self):
        instruction = "Move the part on the left into the tray."
        obs_even_bolt = {
            "episode_id": "bolt_to_tray-seed-0",
            "task_id": "bolt_to_tray",
            "seed": 0,
            "instruction": instruction,
            "simulator_state": {"target": "bolt_m30x100", "goals": [{"part": "bolt", "seat": "tray"}]},
        }
        obs_odd_washer = {
            "episode_id": "bolt_to_tray-seed-1",
            "task_id": "1",
            "seed": 1,
            "instruction": instruction,
            "simulator_state": {"target": "washer_m33", "goals": [{"part": "washer", "seat": "tray"}]},
        }
        first = route_observation(obs_even_bolt)
        second = route_observation(obs_odd_washer)
        self.assertEqual(first, second)
        self.assertEqual(first.status, RoutingStatus.NEEDS_PIXEL_DISAMBIGUATION)
        self.assertEqual(first.steps, ())

        # Public instruction produces identical output regardless of misleading hidden metadata.
        bolt_plan_a = route_observation({"instruction": "Put the bolt in the tray.", "seed": 1, "task_id": "lab_nut_sort"})
        bolt_plan_b = route_observation({"instruction": "Put the bolt in the tray.", "seed": 2, "task_id": "bolt_and_nut_to_fixture"})
        self.assertEqual(bolt_plan_a, bolt_plan_b)
        self.assertEqual(bolt_plan_a.legacy_skills, (Skill.BOLT_TRAY,))


if __name__ == "__main__":
    unittest.main()
