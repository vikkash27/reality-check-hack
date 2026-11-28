"""Evaluator-only additive training scene. No parent layout is borrowed from a bank case."""

import random
from unittest.mock import patch

from data_pipeline.transfer_world import TransferWorld, cases
from data_pipeline.transfer_world.catalog import Case, Fixture, Goal, Item, Layout


def training_stack(seed):
    rng = random.Random(seed)
    a = (rng.uniform(0.50, 0.61), rng.uniform(-0.19, -0.12))
    b = (rng.uniform(0.51, 0.62), rng.uniform(0.045, 0.115))
    colours = rng.sample(["red", "blue", "green", "yellow", "violet"], 2)
    upper = Item("item0", "block", colours[0], (*a, 0.022), rng.uniform(-1, 1))
    lower = Item("foundation", "block", colours[1], (*b, 0.005 + 0.033), rng.uniform(-1, 1), 1.5)
    pad = Fixture("footprint", "platform", b, (0.38, 0.38, 0.38, 1), 0.005, (0.052, 0.052))
    goals = [
        Goal(lower.name, lower.position, 0.010, pad.name, upright=True),
        Goal(upper.name, (*b, 0.005 + 0.066 + 0.022), 0.015, lower.name, upright=True),
    ]
    return Layout(
        [upper, lower],
        [pad],
        goals,
        False,
        f"Stack the {colours[0]} block on the {colours[1]} block.",
        (0.39, 0.37, 0.34, 1),
        0.82,
        tuple(rng.uniform(-0.01, 0.01) for _ in range(6)),
    )


STACK_SEEDS = (851201, 851202, 851203, 851204)


def suite():
    development = [
        c
        for c in cases()
        if c.split == "development"
        and c.family in {"bin_drop", "platform_place"}
        and c.seed % 100 < 4
    ]
    return development + [
        Case(f"loose-block-stack-{s}", "training", "loose_block_stack", "team", s, True, "block")
        for s in STACK_SEEDS
    ]


def make_world(case, engine_dir):
    if case.family != "loose_block_stack":
        return TransferWorld(case, engine_dir)
    # TransferWorld v1 accepts only catalogued families. Its constructor resolves
    # layout once. The override is scoped to construction in this single-process evaluator.
    with patch("data_pipeline.transfer_world.world.layout", return_value=training_stack(case.seed)):
        return TransferWorld(case, engine_dir)
