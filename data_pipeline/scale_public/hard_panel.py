"""Select hard stock resets solely from the pack's pre-physics pose and XY draw."""

import json
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine


def build():
    engine.load()
    from rc_engine.tasks.tabletop import _draw_pose

    plans = {}
    for i, family in enumerate(("bolt", "washer", "fixture")):
        rows = []
        seed = 31000000 + 100000 * i
        while len(rows) < 160:
            # The tray uses parity for object identity. Alternate fixture spawn swaps.
            current = seed + int(
                family == "washer" or (family == "fixture" and len(rows) % 2)
            )
            seed += 2
            if family == "bolt":
                requested = ("leaning", "standing")[len(rows) % 2]
                ok = (
                    _draw_pose(
                        (("lying", 2), ("leaning", 1), ("standing", 1)), current, 0
                    )
                    == requested
                )
            elif family == "fixture":
                requested = "leaning_bolt_and_on_edge_nut"
                ok = (
                    _draw_pose((("lying", 7), ("leaning", 3)), current, 0) == "leaning"
                    and _draw_pose((("lying", 7), ("on_edge", 3)), current, 2)
                    == "on_edge"
                )
            else:
                requested = "outer_spawn_corner"
                xy = np.random.default_rng(current).uniform(-1, 1, size=2)
                ok = min(abs(xy)) >= 0.65
            if ok:
                rows.append([current, requested])
        plans[family] = rows
    return plans


if __name__ == "__main__":
    Path(__file__).with_name("hard_cases.json").write_text(
        json.dumps(build(), sort_keys=True) + "\n"
    )
