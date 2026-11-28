"""Pre-outcome schedule. Evaluation is reserved and never enters the collection queue."""

from pathlib import Path

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
TEACHER = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
RUN88 = "0e7093872f5d566e50d3d9917dfa797b77c45910"
BASE = "bd8fc0ef4ffcdfeb3b4f5a3729683a3961aecfc3"
TRAY, FIXTURE = "bolt_to_tray", "bolt_and_nut_to_fixture"
ROOMS = ("office", "workshop", "industrial_bay", "real_cell")
# Per arm, half of each range per task. Even/odd tray seeds are the two stock variants.
ARMS = {"train": (7942100, 48), "validation": (7942300, 4), "sealed": (7942500, 16)}
ROLES = ("wrist", "left", "right")
HERE = Path(__file__).resolve().parent


def cases(arm):
    start, count = ARMS[arm]
    for i in range(count):
        for j, task in enumerate((TRAY, FIXTURE)):
            seed = start + i + j * count
            parent = f"{task}:{seed}"
            # Rotate pairs through each room independently for each tray subtype.
            room = ROOMS[(i // 2 + i % 2 + j) % 4]
            row = dict(parent=parent, seed=seed, task=task, room=room, split=arm,
                       scene_group=parent, shard=i // 4)
            yield dict(row, variant="clean", dx_m=0.0)
            if arm == "train" and i % 8 in (0, 1):
                yield dict(row, variant="shift", dx_m=0.003 if i % 2 else -0.003)
