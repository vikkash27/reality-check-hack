"""Run inside the offline sandbox. Retain the first command of every scored journal."""
import json
from pathlib import Path
import tarfile

from run88_probe import emit, run


def main():
    # The same five published bytes already exist in the team's read-only reproduction archive.
    expected = json.loads(Path("/gate/inputs.json").read_text())["weights"]
    weights = Path("/weights")
    weights.mkdir(exist_ok=True)
    with tarfile.open("/assets/grey-kit-reproduction.tar") as archive:
        for name in expected:
            member = archive.getmember("./pilot100/weights/" + name)
            if not member.isfile() or member.size > 65536:
                raise ValueError(f"Unexpected calibration member {name}")
            (weights / name).write_bytes(archive.extractfile(member).read())
    # Upstream probe verifies all mounted bytes before load, then runs the official HTTP client.
    run("bolt_to_tray,bolt_and_nut_to_fixture")
    for path in sorted(Path("/scratch/journals").glob("episode-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["type"] == "episode_start":
                    task, seed = row["task_id"], row["seed"]
                elif row["type"] == "step":
                    emit("first", dict(task=task, seed=seed, step=row["step"], action=row["action"]))
                    break


if __name__ == "__main__":
    main()
