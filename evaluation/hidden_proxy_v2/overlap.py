"""Audit published revisions and supplied local metadata without displaying private case inputs."""

import json
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from identity import digest


def audit(private, metadata_roots):
    banks = [
        json.loads((private / (s + ".json")).read_text())["parents"] for s in ("A", "B")
    ]
    all_parents = banks[0] + banks[1]
    seeds = {p["seed"] for p in all_parents}
    ids = {case["episode_id"] for p in all_parents for case in p["cases"]}
    groups = {p["parent"] for p in all_parents}
    layouts = {digest(p["xy"]) for p in all_parents}
    assert len(seeds) == len(groups) == len(layouts) == 32 and len(ids) == 40
    # The organiser's 32 reserved public curriculum starts have no reset journals.
    # Verify their declared seeds and all translated train siblings directly from their registry.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data_pipeline.public_curriculum.protocol import cases

    curriculum = {s: list(cases(s)) for s in ("train", "validation", "sealed")}
    assert all(p["seed"] not in seeds for rows in curriculum.values() for p in rows)
    resets = json.loads((private / "native_reset_fingerprints.json").read_text())
    native = set(resets["A"] + resets["B"])
    assert len(native) == 32
    linux = set()
    for f in private.glob("results*/*.json"):
        if f.name != "launch.json":
            linux.add(json.loads(f.read_text())["reset"]["physics"])
    values = {str(s) for s in seeds} | ids | groups | native | linux
    # Search every reachable textual source and manifest version in the repository, once per blob.
    objects = (
        subprocess.check_output(["git", "rev-list", "--objects", "--all"])
        .decode()
        .splitlines()
    )
    suffixes = {
        ".py",
        ".sh",
        ".json",
        ".jsonl",
        ".md",
        ".csv",
        ".toml",
        ".yaml",
        ".yml",
        ".txt",
    }
    blobs = {
        line.partition(" ")[0]
        for line in objects
        if " " in line
        and Path(line.partition(" ")[2]).suffix in suffixes
        and not line.partition(" ")[2].startswith("evaluation/hidden_proxy_v2/")
    }
    data = subprocess.check_output(
        ["git", "cat-file", "--batch"], input=("\n".join(sorted(blobs)) + "\n").encode()
    )
    # Fixed string whole-token matching on text; a hit must be adjudicated before publication.
    with tempfile.TemporaryDirectory(dir=private) as temp:
        pattern = Path(temp) / "opaque"
        pattern.write_text("\n".join(values) + "\n")
        cmd = ["rg", "-w", "-F", "-f", str(pattern)]
        result = subprocess.run(cmd + ["-q", "--text", "-"], input=data, check=False)
        assert result.returncode == 1, "private identifier intersects a published blob"
        worktree_files = []
        inventory = subprocess.check_output(
            ["git", "worktree", "list", "--porcelain"], text=True
        )
        roots = [
            Path(line.removeprefix("worktree "))
            for line in inventory.splitlines()
            if line.startswith("worktree ")
        ]
        missing = [r for r in roots if not r.is_dir()]
        for checkout in roots:
            if checkout in missing:
                continue
            dirty = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "ls-files",
                    "-mo",
                    "--exclude-standard",
                    "-z",
                ]
            )
            for raw in dirty.split(b"\0"):
                rel = raw.decode()
                f = checkout / rel
                if (
                    f.is_file()
                    and f.suffix in suffixes
                    and not rel.startswith("evaluation/hidden_proxy_v2/")
                ):
                    worktree_files.append(str(f))
        for i in range(0, len(worktree_files), 100):
            result = subprocess.run(
                cmd + ["-q", "--", *worktree_files[i : i + 100]], check=False
            )
            assert result.returncode == 1, (
                "unpublished worktree identifier matched or read failed"
            )
        local_count = 0
        for root in metadata_roots:
            files = subprocess.run(
                [
                    "rg",
                    "--files",
                    "--hidden",
                    "-g",
                    "*.json",
                    "-g",
                    "*.jsonl",
                    "-g",
                    "!**/.git/**",
                    str(root),
                ],
                capture_output=True,
                check=False,
            ).stdout.splitlines()
            local_count += len(files)
            for start in range(0, len(files), 100):
                batch = files[start : start + 100]
                result = subprocess.run(cmd + ["-q", "--", *batch], check=False)
                assert result.returncode == 1, (
                    "private identifier intersects local metadata or a read failed"
                )
    return {
        "parents": 32,
        "episode_ids": 40,
        "unique_layouts": 32,
        "distinct_native_reset_hashes": len(native),
        "linux_diagnostic_resets": len(linux),
        "reachable_text_blobs": len(blobs),
        "text_blob_set_sha256": sha256("\n".join(sorted(blobs)).encode()).hexdigest(),
        "worktrees_audited": len(roots) - len(missing),
        "registered_checkouts_missing_from_disk": len(missing),
        "unpublished_text_files": len(worktree_files),
        "local_metadata_files": local_count,
        "local_roots": [str(p.name) for p in metadata_roots],
        "curriculum_rows": {k: len(v) for k, v in curriculum.items()},
        "hits": 0,
        "scope": "Exact IDs, seeds and available state hashes. Generated ranges in the 32-bank checked from source. No original sealed-bank rollout. Unpublished external records without identifiers cannot be compared.",
    }


if __name__ == "__main__":
    print(
        json.dumps(audit(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]), indent=2)
    )
