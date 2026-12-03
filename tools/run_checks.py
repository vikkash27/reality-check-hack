"""Run meaningful local checks; a CONTRACT ONLY self-test is not a pass."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMOKE_ENTRY = "policy.entrypoint:TeamPolicy"

if __package__:
    from .preflight import source_files
else:
    from preflight import source_files


def is_full_pass(returncode: int, output: str) -> bool:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    # FailedLoadPolicy's background thread can print this SDK header on stdout
    # after the organiser writes its verdict. Leave all other trailers intact.
    if (lines[-1:] == ["[rc_sdk] load() FAILED; full diagnostic follows:"]
            and "PASS a failed load() stays not-ready and exposes only a bounded error" in lines):
        lines.pop()
    return returncode == 0 and bool(lines) and lines[-1] == "ALL PASS"


def stage_sources(root: Path, destination: Path) -> None:
    """Copy current source, including new code but excluding Git-ignored local files."""
    files, _ = source_files(root)
    destination.mkdir(parents=True)
    for path in files:
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"Source snapshot cannot include a symlink: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def check_default_fixture_entry(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("entry_point") != DEFAULT_SMOKE_ENTRY:
        raise ValueError("The generated hold fixture belongs to policy.entrypoint:TeamPolicy. "
                         "For a different entry point, pass --weights DIR with its actual snapshot.")


def smoke(weights: Path) -> int:
    # Upstream selftest stages the source tree itself, but does not exclude .local.
    # Avoid copying simulator assets and training outputs into that temporary tree.
    with tempfile.TemporaryDirectory(prefix="rc-check-source-") as temporary:
        source = Path(temporary) / "submission"
        stage_sources(ROOT, source)
        result = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", str(weights)],
                                cwd=source, text=True, capture_output=True)
    # Keep both streams visible. Only stdout carries the organiser's verdict.
    print(result.stderr, end="", file=sys.stderr, flush=True)
    print(result.stdout, end="", flush=True)
    if not is_full_pass(result.returncode, result.stdout):
        print("CHECK FAILED: actual load()/act() must run and the self-test verdict must be ALL PASS.",
              file=sys.stderr)
        return result.returncode or 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--weights", type=Path, help="Run the actual snapshot instead of generated hold-smoke config")
    args = parser.parse_args()
    # Run before source staging or policy imports. A local check uses the current
    # working code; official practice separately requires a clean committed tree.
    preflight = subprocess.run([sys.executable, "tools/preflight.py"], cwd=ROOT)
    if preflight.returncode:
        return preflight.returncode
    if args.weights:
        weights = args.weights.expanduser().resolve()
        if not weights.is_dir():
            parser.error(f"Weights directory does not exist: {weights}")
        status = smoke(weights)
        if status:
            return status
    else:
        try:
            check_default_fixture_entry(ROOT)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        with tempfile.TemporaryDirectory(prefix="rc-hold-smoke-") as temporary:
            weights = Path(temporary)
            generated = subprocess.run([sys.executable, "scripts/make_smoke_weights.py", str(weights)], cwd=ROOT)
            if generated.returncode:
                return generated.returncode
            status = smoke(weights)
            if status:
                return status
        print("Default check supplied the HOLD smoke fixture: contract plumbing only; "
              "this does not establish learned-model loading or task success.", flush=True)
    if args.smoke_only:
        return 0
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "rc_sdk"), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for command in ([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],):
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode:
            return result.returncode
    print("LOCAL CHECKS PASSED. GPU model performance and judged-image execution require separate practice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
