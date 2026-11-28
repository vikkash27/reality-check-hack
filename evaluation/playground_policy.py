"""Start Kazy's pinned local playground policy on 127.0.0.1:18095."""
import argparse
import io
import json
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile

from evaluation.kazy_release import CODE, MODEL, prepare

ROOT = Path(__file__).resolve().parents[1]
NAME = "rc-playground-visionik"


def check_tracked_files(source, revision):
    status = subprocess.run(["git", "-C", source, "diff", "--quiet", revision, "--"])
    if status.returncode:
        raise SystemExit("Cached policy checkout has tracked changes. Restore the pinned release before running.")


def export_source(source, revision, location):
    # Export the commit itself. Local bytecode and other untracked files never enter /submission.
    data = subprocess.check_output(["git", "-C", source, "archive", "--format=tar", revision])
    location.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=revision[:8] + "-", dir=location))
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(dest, filter="data")
    dest.chmod(0o755)
    return dest


def main(name=NAME, port=18095):
    release = prepare(ROOT / ".local/releases/kazy")
    source = release / "code"
    check_tracked_files(source, CODE)
    runtime = json.loads((ROOT / "docs/competition/runtime/release.json").read_text())["image"]
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "amd64", "amd64": "amd64"}[platform.machine().lower()]
    target = f"linux/{arch}"
    image = runtime["repository"] + "@" + runtime["platform_digests"][target]
    # A container started by this command can be reused while it is running.
    found = subprocess.check_output(["docker", "ps", "--filter", f"name=^{name}$", "--format", "{{.Names}}"], text=True)
    if found.strip() == name:
        info = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]
        labels = info["Config"]["Labels"]
        if (info["Config"]["Image"] != image or labels.get("rc.playground.code") != CODE
                or labels.get("rc.playground.weights") != MODEL):
            raise SystemExit(f"Existing container {name} differs from this candidate.")
        print(f"Playground policy is already running on 127.0.0.1:{port}")
        if labels.get("rc.playground.source") != "archive":
            print("This live session uses the earlier checkout mount. Its next fresh start will use the commit archive.")
        return
    source = export_source(source, CODE, ROOT / ".local/playground/policy-source")
    subprocess.run(["docker", "run", "--rm", "-d", "--name", name, "--platform", target,
                    "--label", "rc.playground.source=archive", "--label", f"rc.playground.code={CODE}", "--label", f"rc.playground.weights={MODEL}",
                    "--read-only", "--tmpfs", "/scratch:rw,exec,mode=1777", "--tmpfs", "/tmp:rw,exec,mode=1777",
                    "--cap-drop=ALL", "--security-opt=no-new-privileges", "-p", f"127.0.0.1:{port}:8080",
                    "-v", f"{source}:/submission:ro", "-v", f"{release / 'weights'}:/weights:ro", image], check=True)
    print(f"Playground policy starting on 127.0.0.1:{port}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-pack", type=Path, help="Use the supplied SDK and the current native Python environment.")
    parser.add_argument("--release-cache", type=Path, default=ROOT / ".local/releases/kazy",
                        help="Directory containing the pinned Kazy release cache.")
    args = parser.parse_args()
    if args.native_pack:
        from evaluation.native_practice import serve_policy

        release = prepare(args.release_cache)
        check_tracked_files(release / "code", CODE)
        with tempfile.TemporaryDirectory(prefix="rc-playground-") as temporary:
            folder = Path(temporary)
            source = export_source(release / "code", CODE, folder)
            serve_policy(source, args.native_pack.resolve() / "starter/rc_sdk",
                         release / "weights", folder / "port.json", port=18095)
    else:
        main()
