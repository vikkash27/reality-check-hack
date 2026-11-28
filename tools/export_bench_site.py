"""Build a portable static review site containing selected local practice results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

SITE = Path(__file__).resolve().parents[1] / "evaluation" / "bench_site"
REPORT_FIELDS = ("scorer", "total", "breakdown", "episodes", "startup", "act_budget_s", "label")
DIAGNOSTIC_FIELDS = ("report_kind", "suite", "suite_sha256", "status", "expected_cases", "completed_cases",
                     "full_suite", "protocol_modified", "strict_successes", "strict_suite_pass", "strict_gates",
                     "max_steps", "candidate", "source_commit", "pack_revision", "release_sha256",
                     "engine_revision", "engine_revision_basis", "image_platform_digest", "weights_manifest_sha256")
PROVENANCE_FIELDS = ("git_sha", "hf_repo", "hf_sha", "image_platform_digest", "image_manifest_digest", "tree_sha256")


def add_report(catalog: dict, site: Path, path: Path) -> None:
    raw = path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict) or not isinstance(report.get("episodes"), list) or not report["episodes"]:
        raise ValueError(f"{path} has no official practice episodes")
    if any(not isinstance(row, dict) or "task" not in row or "seed" not in row for row in report["episodes"]):
        raise ValueError(f"{path} contains an episode without a task or seed")
    digest = hashlib.sha256(raw).hexdigest()
    if any(row.get("source_sha256") == digest for row in catalog["runs"]):
        return
    public = {key: report[key] for key in REPORT_FIELDS if key in report}
    if report.get("report_kind") == "public_diagnostic_summary":
        public.update({key: report[key] for key in DIAGNOSTIC_FIELDS if key in report})
    provenance = report.get("provenance") or {}
    public["provenance"] = {key: provenance[key] for key in PROVENANCE_FIELDS if key in provenance}
    identifier = f"practice-{digest[:16]}"
    relative = f"data/{identifier}.json"
    (site / relative).write_text(json.dumps(public, indent=2, allow_nan=False) + "\n")
    kind = str(public.get("suite", "Practice")).replace("_", " ")
    revision = str(provenance.get("git_sha") or public.get("source_commit") or digest)[:8]
    title = f"{kind} {revision} · {len(report['episodes'])} cases"
    catalog["runs"].insert(0, {"id": identifier, "title": title, "path": relative, "source_sha256": digest})


def export(output: Path, reports: list[Path]) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "site"
        shutil.copytree(SITE, staged)
        index = staged / "data" / "catalog.json"
        catalog = json.loads(index.read_text())
        for report in reports:
            add_report(catalog, staged, report)
        index.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        export(args.output, args.report)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Export failed: {exc}\n")
