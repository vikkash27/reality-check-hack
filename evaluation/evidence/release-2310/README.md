# Scratch-policy development evidence

See the [release decision](../../../docs/team/RELEASE_2310.md) and the [measured receipt](development_receipt.json). The receipt records both exact weights, their data and initialization hashes, same-start pairing, stage and safety diagnostics, and terminal outcome. Keep the authored evaluation bank under the evaluation owner's separate worktree. Use `gate.py` to compare a locked bundle after it passes the development and public checks.

Run `bash evaluation/evidence/release-2310/cycle.sh OUTPUT 1` to reproduce the unweighted experiment, or use a different output and weight `4` for the rejected reweighting. The script lists the immutable input paths it expects as environment variables, builds a minimal local participant root, runs the organiser's actual-weight harness, and resumes completed parts of the cycle. Use the participant engine and allow native rendering. The four reusable starts are development-only. Their executable descriptions are in `pure_run.py`.

| Local artifact | Path relative to worktree |
| --- | --- |
| Checkpoint, config and training receipt | `.local/release-2310/pure-v1/`, `.local/release-2310/pure-prefix-v2/` |
| Exact-weight local contract logs | `.local/release-2310/pure-v1-selftest.log`, `.local/release-2310/pure-prefix-v2-selftest.log` |
| Native scores, action traces and six-view GIFs | `.local/release-2310/contact-audit/{pure-v1,pure-prefix-v2}/{washer,mixed,tray,fixture}/` |
| Correct-pack repository checks | `.local/release-2310/make-check-newest.log` |
| Historical official baseline record | `.local/release-2310/private-official-baseline.json` (team-private) |

`make check` with `RC_ENGINE_DIR` set to the pinned participant engine passed 261 tests with 30 optional skips. The default local engine selected an older checkout and failed SafetyBox-dependent tests. The exact-model official harness returned `ALL PASS` for both versions on macOS. These two checks are distinct from closed-loop success and the required pinned offline AMD64 run.
