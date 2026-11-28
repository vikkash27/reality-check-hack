# DEX-11 M24 and M36 teacher supervision

The earlier size pilot supplied 325 M36 windows and zero M24 windows. The pinned CPU RGB teacher supplied 410 M24 and 428 M36 windows from a new training panel. The two panels use different layouts, so their completion rates do not measure a paired teacher improvement.

| Requested nut | Attempts | Replay-verified completions | Windows | Flat completions / attempts | On-edge completions / attempts |
|---|---:|---:|---:|---:|---:|
| M24 | 24 | 14 | 410 | 14/18 | 0/6 |
| M36 | 24 | 14 | 428 | 13/18 | 1/6 |

Twenty of 24 layouts contributed demonstrations. Eight completed both size requests. On all 24, the three initial current JPEGs, public proprioception and physics fingerprint matched between requests, and all three goal JPEGs differed. Each of the eight dual successes supplied a frame-zero pair with meaningfully different applied actions under the repository's condition-pair audit. The 838 distinct window files have 830 distinct current-image/state inputs.

M24 failures were four unconfirmed goal pockets, four lifts without held placement, and two correct source estimates without requested-part pad contact. Four M36 failures chose the wrong source. Three had no requested-part contact and three lifted without completing placement. Every failed trial retains its command journal and contributes zero imitation windows. Successes for each size span all four rooms. On-edge M24 remains a data gap.

## Learner handoff

The shared project checkout contains the complete bank at `.local/nut-teacher/dex11-rgb-v1/windows/manifest.json`. The full manifest SHA-256 is `6f4dd7be7973a9fa5b839b2af4e53766ca4658e0b8fc005b649a140082553863`.

Each NPZ has six public uint8 RGB views, one measured seven-channel state, and sixteen applied seven-channel commands. Current and goal camera order is wrist, left, right. Channel seven is the absolute gripper command. Instructions and the pre-action frame index are in the manifest. Per-episode sidecars include the requested and applied commands, commanded targets, terminal state, source attribution, settled posture, contact, lift and outcome. These fields are offline supervision. The capture breaks on the first terminal step and the window writer requires sixteen existing actions.

The `approach/` directory is ready for the input argument of `training.grey_kit_adapter.fit`. It adds 84 successful training windows with frames below 24, preserving the original 156 rows, 12 frozen validation parents and their 44 windows. It now covers 51 training parents. Its `panel.json` records the combined source identity. The original launcher hardcodes its earlier dataset ID in its run receipt. Use the combined panel digest when recording future training. The six-view preprocessor and CPU learner batch builders read a verified pair from parent 11860203 and reproduced all six image tensors and journal action labels.

Three immutable tar archives are in the existing private Modal volume `reality-check-flux3-pilot`, environment `main`. The structured results contain their individual paths, SHA-256 hashes, split audit, batch readback, and independent physical rerun results. All three downloaded copies matched their local SHA-256. [Verification record](evidence/result.json)

To retrieve the windows, run from this repository's root.

```sh
out=.local/nut-teacher/imported
mkdir -p "$out"
archive=$(jq -r .archive.path data_pipeline/nut_teacher/evidence/result.json)
modal volume get -e main reality-check-flux3-pilot "$archive" "$out/windows.tar"
test "$(shasum -a 256 "$out/windows.tar" | cut -d' ' -f1)" = "$(jq -r .archive.sha256 data_pipeline/nut_teacher/evidence/result.json)"
tar -xf "$out/windows.tar" -C "$out"
```

For the prepared approach inputs or the full-resolution wire JPEGs and journals, use `.archive.approach` or `.archive.journals` from the same record.

## Provenance and reproduction

The data owner froze the training panel in commit `05a7ad9`, from integration commit `a2b12e5`, before teacher rollouts. The 24 parent seeds are 11860200–11860223. Each official room contributes six layouts. The M16 washer, M12 nut and M30 nut distractors each occur on eight. Source positions vary continuously and part identities swap between positions. The manifest records both task specs for every seed. The exclusion index covers 585 prior seed IDs and 288 recorded reset hashes including the teacher's original 40 layouts, the sealed kit audit and the earlier pilot's 25 validation layouts. Both intersection sizes were zero. [Frozen panel and reference checksums](evidence/panel.json)

The source ranker is the `rgb` mode at `70884103f7517f3aaa7dffef7d4887ca408d4c04`. It used the participant controller at `5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed`. The engine was the stock participant pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, using OpenCV 4.13.0, Pillow 13.0.0 and enforced protective stops on Apple Silicon. These are team-authored simulator training layouts. There was no GPU job, learner fit, or official submission.

A fresh environment replayed all 30,942 steps, including all failures. Verification compared every applied increment, gripper command, measured state and post-step physics hash, along with terminal outcomes and the JPEG bytes of each admitted window. A second end-to-end replay produced identical manifest bytes. A separate teacher execution on parent 11860203 reproduced both 248-step success journals byte for byte.

From the data checkout, use the local practice environment and pinned external sources. Adjust the shared data directory and Python paths to match your machine.

```sh
shared="$HOME/.t3/projects/reality-check-hack/.local"
extern=.local/nut-teacher-extern
out=.local/nut-teacher/reproduction
py="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
mkdir -p "$extern/participant"
git archive 70884103f7517f3aaa7dffef7d4887ca408d4c04 training/nut_perception | tar -x -C "$extern"
git archive 5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed | tar -x -C "$extern/participant"
git archive 0fff0c1f604b2c2f4bdb4929c6642d967a0db707 training/grey_kit_adapter | tar -x -C "$extern"
export RC_ENGINE_DIR="$shared/contestant-pack/engine"
export RC_WEIGHTS_DIR="$shared/flux-lead-data/size-pilot/weights"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=".:rc_sdk:/tmp/rc-bolt-cv"
"$py" -m data_pipeline.nut_teacher.capture "$extern" "$out" --workers 3
"$py" -m data_pipeline.nut_teacher.replay "$out" --workers 3
"$py" -m data_pipeline.nut_teacher.replicate "$out" "$extern"
"$py" "$extern/training/grey_kit_adapter/prepare.py" "$shared/flux-lead-data/pilot100" "$out/base-approach"
"$py" -m data_pipeline.nut_teacher.bridge "$out/windows" "$out/base-approach" "$out/approach"
tar -cf "$out/windows.tar" -C "$out" windows
tar -cf "$out/approach.tar" -C "$out" approach
tar -cf "$out/journals.tar" -C "$out" episodes capture.json
PYTHONPATH=.:rc_sdk:/tmp/rc-dex12-cpu-probe /tmp/rc-playground-fit-venv/bin/python \
  -m data_pipeline.nut_teacher.audit "$out" "$shared" "$out/base-approach" "$extern" "$out/result.json"
"$py" -m unittest discover -s tests -p test_nut_teacher.py
make check PYTHON="$py"
```

The tar identity includes filesystem metadata. Compare window hashes, replayed steps, and the panel and manifest identities for a same-runtime reproduction. The evidence records the original absolute engine directory as part of runtime provenance.
