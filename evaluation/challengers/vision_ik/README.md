# Camera-based bolt and washer placement

The `eval/washer-pickup` candidate adds M33 washer pickup and tray placement to the
existing camera/IK controller. It uses contestant RGB, instruction and measured
proprioception only. No simulator object pose enters the policy.

## Verified candidate

The final frozen candidate passed all four development/regression cases through
the official native engine and HTTP runner, with 1,200-step ceilings and the
team's conservative 60-second request cap:

| Seed | Part | Steps | Points | Precision |
|---|---|---:|---:|---:|
| 0 | Bolt regression | 222 | 99.34 | 100% |
| 1 | Washer development | 224 | 99.21 | 100% |
| 2 | Bolt regression | 241 | 98.16 | 100% |
| 3 | Washer development | 188 | 101.74 | 100% |

**4/4 completed; four-case mean 99.62 points.** No clamps, malformed holds, policy
errors or safety notices. Longest cumulative `/act` time was 0.663 seconds. The
bolt results retain the previous controller's exact step counts and scores.

An independent native simulator callback evaluation on previously unused washer
seeds 5 and 7 also completed: **188 / 190 steps, 101.74 / 101.59 points**, both at
100% precision. Those two checks did not measure HTTP request time. They were not
used to tune this candidate. Do not combine their timing with the HTTP runner.

[Compact results, source hashes and limitations](washer-report.json).
Verification: **21 unit tests passed; exact-snapshot organiser self-test 10 passed,
ALL PASS.** These are native Mac CGL results, not judged-image or real-arm results.

## What changed

- Detect the 60 mm washer in the live wrist image using measured camera pose and
  projected shape/size. This avoids the background changes that confused the
  earlier side-image difference and rejects smaller clutter nuts.
- Descend to palm height table +116 mm with a 2 mm tolerance. The 5 mm washer is
  too thin for the existing bolt grasp height of +129 mm.
- Keep the grip through lift/transfer, then orient finger opening along the
  tray's long axis and release at table +170 mm. Opening across the narrow side
  collided with the adjacent tall fixture block during development.
- Load the washer grasp/release heights and tolerance from a new numeric
  `washer_control` array. This **schema-2 snapshot is local and unpublished**.
  Old schema-1 snapshots remain supported and retain bolt-only behavior.

The existing bolt perception, waypoints, timings and action limits are unchanged.
The known bolt seed-6 failure remains unresolved. Fixture insertion and hidden
manipulation tasks remain unsupported or untested. The goal wrist detector still
uses the public practice renderer's fixed capture pose; verify that calibration
before using real goal photos.

## Reproduce

Team source: <https://github.com/vikkash27/reality-check-hack>.
Task branch: `eval/washer-pickup`; input:
`a57584c72fa6714431e67f9361070750d7716c20`.
Published participant pack: `f864e36a1fd1d948222db176a43043a7e3b8db03`.
Writes are confined to this directory; local model/output artifacts belong outside
Git. The previously submitted code and HF snapshot are unchanged.

```sh
pack=/absolute/path/reality-check-practice
release=/absolute/path/new-washer-release
py="$pack/engine/.venv/bin/python"
"$py" -m unittest discover -s evaluation/challengers/vision_ik -v
"$py" evaluation/challengers/vision_ik/export_release.py --pack "$pack" --output "$release"
(cd "$release/code" && "$py" scripts/selftest.py --weights "$release/weights")
```

The exporter writes standalone `code/` with manifest `challenger:VisionIK`, numeric
`weights/`, unchanged organiser self-test files, attribution and SHA-256 provenance.
It refuses to overwrite an existing release. The runtime loads `/weights` or the
explicit local `RC_WEIGHTS_DIR`; invalid or missing calibration fails loading.
The official snapshot checks permit NPZ; the loader validates tensor shape, type,
finiteness, supported heights and timing limits.

Run the public engine and the exported SDK policy on private local ports, then:

```sh
"$pack/runner/.venv/bin/python" -m rc_runner.practice \
  --engine http://127.0.0.1:ENGINE_PORT --policy http://127.0.0.1:POLICY_PORT \
  --tasks bolt_to_tray --seeds 0,1,2,3 --judged \
  --scenario-seconds 60 --max-steps 1200 --journal-dir "$release/journals"
```

Set `MUJOCO_GL=cgl` on macOS, `egl` where appropriate on Linux. This native harness
is separate from the official Docker/image practice gate. The runner reports the
standard 90-second budget while `--scenario-seconds 60` enforces the local cap.

Historical bolt evidence remains in [placement-report.json](placement-report.json)
and [HISTORY-grasp-only.md](HISTORY-grasp-only.md); it does not supersede this paired
washer candidate report. Keep this candidate separate from the team's independent
`washer_tray` experiment and compare matched evidence before promotion.
