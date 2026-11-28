# Reproduce the corrective ACT experiment

Run from the repository root. The staging command resolves the shared checkout's .local directory through Git. It reads the stopped collection's ledger, the participant pack and the ab823f4 calibration there. Keep the organizer engine environment and the ACT inference environment separate. Set `work` to a fresh local directory, `shared` to the main checkout's .local directory, and `run` to a new alphanumeric identifier.

```sh
export CORRECTION_INDEX=/tmp/dex12-corrective-index.json
modal volume get -e main reality-check-flux3-pilot \
  datasets/scale-public/v1/indexes/71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077.json "$CORRECTION_INDEX"
python3 -m training.act_corrective_approach.stage "$work/source"
```

Use Python 3.12 or later for staging. The engine environment is configured by `$shared/scale-public/v1/env.sh`. Start the pilot with the staged 7dc723c teacher.

```sh
source "$shared/scale-public/v1/env.sh"
export CORRECTION_SOURCE="$work/source"
export PC_TEACHER="$CORRECTION_SOURCE/teacher"
export PYTHONPATH="$CORRECTION_SOURCE:$PC_TEACHER:$PYTHONPATH"
"$SCALE_PY" training/act_corrective_approach/collect.py 23681000 "$work/pilot"
```

After the recovery gate passes, run these commands with the Python environment that has the Modal client. The second command requires completed receipts or explicit rejection records for all 101 assigned seeds.

```sh
python -m training.act_corrective_approach.jobs collect "$run"
python -m training.act_corrective_approach.jobs fit "$run"
```

Use the immutable file digests in the model readbacks to verify the two fitted checkpoints. For a new run, this also downloads and checks the official self-test results. The original arm uses the pinned standalone step-10000 weights with the same calibration files under geometry.

```sh
python3 -m training.act_corrective_approach.readback "$run" corrected "$work/corrected" "$work/verified/corrected"
python3 -m training.act_corrective_approach.readback "$run" control "$work/control" "$work/verified/control"
```

Set `ACT_PYTHON` to the interpreter with LeRobot 0.7 and PyTorch, `RC_SDK_DIR` to the starter SDK directory and `ACT_SOURCE` to the staged source and teacher directories as below. Select the verified weights directory for each learned arm in `ACT_SNAPSHOT`. Preserve the engine environment's geometric `RC_WEIGHTS_DIR`.

```sh
export ACT_SOURCE="$CORRECTION_SOURCE:$PC_TEACHER" RC_SDK_DIR="$PWD/rc_sdk"
export HF_HUB_OFFLINE=1
"$SCALE_PY" training/act_corrective_approach/physical.py geometric "$work/physical"
# Repeat the following command for original, control and corrected.
"$SCALE_PY" training/act_corrective_approach/physical.py "$arm" "$work/physical"
python3 -m training.act_corrective_approach.report "$work/physical" "$work/paired.json"
```

The summary checks all 40 endpoint traces and all six reset-image digests per trial. The policy receives actual current JPEGs at every decision, so later observations differ as soon as the executed trajectories diverge.
