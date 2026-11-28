# Project Sim transfer pilot, DEX-17

Candidate `c11228a` and its parent `7dc723c` both completed **0 of 12** spatial nut-to-tray cases and scored zero on each. On two unmodified public practice resets, they issued byte-identical applied commands. Both completed bolt-to-tray in 287 steps for **95.639** points and scored **7.500** on the unfinished bolt-and-nut fixture. All 28 runs kept the decoys clear and finished without a protective stop or command clamp. [Native scorer results and reset hashes](paired-v1.json)

## Where the candidate stopped

- On the six grey, flat cases, it selected the correct nut, classified it as edge-on, and attempted two pushes before giving up. It made no contact. Clearing the initial side-camera edge heading in a separate six-case diagnostic still produced the edge-recovery path and zero contact. The diagnostic kept the live wrist estimator and the stock motion code.
- On the three grey, edge-on cases, the candidate withheld motion because its inventory lacked a comparison nut.
- On all three gold renderings of the deep-chamfer nut, the candidate stopped at goal-tray occupancy. The paired grey and gold scenes share native reset state, proprioception, collider, mass, inertia, friction and drop results. Only the target’s colour, specular response and shininess change. Both the current and goal views reflect the altered material.

The same flat-start failure also occurred on the stock M24 mesh. Fix and retest pose classification before treating chamfer or size as the cause. Check the goal-tray occupancy test separately on the paired materials. These measurements give no basis to promote the candidate on this transfer panel.

## Physical validation

The authored panel crosses three layouts, near-flat, far-flat, and near-edge, with stock grey M24, two grey Project Sim derivatives, and a gold rendering of the deep-chamfer derivative. The two flat layouts share room, fixture, seed and target yaw. They exchange the target and comparison spawn regions and use the corresponding instruction. The two near layouts retain the same sites and instruction and change the target’s starting orientation. The scorer uses the measured settled layout, with a 97–112 mm margin between the two nuts’ distances to the tray. The stock M30 comparison nut and M33 washer are decoys.

The derivatives are measured at 35 and 36 mm across flats, 20 and 21 mm thick, with 0.70 and 1.80 mm chamfers and simulated grey-PLA masses of 9.39 and 10.33 g. Each has an active convex exterior collider and at least 26.7 mm conservative clearance at the tray centre. A separate 25 mm drop on every authored reset satisfied the native scorer’s placement, release, rest and hold checks in seven steps. The convex colliders fill the visual bore for contact, so these geometries support external grasp and tray placement only. [Asset dimensions, licence and source checksums](assets-v1.json)

All custom cases use seed `8625100` and the office room. Public controls use `8625104` in workshop and `8625105` in real cell. The comparison verified the native reset hash, current and goal JPEG hashes, proprioception hash and instruction for every matched pair. All custom trials are held out of training. The drop checks are fit tests and contribute zero policy demonstrations. Rebuilding from the pinned catalogue reproduced all four OBJ hashes and the asset manifest byte for byte. SimReady Hardware is by Project Sim (Kaedim), CC BY 4.0, pinned at `827f45cdffe63ae699351fdba58c50de73e4d40a`. [Upstream licence and asset catalogue](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a)

## Reproduce on the CLI

Set `PACK` to the extracted participant pack, `PY` to a Python 3.12 environment with MuJoCo 4.0.1, NumPy 2.4.6, Pillow 13.0.0 and OpenCV 4.13, and `RUN` to an absolute, fresh output directory. Asset rebuilding additionally uses usd-core 25.11. The runner checks the source and calibration bytes.

```sh
mkdir -p "$RUN"
git clone --single-branch --branch runtime/day2-camera-binding-v1 \
  https://github.com/vikkash27/reality-check-hack.git "$RUN/candidate"
git -C "$RUN/candidate" checkout --detach c11228afb56e525935cc41873a57bb8172a947c1
mkdir "$RUN/baseline"
git -C "$RUN/candidate" archive 7dc723c6ce81fac35d72a179f6be42bc5663d0c3 | tar -xf - -C "$RUN/baseline"
WEIGHTS="$(hf download Kazybek/dexterous-visionik-v1 --revision ab823f483316f619f091c7a2201249b8ef1f5127)"
export PYTHONPATH=".:$PACK/starter/rc_sdk" PYTHONDONTWRITEBYTECODE=1 RC_RENDER_OFFSAMPLES=0
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MOD=data_pipeline.projectsim_curriculum
"$PY" -m "$MOD.assets" "$RUN/assets"
for arm in baseline candidate; do
  "$PY" -m "$MOD.paired" run --arm "$arm" --source "$RUN/$arm" --engine "$PACK/engine" \
    --assets "$RUN/assets" --weights "$WEIGHTS" --out "$RUN/$arm.json"
done
"$PY" -m "$MOD.paired" run --arm candidate --diagnose-edge-hint --source "$RUN/candidate" \
  --engine "$PACK/engine" --assets "$RUN/assets" --weights "$WEIGHTS" --out "$RUN/edge-diagnostic.json"
"$PY" -m "$MOD.paired" compare "$RUN/baseline.json" "$RUN/candidate.json" "$RUN/paired.json" \
  --diagnostic "$RUN/edge-diagnostic.json"
```

## Handoff

- **Ownership and status.** DEX-17, core simulation/data workstream, requested by Vikkash. Input `main` `f9b931eecc4407231d894b8780c8025e2bca1522`. Scope `data_pipeline/projectsim_curriculum/`. Paired practice complete. Vendor reconstruction is blocked on account access and credit verification.
- **Verification.** The organiser self-test on the exact candidate and calibration returned `ALL PASS` with ten checks. `RC_ENGINE_DIR="$PACK/engine" make check PYTHON="$PY"` ran 283 tests with 17 skips and no failures. The paired pilot used the native arm64 engine from pack `60b22ac` and the original scorer. The baseline and candidate passes took 57.79 s and 62.40 s of wall time, respectively. The largest cumulative candidate `act()` time was 0.439 s in-process and the largest load time was 4.3 ms. HTTP latency, memory, FLUX inference and real-arm performance were outside this run.
- **Remote generation.** The current shell and active Modal workspace exposed no Project Sim token. The settings read without authentication returned HTTP 401. The published API has no balance endpoint. No vendor credits, paid compute or official submission slot were used. Configure `PROJECTSIM_TOKEN` through the local environment or the project’s Modal secret store and verify at least six **gift** credits in Project Sim Billing before running the existing idempotent request. A rigid MuJoCo reconstruction reserves six and settles at four. [Prepared request](remote_request.json) · [API schema](https://api.projectsim.ai/openapi.json) · [Project Sim pricing and reservation rules](https://docs.projectsim.ai/creating-assets/assets-standard#pricing)
