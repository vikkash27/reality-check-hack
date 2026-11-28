# Replaying the four DEX-17 transfer parents

Use the repository root for all commands. The shared Modal volume is `reality-check-flux3-pilot` in environment `main`. Only the four seeds listed in the source manifest enter the test. The previous randomized Isaac pilot established the converter and cached image. Its train and development images are separate from this panel.

## Replay the saved capture

Download the checked archive to skip both scene conversion and the billed renderer. Then continue at **Frozen models and scoring**.

```sh
MOD=evaluation.isaac_pickup_alignment
RUN="$PWD/.local/dex17-saved"
mkdir -p "$RUN"
modal volume get reality-check-flux3-pilot /evaluations/dex17/isaac-transfer/de2b96cb4a/capture.tar.gz "$RUN/capture.tar.gz"
shasum -a 256 "$RUN/capture.tar.gz"
tar -xzf "$RUN/capture.tar.gz" -C "$RUN"
```

Expected SHA-256 is `f638cfaee42cf2cce98e01df9c55666caa8880fa596ab5c20c6b752497d180d6`.

## CPU preparation

Set `ENGINE` to the **engine directory inside the portal pack** published at `60b22acaa2deda6b93b18d8af04e178f62a7c561`. Set `ENGINE_PY` to Python with the pack's MuJoCo 4.0.1, NumPy, Pillow and OpenUSD 25.11. The installer for the supplied practice engine and `usd-core==25.11` provides these dependencies. Choose a fresh output directory.

```sh
RUN="$PWD/.local/isaac-transfer-reproduction"
MOD=evaluation.isaac_pickup_alignment
"$ENGINE_PY" -m "$MOD.prepare" "$RUN" "$ENGINE"
"$ENGINE_PY" -m "$MOD.audit" "$RUN" "$ENGINE" "$RUN/physics.json"
"$ENGINE_PY" -m "$MOD.native_material" "$RUN" "$ENGINE"
```

The pack includes native geom-ID masks, USD prototypes and posed layers. Native RGB comes from the current and staged goal streams at 640 × 360. The brass control re-renders the same state after applying the pack's C36000 brass RGB, shininess and specular values to the target. The control checks that all twelve current views reproduce the original RGB exactly when the material is restored. Mass, friction and joints retain the native values.

## Isaac capture

The launcher reuses the pinned NVIDIA image and the existing app setup. This command creates one billed L40S sandbox and terminates it after retrieving the logs and frame archive. It is only needed for a new capture.

```sh
PYTHONPATH="$PWD" "$MODAL_PY" -m "$MOD.run" "$RUN/pack" "$RUN/isaac" --accept-nvidia-license
```

The worker references each current/goal pair within one Kit stage, with 25 m between cells and an 8 m camera far plane. It holds geometry fixed and changes two independent properties. Warm/cool controls the dome and directional light. Wood/slate controls the table's diffuse RGB and roughness. Inference receives current and goal from the same setting. Isaac advances zero physical time. The launcher records the exact worker, pack, container and downloaded archive hashes.

## Frozen models and scoring

Set `CALIB` to the Run 88 calibration directory from `Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127`. Set `INFER_PY` to the ACT CPU environment with LeRobot 0.7.0, torch 2.15.0, torchvision 0.29.2, OpenCV, Pillow and safetensors. The RGB-only detector can also run without the optional ACT argument in an environment with NumPy, OpenCV and Pillow.

```sh
mkdir -p "$RUN/grey" "$RUN/run88" "$RUN/act/source" "$RUN/act/weights"
git archive 7dc723c6ce81fac35d72a179f6be42bc5663d0c3 | tar -x -C "$RUN/grey"
git archive 0e7093872f5d566e50d3d9917dfa797b77c45910 | tar -x -C "$RUN/run88"
git archive 2dd26b239ee9e7d9c9651623a97a83ad77bc3b05 training/act_bolt training/__init__.py | tar -x -C "$RUN/act/source"
for f in config.json model.safetensors export.json; do
  modal volume get reality-check-flux3-pilot "runs/act-bolt/standalone01a/step-10000/$f" "$RUN/act/weights/$f"
done
export PYTHONPATH="$PWD/rc_sdk"
"$INFER_PY" -m "$MOD.score" "$RUN" "$RUN/grey" "$CALIB" "$RUN/champion.json" --native-brass --view-swaps --act-package "$RUN/act"
"$INFER_PY" -m "$MOD.score" "$RUN" "$RUN/run88" "$CALIB" "$RUN/run88.json" --native-brass
"$INFER_PY" -m "$MOD.figure" "$RUN" "$RUN/champion.json" "$RUN/comparison.jpg"
"$INFER_PY" -m "$MOD.verify" evaluation/isaac_pickup_alignment/evidence
```

Inference runs in a fresh subprocess. Its stdin contains only genuinely rendered current/goal JPEGs, instruction, public proprioception, an opaque episode ID, step zero and the schema version. Both policies use their released entrypoints. The evaluator reads the resulting target from the active tray executor. The ACT bolt model uses its exported preprocessing, current views and state. The encoder comparison flattens its final ResNet spatial map without global pooling, then compares matching locations by cosine similarity. The action comparison uses its first predicted row. The evaluator discards the maps after scoring. All views, masks, ground truth and hybrid packets stay evaluation-only.

The XY metric is the Euclidean distance from the initial controller aim to the participant part body's origin, in the common horizontal world/base plane. The two bolts stand on their heads, so the physical shank projects to within 0.1 mm of the body centre in XY. The two washers lie flat. A missing aim has a null distance. Reprojection uses each matched camera's world transform, optical forward along local −Z, a centred principal point (319.5, 179.5), and focal length derived from its vertical field of view. The pose's true target height enters only this offline projection. Target mask IoU and raw visible pixel counts measure cross-renderer geometry agreement. Per-role swaps replace that role's current and goal together with native RGB and rerun the unmodified detector. They measure dependence on that input under an artificial hybrid observation.
