# Reproduce the bolt localisation comparison

Use a checkout containing this directory, an authenticated Modal client in the main environment, the participant pack at `60b22acaa2deda6b93b18d8af04e178f62a7c561`, and the archived local scale-public ledger. The Python process for local replay needs MuJoCo 4.0.1, Pillow 13.0.0, NumPy 2.4.6 and OpenCV 4.13.0. Set `LOCAL` to the team's private workspace data directory and `ENGINE_PY` to the Mac pack interpreter. The champion directory on the Python path must be a clean checkout at `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`.

To repeat extraction, choose a new private run name. Use the pinned upstream source tree whose files match the repository's FLUX source manifest. Collection here means copying two archived decisions from each existing parent.

```sh
export RUN=paired-reproduction-01
export OUT=$(mktemp -d)
export VOL=reality-check-flux3-pilot
export PREFIX=runs/flux-grasp-localisation/$RUN
python -m training.flux_grasp_localisation.launch collect "$RUN"
python -m training.flux_grasp_localisation.launch encode "$RUN" --source "$FLUX_SOURCE" --gpu H100
modal volume get "$VOL" "$PREFIX/samples.tar" "$OUT/samples.tar"
modal volume get "$VOL" "$PREFIX/native.npz" "$OUT/native.npz"
tar -xf "$OUT/samples.tar" -C "$OUT"
```

For the exact original extraction set `RUN=paired01` and download those two artifacts directly. Choose one of the following routes for labels. Retrieve the two original label files listed in the artifact manifest, or re-run prefix replay on the same platforms as the collectors.

```sh
export RC_ENGINE_DIR="$LOCAL/contestant-pack/engine"
export RC_SAFETY_STOP=enforce
export PYTHONPATH="$PWD:$PWD/rc_sdk:$CHAMPION:$CV2_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$ENGINE_PY" -m training.flux_grasp_localisation.labels "$OUT" --ledger "$LOCAL/scale-public/v1/ledger"
python -m training.flux_grasp_localisation.linux "$LOCAL" "$OUT" "$RUN"
```

The Linux labeller uses the original Mesa software rendering image. Each replay verifies the seed's start hash, every physics step through the selected decisions, and the six original JPEGs. The learned heads take current images and public palm pose only. The geometric reference calls the champion's existing right-side fit at reset, which may also read goal images.

```sh
"$ENGINE_PY" -m training.flux_grasp_localisation.score "$OUT" rgb
"$ENGINE_PY" -m training.flux_grasp_localisation.score "$OUT" native
"$ENGINE_PY" -m training.flux_grasp_localisation.calibration "$OUT"
"$ENGINE_PY" -m training.flux_grasp_localisation.score "$OUT" report
"$ENGINE_PY" -m unittest discover -s tests -p 'test_flux_grasp_localisation.py'
make check PYTHON="$ENGINE_PY"
```

The optional coarse resolution uses the published ACT hybrid cache. Run this step only after its producer has written `cache/complete.json`. This extractor checks every input parent digest and selects existing frames by explicit frame ID.

```sh
python -m training.flux_grasp_localisation.launch coarse "$RUN"
modal volume get "$VOL" "$PREFIX/coarse.npz" "$OUT/coarse.npz"
"$ENGINE_PY" -m training.flux_grasp_localisation.score "$OUT" coarse
"$ENGINE_PY" -m training.flux_grasp_localisation.score "$OUT" report
```

The scoring step fits each head from scratch and records the prediction and uncertainty radius for each parent-held-out row. Timings depend on hardware and load. The terminal score and action metrics require a separate closed-loop run when the frozen localisation gate passes.
