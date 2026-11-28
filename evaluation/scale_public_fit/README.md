# Running the public scale comparison

The [predeclared protocol](PROTOCOL.md) defines the train cohorts, development seeds, sealed panel and action authority. One CPU loader and two local physics workers can run alongside collection. The measured local controller needs NumPy, Pillow, the stock executor and its weights. PyTorch is required for fitting.

With the collector environment loaded from its own env.sh, set FIT to a **new private directory** on the same disk as the stock release, TRAIN_PY to the PyTorch environment, and MODAL_PY to the authenticated Modal Python environment. The commands assume the current directory is the repository root.

```sh
mkdir -p "$FIT/src"
git archive 2a25ef7 data_pipeline/scale_public | tar -x -C "$FIT/src"
"$MODAL_PY" training/scale_public_fit/stem.py "$FIT/stem.json"
"$SCALE_PY" -m training.scale_public_fit.data "$SCALE_ROOT/index.json" "$FIT/cache" --loader "$FIT/src/data_pipeline" --watch
```

Run the rolling driver in a second process with the same environment. It freezes each usable index, fits the nested cohorts, reloads the hybrid with the official self-test and evaluates the four development resets. Vikkash capped this run at 300. The current driver stops there, and the 32-case sealed panel remains reserved. Use one rolling driver per output directory.

```sh
"$SCALE_PY" -m training.scale_public_fit.rolling "$FIT" "$SCALE_ROOT/index.json" "$TRAIN_PY" --device mps --workers 2
```

Each fit directory contains the three trained arrays, parent list, cache digests, weight hashes, optimiser curves and numerical PyTorch/export parity. Each benchmark directory contains a freeze manifest, independent terminal outcomes and subtype summaries. The ordered seal comes from the participant curriculum commit, and all physics runs require the safety-enforced public engine. CPU cores and the local Mac GPU share memory. No external GPU is needed for these local fits or rollouts.

A separate bounded native experiment uses the same 100 train parents, one full six-camera window and 16 applied commands per parent. It samples two validation parents per subtype for read-only diagnostics. The existing transfer trainer adapts the last two native FLUX attention blocks and action projection, reloads its adapter and invokes the organiser self-test. This auxiliary transformer experiment and the locally deployable patch-embedding hybrid produce different artifacts. The transformer is not substituted for the locally measured model.

```sh
"$SCALE_PY" -m training.scale_public_fit.native_data "$FIT/index-100.json" "$FIT/src/data_pipeline" "$FIT/fit-100/fit.json" "$FIT/native-100.tar"
"$MODAL_PY" -m training.scale_public_fit.native_launch "$FIT/native-100.tar" "$NATIVE_SOURCE" "$FIT/native-100"
```
