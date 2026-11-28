# ML-03 Moondream 2 handoff

**Done · CORE learning · Vikkash Sureshkumar, integration sponsor · Codex**

Keep the incumbent. Both Moondream arms improved on the frozen rules by one paired case and trailed the equally fitted geometry-only control by one. All arms ranked the same 28 of 36 positive pairs correctly before applying confidence and agreement checks. The differences came from abstention. The final result did not meet the preregistered advancement criterion, so there were no terminal rollouts, full HTTP latency tests or official submissions for this experiment.

## Held-out grounding

The final panel contains 36 consistent requests and 12 contradictory requests from 12 independent parent layouts. The source generator found the target for 28 of the 36 consistent requests. A ranker constrained to those proposals could not recover the other eight. The correct destination was the raw top-ranked seat in all 36.

- Frozen geometry accepted **22/36** correct pairs and abstained on 14 consistent cases.
- Frozen Moondream with geometry accepted **23/36** correct pairs and abstained on 13.
- Fitted geometry accepted **24/36** correct pairs and abstained on 12.
- Fitted Moondream with geometry accepted **23/36** correct pairs and abstained on 13.
- Every arm abstained on all 12 contradictions, with zero accepted source decoys, unknown sources or wrong seats on the consistent cases. The fitted Moondream arm got 12/12 twin-nut, 7/12 different-size nut and 4/12 different-size bolt pairs.
- Standalone Moondream points hit 64 of 90 visible source instances across the three cameras, with 25 decoy hits. They hit 62 of 107 visible goal-part instances, with 39 decoy hits. The goal wrist camera hit 27/36 and the goal right camera 9/35.

The fusion fit accepted 28/36 train, 13/18 development and 23/36 final consistent pairs. The final set changes rooms and size combinations together. This drop shows limited transfer on this panel and cannot isolate memorisation. Fitting only the candidate heads produced no gain over pretrained fusion on final. Geometry-only fitting produced the strongest result, so the evidence does not support further Moondream fitting for this candidate.

## Data and fitted weights

Twelve train, six development and twelve final parents produced **120 examples, 360 distinct 640×360 JPEGs and 540 point queries**. All current views, goal alternatives and conflicts stay inside their parent split. Each split contains nut-distance, nut-size and bolt-size tasks. Bolts vary among M16, M24 and M30 across the panel, nuts among M24, M30 and M36, with an M33 washer decoy. Source and decoy positions and yaws vary. Bolt starts include lying and standing poses. The engine checked clearance and part-seat fit before reset. Matched variants share byte-identical current RGB, proprioception and physics hashes. Re-rendering three parents reproduced 18 image digests and each parent’s proprioception. Six JPEGs were also decoded from the archive.

All 1,927,237,104 Moondream parameters stayed frozen. The fitted fusion source head has six coefficients and one intercept, and used 67 candidates from 33 eligible positive cases. The seat head has four coefficients and one intercept, and used 252 candidates from 36 eligible positive cases. Feature scaling and estimator fitting used only the 12 train parents. The geometry-only heads used the same evaluation and training cases with four source and two seat coefficients. The per-arm coefficients and evaluation evidence are in [result.json](evidence/result.json).

The dataset archive is in the team volume `reality-check-flux3-pilot` under `/experiments/moondream-grounding/rc-moondream-panel-v4-310d2c443c18.tar.gz`. It contains JPEGs, observation JSON, separate labels and manifests. It has no action records. The same directory holds the raw results, both GPU logs and sample JPEGs in `rc-moondream-run-evidence-d59959e1c688.tar.gz`. Both archives were downloaded again and matched the local files byte for byte. The branch includes the [train manifest](evidence/train-manifest.json), [development manifest](evidence/dev-manifest.json), [final manifest](evidence/final-manifest.json) and [sample index](evidence/sample-index.json).

## Runtime and package status

Input code `f9b931eecc4407231d894b8780c8025e2bca1522`, method freeze `e30d019` on `learning/moondream-grounding`, owned paths `training/moondream_grounding/`. Candidate extraction came from untouched grey-kit `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`. The data came from the organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561` with MuJoCo 4.0.1.

Moondream release `9a7d4024050840e001defacec2b00727e89149e6` loaded strictly from the network-blocked sandbox’s read-only `/weights`. A separate offline checksum matched the published 3,854,538,968-byte safetensors hash. The pinned pack's v13 image used PyTorch `2.14.1+cu130` on the RTX PRO 6000 Blackwell Server Edition. The probe repeated identical point and box outputs. Its weight load took 8.3 s, first encode 12.6 s, and warm encode plus point 56 ms. The full panel run loaded in 9.5 s. First encode plus point took 13.4 s, and warm six-view inference was 332 ms p50 and 345 ms p95 on final. The six-view estimate sums measured JPEG decode, encode and point operations, excluding geometry, HTTP transport and motor execution. GPU allocation peaked at 7.74 GB and host RSS at 7.87 GB. The two GPU sandboxes took 31 and 140 seconds from create to exit for an estimated $0.17 combined, excluding CPU staging and storage.

The pinned model repository declares Apache-2.0. The exact Starmie tokenizer selected by its upstream source lives at a separate pin with no declared licence. Its file differs from the bundled tokenizer in vocabulary and preprocessing. Redistribution of that dependency has not been established. The experiment has no release export. Any future candidate would need an authoritative licence and a full offline request test under the live EngineExchange cumulative 60-second ceiling.

## Verification and next step

The [reproduction commands](README.md#reproduce) render the dataset, stage and score the frozen model and fit the two candidate heads. The full scored report reproduced byte for byte in a second 5.45 s CPU run. The panel unit test passed. `make check` against the pinned engine reported organiser scaffold `ALL PASS` and 283 unit tests with 17 skips. The scaffold test uses the explicit hold backend. The Moondream timing and grounding results come from the separate exact-image GPU experiment. Address missed sources on larger bolts first if this dataset is reused.

[Checkpoint](https://huggingface.co/vikhyatk/moondream2/tree/9a7d4024050840e001defacec2b00727e89149e6) · [Runtime tokenizer](https://huggingface.co/moondream/starmie-v1/tree/35192e10a54e36eabe0a7cc57a2c1aab371cafc5) · [GPU probe](https://modal.com/apps/vikkash27/main/ap-YUnN1QH7G69xuZOUWzPrEG) · [Full GPU panel](https://modal.com/apps/vikkash27/main/ap-jrypzqaKGZXG1jbVsQwbx3)
