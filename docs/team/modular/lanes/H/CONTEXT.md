# H — Trained release verification

Task MOD-H, owner Vikkash. Input `1fd235abddd872ddf106e026472cf4dc8347c3a1` on `runtime/modular-integration`. Worktree branch `runtime/mod-trained-verification`. Owned paths are `tools/modular_release/` and this lane. The acceptance artifact is a verification directory tied to the exact source commit, snapshot files and published runtime digest.

## Runtime-only pilot

B’s `b-pose-pilotf-onnx` export from `rc-data:/exports/perception/b-pose-pilotf-onnx/` ran in the cached organiser v13 Linux ARM64 image with networking disabled, read-only source and weights, and writable scratch. ONNX Runtime 1.32.0 returned finite FP32 `[1,47,8400]` outputs on all six organiser public sample JPEGs, including current and goal views (75–88 ms per image). This was a CPU probe of a single smoke-only export. It gives no closed-loop or production pose result. [Runtime receipt](pilot-arm64.json).

No paid jobs were launched. Gross H reservation for this check was $0. The H ceiling is $25 including earlier H spend, with the team ceiling reviewed by the integration owner before any paid run.

## Run when B, C and E deliver

- B provides passing production segmentation and pose export receipts for immutable ONNX files trained on the certified production tranche. Stage the full C weights tree, including `modular_perception.json` and every calibration file C uses, with an independently recorded JSON mapping of snapshot-relative paths to SHA-256. Keep download caches outside the local tree.
- C provides a separate, clean Git checkout of the release commit and its source receipt with `participant_sha256`. Keep the stock self-test and its six sample JPEGs in the source export. The instrumented probe also mounts the current pack’s six public sample JPEGs. Use organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`.
- E provides the matched observation-only result directory containing `summary.json` and `episodes.jsonl`. Use the held-out 20 combinations on seeds 900000–900007. Compare to the prior entrant on matching resets before the lead uses an hourly slot.

Set `PACK`, `WEIGHTS`, `WEIGHT_HASHES`, `POSE_EXPORT`, `SEGMENT_EXPORT`, `ENTRANT`, `GIT_SHA`, `C_RECEIPT` and `OUT` to the pack, artifact and evidence paths or pin. On the Linux amd64 GPU host with the v13 platform image cached, run this from the integration checkout.

```bash
python3 tools/modular_release/gate.py verify \
  --pack "$PACK" --weights "$WEIGHTS" --weights-hashes "$WEIGHT_HASHES" \
  --pose-export "$POSE_EXPORT" --segment-export "$SEGMENT_EXPORT" \
  --repo "$ENTRANT" --commit "$GIT_SHA" --source-receipt "$C_RECEIPT" \
  --platform linux/amd64 --gpus all --out "$OUT/verify"
```

The verifier archives the Git commit, compares every file to C’s receipt, runs organiser packaging checks, and checks the complete weight map and B’s model hashes. It runs both ONNX files on each of six sample JPEGs and records the entrant’s real ONNX calls during `act()`. The official loader selfcheck and `python -I /submission/scripts/selftest.py --weights /weights` both run in the pinned offline image. The latter must end with `ALL PASS`. Read `forward.log`, `selfcheck.log` and `selftest.log` in the evidence directory.

With the public engine running and the pack’s practice environment synced, repeat the command using `practice` and a fresh evidence directory. Add `--held-out "$E_RESULTS"` to verify E’s 160 cases and positive completion against the same source and weights. The official runner tests both public tasks on seeds 0–3 with judged settings and a 60-second cumulative request budget. It must complete at least 6/8. Keep the public JSON and resource log. For a release already authorised for publication, add `--model "$HF_MODEL" --revision "$HF_SHA"` so the runner independently downloads the exact public snapshot and the verifier compares its bytes. The commands perform verification and practice only.

Run locally where possible. For any authorised paid verification, add the worst-case job runtime at the host rate, storage and transfer to existing H costs and pass the total with `--price-estimate-usd`. The verifier refuses values above $25. Hardware timing from a different GPU remains specific to that host.

## Handoff status

Runtime-only pilot verified. A scratch fixture also verified the ORT tracing, stock loader selfcheck and stock self-test plumbing with the pilot weights. The trained candidate’s loader and public practice remain pending B’s production ONNX pair, C’s committed trained entrant and E’s matched evidence. Official Linux amd64 GPU latency and memory are pending. The release owner retains publication and submission authority. The baseline scaffold self-test reached `ALL PASS`; the repository-wide host suite had existing environment failures. The isolated v13 fixture and pilot checks are the evidence for this verifier.
