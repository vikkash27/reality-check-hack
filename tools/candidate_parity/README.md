# DEX-7 · Grey-kit participant parity

The current grey-kit adapter applied to handoff `fe71544` reproduces all 48 files of `7dc723c`. On eight repeated public starts in the offline AMD64 v13 practice image, the rebuilt participant reproduced every original action stream, final engine-state hash, state-chain digest, score and outcome.

## Where the four-layout discrepancy came from

The default combined exporter takes the pinned Kazy source at `4437ceb`, adds the washer, hybrid, fixture, fastener-goal and bolt-transport components, and writes the entry point `combined.policy:CombinedPolicy`. Running it from the assigned checkout `75ad4f5` and the observed remote main `f9b931e` produced the same 38 files as the historical participant `5f6c0f1`. The prior investigation at `b7b4966` ran the exporter from integration source `81ca49d`. Its preserved export also matches those 38 files, and its published Python-file hashes agree.

| Participant revision | Changes carried into the next revision |
|---|---|
| `0e70938` | Adds wrist camera registration and uses it in tray localisation. |
| `fe71544` | Adds clipped tray and fixture fallbacks, changes fixture bolt handling, and makes transfer dispatch the manifest entry point. Public fastener requests delegate to the combined controller inside this package. |
| `7dc723c` | Adds `kit_choice.py` and changes fastener grounding and policy code for grey nut selection and clipped-scene registration. The team source for this adapter is `d7969d8`. |

Across the default and grey-kit exports, 32 files match, six differ and ten exist only in grey-kit. All six sample JPEGs, the organiser self-test and the strict offline calibration loader match byte for byte. Both paths use the five-file Kazy snapshot at `ab823f483316f619f091c7a2201249b8ef1f5127`. Calibration NPZ SHA-256 is `a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060`. [File-level differences and source revisions](evidence/components.json)

On the earlier four identical reset states and camera sets, the combined policy entered `missing` on both tray layouts. On both fixture layouts its first requested skill failed localisation. Grey-kit began approaching or observing on all four and completed one fixture placement. The comparison selected different executable revisions. Both exporters reproduced the files for their respective revisions. The mixer bookkeeping experiment in the earlier report has its own separate comparison. [Original development diagnosis](https://github.com/vikkash27/reality-check-hack/blob/b7b49662c66832930bc4b642e11c28ad57862dd6/evaluation/challengers/scale_baseline_repair/README.md)

## Reproduce the checks

Run from the repository root. The build requires the Git objects for the published handoff and grey-kit commits. A shallow checkout can fetch the corresponding `runtime/run88-handoff-export` and `runtime/grey-kit-candidate` branches. Set `WEIGHTS` to a local copy of the five-file Kazy snapshot and `OUT` to a new directory path.

```sh
python3 -Bm tools.candidate_parity.gate build "$OUT" "$WEIGHTS"
python3 -Bm tools.candidate_parity.gate verify "$OUT" "$WEIGHTS"
python3 -Bm unittest discover -s tests -p test_candidate_parity.py -v
python3 -Bm tools.candidate_parity.compare tools/candidate_parity/evidence/replay
```

The build stages the adapter over a clean Git archive, checks names and SHA-256 for every file against the incumbent, and verifies both canonical inventories against the original hashes measured inside the AMD64 sandbox. It publishes the directory only after all checks pass. The verify command also accepts an independently built participant. The default component export fails this gate with ten missing paths and six changed paths.

For another GPU replay, supply the original portal pack ZIP and the Modal Python environment with access to the team's existing reproduction archive. Set `RUN` to an unused output directory. The replay reads the five calibration files from the restricted, read-only archive mount and verifies them before the policy loads.

```sh
MODAL_PROFILE=vikkash27 python -Bm tools.candidate_parity.replay "$PACK_ZIP" "$WEIGHTS" "$RUN"
python3 -Bm tools.candidate_parity.compare "$RUN"
```

## Offline AMD64 evidence

The original sandbox ran a Git archive of the frozen participant. The new sandbox ran the export built from the handoff and adapter. Both measured submission SHA-256 `89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6` and weights inventory SHA-256 `85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77`. [New mount inventory](evidence/replay/inputs.json) · [Original sandbox and action logs](../../evaluation/evidence/run88-handoff/runtime.json)

Both used pack `60b22ac`, v13 Linux AMD64 image `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`, the installed SDK and RTX PRO 6000 Blackwell rendering. In the new sandbox the organiser self-test reported 10 passed and zero skipped. The participant ran as UID 10001, reached ready in 0.432 s and answered the unmodified practice client's HTTP requests. Network access was blocked. The engine and policy shared a sandbox. These are public practice results.

| Public task | Seeds in each run | Completed in both | Mean score in both | New cumulative HTTP act per episode |
|---|---|---:|---:|---:|
| Bolt to tray | 872410–872413 | 2/4 | 49.806 | 0.178–0.630 s |
| Bolt and nut to fixture | 872410–872413 | 3/4 | 61.357 | 0.689–1.337 s |

All eight reset physics hashes and 48 current/goal JPEG hashes matched the originals. The organiser journals cover the command at step zero through the terminal command. Their full command digests match on all eight cases. The new probe also saved each literal first chunk and its digest for subsequent comparisons. The historical summaries retained the full-stream digest and terminal hashes. The comparison binds the extracted historical terminals to the previously published journal IDs. There were zero holds, clamps or protective stops. [Replay events including first commands](evidence/replay/events.jsonl) · [Historical terminal hashes](evidence/original-terminals.json) · [First-chunk pins](evidence/first-chunks.json)

The client took 98.885 s for eight episodes. The sampled peak for all sandbox processes was 2,343,452 KiB summed RSS and 954 MiB device memory. Modal reported 84.001 metered GPU seconds and an estimated $0.091 compute charge. [Sandbox setup](evidence/replay/launch.json) · [Metering](evidence/usage.json)

## Handoff

DEX-7, core runtime, Codex. Human owner and official submission coordinator is Vikkash Sureshkumar. The diagnostic branch is `runtime/dex7-candidate-parity`, based on `75ad4f5fda481132d64b980386e895d50316e29e`. Owned paths are this directory and `tests/test_candidate_parity.py`. Implementation and verification are complete. Five scoped tests passed. The full scaffold check ran 296 tests with 16 skipped in the participant Python environment. The host's default Homebrew OpenCV failed to load its x265 dependency on the initial baseline run. Dependency changes are zero. For an incumbent comparison, build or verify with the gate above and retain the resulting identities with the evaluation record. Candidate selection and official scoring remain with the coordinator.
