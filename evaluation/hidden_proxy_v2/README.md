# DEX-16 diagnostic A scorecard

Run 88 and incumbent grey-kit each completed **0 of 20 cases across 16 independent layouts**. Each policy requested zero arm increments for every one of its 24,000 control steps. All 20 matched pairs had identical applied command streams and terminal physics states. Retain the existing release ranking. A is now development evidence. Confirmation B has received zero policy calls.

| Family | Independent parents | Cases per arm | Run 88 strict | Incumbent strict | Mean stock score, Run 88 / incumbent | Paired score difference | Arm holds, Run 88 / incumbent |
|---|---:|---:|---:|---:|---:|---:|---:|
| Size-selected bolt to tray with decoys | 4 | 4 | 0/4 | 0/4 | 0 / 0 | 0 | 4 / 4 |
| Ordered M24 bolt and nut to fixture | 4 | 4 | 0/4 | 0/4 | 0 / 0 | 0 | 4 / 4 |
| Larger bolt to the pictured destination | 4 | 8 | 0/8 | 0/8 | 0 / 0 | 0 | 8 / 8 |
| Pre-seated nut plus bolt to tray | 4 | 4 | 0/4 | 0/4 | 7.5 / 7.5 | 0 | 4 / 4 |

Each arm scored 1.875 when weighting the four families equally, or 1.5 when weighting each case equally. All four families tie for lowest completion. Size, order and goal reassignment tie for lowest stock score. The fourth family’s 7.5 points came entirely from the nut already seated at reset. It stayed seated on every step. Neither policy newly placed a part.

Per arm there were zero protective stops, object contacts, wrong seats, wrong-part placements, decoys displaced more than 10 mm, and order violations. Those counts reflect a stationary arm. They provide little evidence about safety or decoy avoidance during movement. Stock and strict completion agreed throughout. Each original case appears in the denominator even when neither policy attempted a grasp. [Case-level terminal evidence](evidence/episodes.jsonl) · [Full family metrics](evidence/families.json)

## What the holds establish

On a separate native first-call probe, both frozen policies reported `unrecognised_instruction` on all 20 A cases. The reported grounding detail varied. Run 88 returned an unresolved bolt on six cases, an unobserved fixture on three, an unsupported size or destination on two, and an unresolved nut on one. Grey-kit returned an unresolved bolt on six, an unsupported size or destination on five, and an unresolved nut on one. The other eight cases per arm had no additional grounding reason. This locates a failure before manipulation. These runs cannot rank the participants’ grasp, recovery or insertion skills once a movement is selected. [Run 88 first-call diagnostics](evidence/first-call-run88.json) · [Incumbent first-call diagnostics](evidence/first-call-incumbent.json)

For each family, the observed paired difference in completion was zero percentage points. All 256 four-parent bootstrap resamples gave a score difference of zero. With zero successful parents out of four, the exact two-sided 95% binomial interval is **0–60.2%** for each arm under an exchangeable-parent model. Goal reassignment requires both destination siblings to pass for a parent success. Each room contributes a single authored parent per family. Zero differences on these starts cannot establish equivalence on new tasks.

Run 88 provides a historical negative reference. Its four official hidden task scores were zero. On the earlier authored grey-kit bank it completed one of 13 cases over 11 parents. The new panel also exposes a failure, but one historical run cannot calibrate an official hidden completion probability. A panel on which Run 88 scored highly would warrant a content-validity review. A's identical holds also limit its ability to distinguish these two controllers. [Official submission record](../evidence/run88-handoff/official-run-88.json) · [Earlier kit results](../evidence/run88-handoff/sealed-kit-summary.json)

## Cases, labels and runtime

Protocol commit `4ea7a02` froze both participants, the endpoints and the complete A/B manifest commitments before any policy outcome. The 16 A parents and 16 B parents have independent seeds, opaque IDs and seven-decimal spawn coordinates. Neither split derives from a training scene. Each covers office, workshop, industrial bay and real cell. All 32 have distinct native reset physics hashes. Exact private manifests remain outside Git with owner-only permissions. Only A was mounted in the evaluation sandboxes. B received a local reset-only fingerprint check with no policy or control steps. The private host folder uses the evaluator’s OS account. The overlap check found zero matches across 2,046 reachable text blobs, 66 unpublished files in 65 accessible worktrees and 4,958 local metadata files. It checked the earlier 32-bank seed declaration without opening that bank. Unpublished files from 37 missing checkouts and external records without reset hashes could not be compared. [Protocol](PROTOCOL.md) · [Split commitments](commitments.json) · [Leakage audit and coverage limits](evidence/overlap.json)

The independent source and weights inventory gate passed for Run 88 `0e709387`, incumbent `7dc723c` rebuilt and verified by `80e0646`, and the five-file HF snapshot `ab823f4`. Each sandbox used the pinned v13 AMD64 base, locked stock engine dependencies, pack `60b22ac`, MuJoCo 4.0.1, OpenCV 4.13.0, OSMesa CPU rendering and enforced protective stops. Each fresh interpreter loaded the manifest entry point. The runner called it directly on the encoded instruction, current views, goal views, measured proprioception, step and opaque episode ID. The separate 40 native first-call comparisons produced identical chunks with and without schema version and an anonymous task ID. HTTP, deployment and real hardware were outside this test. The single-task ACT policy had no matching multi-task entry point for this panel. [Verified pins](pins.json) · [Launch records](evidence/launches.json)

All 20 pairs matched on reset physics, proprioception and six JPEG digests. On each of the four goal-reassignment parents, the two cases matched on physics, proprioception, instruction and all three current JPEGs while the goal images changed. Every terminal record binds the requested response stream, post-limit applied stream, literal terminal command digest and terminal state. The scorer accepted ideal poses and rejected a wrong destination and a decoy placed in the tray on every case. On the ordered cases it also rejected reversed goal history. The checks establish rigid-body placement and order semantics. They do not measure screw engagement, applied torque or recovery after a forced slip. The partial-progress task tests preservation of the seated part while doing the remaining work. The seated nut alone earns partial stock credit. [Scorer and terminal checks](worker.py)

The first ten sandbox evaluations reached terminal normally. Modal clipped the thumbnail payload at its log-line limit. Their complete terminal measurements were recovered and compared with the ten retries using smaller thumbnails. All deterministic fields matched. The finished panel contains 40 unique arm-case evaluations and 50 total sandbox executions. Five full records were recovered directly from server logs when the local launch process disappeared. Every second-batch record was matched against the server log. [First-attempt terminals](evidence/initial-attempts.jsonl) · [All sandbox attempts](evidence/sandboxes.jsonl)

Modal metered 4,360.28 CPU core-seconds, 8,720.56 GiB-seconds and zero GPU time across all 50 attempts. Compute cost at the reported rates was approximately **$0.23**. Each sandbox requested two cores and 4 GiB. Peak policy RSS was unmeasured. Policy load took 0.076–0.153 seconds for Run 88 and 0.082–0.179 seconds for the incumbent. Native cumulative act time per rollout was 0.004–0.139 seconds and 0.005–0.270 seconds respectively. [Per-sandbox meters](evidence/usage.json)

## Visual review and reproduction

The office contact sheet shows each initial left camera view, requested goal and incumbent terminal. The paired goal rows show the same M24 bolt first requested in the tray and then in its bore. Rerun contains both arms’ captured office endpoints at step 0 and their true terminal step, plus static goal frames. The source images are thumbnails. Full-resolution reset JPEG digests remain in the case evidence. [Office contact sheet](evidence/office-endpoints.jpg) · [Captured office frames](evidence/office)

From the repository root, verify the committed results without access to private manifests or weights. Rerun 0.26.2 is only needed to build the optional endpoint recording.

```sh
d=evaluation/hidden_proxy_v2
python3 -Bm unittest discover -s "$d" -v
python3 -B "$d/score.py" "$d/evidence/episodes.jsonl"
python3 "$d/visuals.py" rrd "$d/evidence/office" "$d/evidence/office-endpoints.rrd" "$d/evidence/episodes.jsonl"
rerun rrd verify "$d/evidence/office-endpoints.rrd"
```

## Handoff

DEX-16, core evaluation, Codex, human owner Teammate 4 with Vikkash coordinating integration. Input `75ad4f5`, branch `eval/dex16-hidden-proxy-v2`, owned directory `evaluation/hidden_proxy_v2`. The diagnostic scorecard, overlap check, scorer controls, three scoped tests and existing scaffold checks passed. Final scaffold run used the participant Python environment with compatible OpenCV, 291 tests and 17 skipped. Host Homebrew OpenCV initially failed to load its x265 dependency. No repository dependencies changed. Both participants were frozen for this experiment. Use A for development and keep B for a separately frozen candidate.
