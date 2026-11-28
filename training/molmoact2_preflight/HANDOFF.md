# ML-03 MolmoAct2 handoff

**No-go for release. Completed bounded preflight, two real fits and matched development checks. All Molmo compute stopped on the integration coordinator's instruction at 22:59 London.** Vikkash is the human owner. Codex owns this CORE learning lane on `learning/molmoact2-preflight`, based on main `f9b931e`. Owned paths are `training/molmoact2_preflight/` and its private artifacts.

The phase-aware candidate initiated all three diagnostic tasks, picked up none and completed none. The previous trained prefix expert also initiated all three and completed none. On the same washer, bolt and nut starts, the prefix expert hit the 150 N force guard at steps 40, 44 and 40. The phase-aware expert instead crossed the right safety plane at steps 95, 109 and 110. It advanced farther through motion while failing the required safe pickup. The two-task development gate failed. Fresh confirmation and the eight-public-trial gate were left unconsumed. [Exact hash checks, trials and decision](evidence/development-gate.json)

## What was trained and tested

The standalone candidate consumes six current/goal images, instruction and measured joint/gripper state through MolmoAct2. It emits its own continuous joint-increment/gripper chunks and does not invoke the adaptive dispatcher. The native 577,564,448-parameter action expert was trained, while the 4.86B-parameter visual/language remainder stayed frozen. The base model has 5,442,196,208 parameters. Training used a BF16 frozen backbone and FP32 action expert with AdamW, batch one and gradient accumulation two. The flow-matching diagnostic used a fixed midpoint time. This bounded objective and the small parent population limit any transfer claim.

The first B200 fit used original aligned sixteen-step prefixes from twelve successful training parents, with three other training parents held out for a fit diagnostic. Those episodes cover bolt, washer and nut tray placements. It completed 48 optimizer updates, selected update 24 and reduced diagnostic loss from 0.39373 to 0.03421. Its first six fresh closed-loop comparisons produced 0/6 pickups and placements, with six force stops, against the adaptive policy's 3/6 placements. [Prefix fit](evidence/prefix-training.json) · [First paired terminal results](evidence/prefix-terminal.json)

The continuation used precisely six verified archived training parents from shard `54f3ee6cec9cd96811085c4025de5d8ff22b158ff64667027caa1340411abc34`, plus the fifteen prefix parents. The archival membership index is `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. Its original JPEGs, measured states and actual applied increments supplied approach, descent, close, lift, transfer, release, nut-pocket and bolt-insertion phases. No sealed validation parent was read.

The combined population was 236 windows from 21 parents. Training had 135 windows from sixteen parents, representing 2,160 target rows and 1,462 distinct parent/action-row pairs. The grouped diagnostic had 101 windows from five parents, representing 1,616 target rows and 1,110 distinct pairs. Sibling frames and overlapping future chunks stayed within their parent split. The continuation completed 192 optimizer updates and selected update 132. Diagnostic loss improved from 0.48942 to 0.10003, then regressed to 0.13201 at the last update. [Exact consumed membership](evidence/phase-data.json) · [Phase-aware fit](evidence/phase-training.json)

## Runtime and checkpoints

The public base snapshot is `allenai/MolmoAct2@e432d85f6e039edca44afb93c262f3084ab72a9c`. All five weight-shard LFS hashes were checked during private staging. The bundled tokenizer SHA is `d5395aefc9b1b7f0385d8c86a2f1775e5af81bdfbf9f2d97827ea37921d9f862`. The exact v13 image was `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`, using PyTorch 2.14.1+cu130 and transformers 5.22.2, with network disabled and local model paths. [Base inventory](evidence/base-inventory.json)

The initial RTX PRO 6000 probe loaded in 22.13 s, used 16.94 s for cold six-view inference and 0.299–0.309 s when warm. It produced finite four-by-seven outputs within the event bounds, repeated them exactly with fixed noise, and responded slightly to a goal-camera permutation. The native API has one image list and no dedicated goal-photo field. The probe labels the camera roles in language, so pixel sensitivity does not establish correct goal interpretation. Three real output-projection updates changed 24,608 pretrained parameters and reduced the sample loss from 0.4691 to 0.4122. That small probe artifact was lost to a deprecated filesystem retrieval call. The subsequent full trained experts below are retained. [Probe evidence](evidence/base-probe.json)

The first actual trained sixteen-step expert loaded in 18.42 s on the judged RTX. Untimed warm-up calls took 16.41 s cold and 0.258–0.276 s warm. It made terminal calls in roughly 0.28–0.31 s before the force stops. The later matched development comparison executed eight actions from each sixteen-action prediction and measured complete native policy-call time, including JPEG decoding. Both arms remained under the cumulative 60 s local gate. HTTP transport was not measured. The six-case comparison used the pinned adaptive code `c11228afb56e525935cc41873a57bb8172a947c1` and calibration `3aa6a607cc642162ffb4c6c0946070bb4abf1fed`. No official submission was made.

Actual trained experts are private in volume `reality-check-vla-candidates`.

- Prefix expert at `runs/molmoact2-fit-5d8618e9949a/action-expert.safetensors`, 2,310,319,184 bytes, SHA `2f10d5cb0bd90609cefdc69d528a3e066da420251dbab5e3b593b2a9d3a93209`.
- Phase-aware expert at `runs/molmoact2-fit-0278c88497c9/action-expert.safetensors`, 2,310,319,192 bytes, SHA `1f0a670a0685fbc79a5028cc99d2bb7489507d5f573fcd957d1f598a973bc378`.

One local CLI readback of the second file had SHA `43e89a11…` and is explicitly renamed `INVALID-READBACK`. An independent offline CPU mount read the correct `1f0a670a…` bytes and metadata for update 132. The actual RTX gate independently verified that exact full hash before loading, along with the prefix expert's hash. The unqualified local copy must not be used. The final local replacement attempt was cancelled with the stop order. [SHA qualification](evidence/development-gate.json)

## Compute receipts and limitations

Both requested B200 jobs received B200, with assignment delays of 3.04 s and 6.10 s. The first worker took 65.18 s in total, with 31.05 s fitting and a 27.44 GB GPU peak. The phase-aware worker took 194.60 s, with 115.29 s fitting, approximately 3.59 examples/s and a 115.21 GB peak including cached context. H200 was configured as the fallback after a 120 s B200 queue and was not needed. At the recorded $6.25/B200-hour plus eight sandbox CPUs and 64 GiB host memory, these two completed worker durations imply about $0.64 of compute. This estimate excludes staging, storage, runtime tests and startup outside the worker timer. [All preserved job IDs](evidence/job-ledger.json)

The final exact RTX development gate was app `ap-V1VDgWjx8qN9MHiLOVuhmb`, sandbox `sb-unGBBwQ8nT2W1SUNbCu7sa`. Its compact stdout, checkpoint checks and complete three-case outcome are retained. Full per-step command journals and failure frames were written inside the sandbox but directory retrieval failed. The per-file recovery code was corrected, and the queued evidence rerun was stopped by the coordinator before further compute. Earliest observed failures are therefore the force and safety-plane events above, with zero verified pickup. A body-contact diagnosis beyond those observations is unverified.

The base model card on main has no licence identifier. Model author Haoquan Fang explicitly declares Apache-2.0 as the intended model licence in open PR #2, commit `36bd586b81c52bed6e37cf9786a071945bf044c6`. Only README differs from the tested base, and the weights, tokenizer and code inventories match. The source repository is Apache-2.0 at `6070080a20321b4f498ab30f28e1d09ac465edb7`. The open PR status remains part of release review. Assets stayed private. [Licence evidence](evidence/licence-audit.json)

`make check` passed the organiser scaffold with `ALL PASS` and 283 tests, nine skips. These checks establish scaffold integrity. Actual pretrained inference, updates and negative placement trials are the separate GPU evidence above. Python compilation and lint checks passed for this lane. No replacement release, public weight upload or merge was performed.

## Decision log

```mermaid
flowchart TD
    A[Pin and stage public model] --> B[Offline RTX inference and real update]
    B --> C[B200 fit of original successful prefixes]
    C --> D[Zero pickups and force stops]
    D --> E[B200 continuation on original phase windows]
    E --> F[Exact checkpoint hash verification]
    F --> G[Matched old and phase-aware development trials]
    G --> H[Zero pickups and safety-plane stops]
    H --> I[No-go and stop Molmo compute]
```

The user asked for deliberate parallel compute within available credits. This lane used named independent jobs and immutable paths, while keeping the official release outside its writable scope. The next requested release direction is the separate randomly initialized direct policy. This lane is closed for compute and leaves the current scored release as its comparison record.
