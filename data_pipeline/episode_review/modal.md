# Private Modal episode review

The data owner uses the existing `vikkash27` workspace, environment `main`, volume `reality-check-flux3-pilot`. Each one-shot worker has three CPU cores, 6 GiB memory, a 15-minute timeout and blocked outbound networking. The launcher verifies the authenticated workspace and requires the existing volume. It launches no deployment or schedule. Only producer and reviewed-journal inputs belong here.

## Record, import and review

Run from the team repository with the configured Modal Python. Use the expanded-native producer checkout and the supplied practice pack. The mixed producer restricts seeds to its training reservation and checks the seed against the evaluation bank.

```sh
py="$HOME/.local/pipx/venvs/modal/bin/python"
producer="$HOME/.codex/worktrees/ba85/reality-check-hack"
engine="$HOME/.t3/projects/reality-check-hack/.local/contestant-pack/engine"
"$py" -m data_pipeline.episode_review.modal_worker record \
  --producer-root "$producer" --engine-dir "$engine" --seed 21860403
```

The recorder snapshots its Python dependencies, the seed exclusion list and the practice engine. Its output includes the assembled capture key, exact staging digest, engine revision, producer revision, immutable source manifest identity and volume path. MuJoCo, the producer's replay checks and task score determine admissions. The producer saves the request, applied commands, observed states, safety and outcome. Its accepted branches have the native wrist, left and right JPEGs and same-reset goals. It skips RGB on force-limit rejections. That missing failure video stays unknown.

Monitor the existing producer's per-shard `*.ready.json` files after collection. A completed expanded-native receipt contains the content-addressed archive path, SHA-256, source revision and capture summary. Import its `path` field to process existing mixed, nut or ordered assembly recordings. The importer verifies the immutable receipt, archive and manifest, requires a training shard, extracts regular files beneath the producer's data directory and leaves the original untouched. A release archive containing only training windows lacks the episode journals required here.

```sh
"$py" -m data_pipeline.episode_review.modal_worker import \
  --producer-receipt datasets/expanded-native/v1/receipts/97857913c27989a04ef39ec4617aceabc274a80ee7f5125f398c418bd1a6d172.json

"$py" -m data_pipeline.episode_review.modal_worker review --capture-key \
  063509da188be56cce0ff48266519653f66210c1835bb04114fba2e98bf15c15 \
  780f4a7a5ed173ca00871ae77ad3d04ce291468ace99bf8efcb762e77db44bfc
```

New captures return a different key when the engine, producer code or worker changes. Use the key returned by each run to review its recorded bytes. Multiple keys build a union for learning under the same review store. Retrying a completed request reuses its published pointer. Concurrent requests may perform duplicate work in isolated directories. The first complete receipt wins and all callers read it back. The capture and review pointers live under `datasets/episode-review/v1/{captures,reviews}/` and refer to complete job directories on the same volume.

Give the learning owner `learner.volume_path` from the returned JSON. It contains the checksummed transfer-fit imitation dataset in `manifest.json` and the withheld recovery/manual queue in `recovery-review.json`. Training consumes this path alongside the existing independent validation bank. Each batch reports its gate reasons, family/stage counts, portable manifest/feedback paths and exact source-bound JSON round trip. Both repeated intake and learner materialisation must reproduce their original result before publication. The separate Encord integration governs any team-approved annotation or media transfer.

## Pilot evidence

Task DATA-EPISODE-REVIEW, simulation/data owner, input `f9b931eecc4407231d894b8780c8025e2bca1522`. The Modal worker and this handoff are the owned paths. The input and review pointers refer to private team practice data. Native physics used MuJoCo 4.0.1 and participant pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`.

The fresh mixed parent 21860403 produced three placements (M24 bolt to bore, M33 washer to bore and tray), 92 replay-matched windows and one rejected M24 nut-pocket attempt. The nut reached the substep force, momentum or power limit at 324 steps. The bolt completed in 452 steps and the washer tray branch in 521. Source capture key `063509da188be56cce0ff48266519653f66210c1835bb04114fba2e98bf15c15`. The pre-existing ordered-assembly capture contributed 2 successes and 58 windows from its immutable producer receipt above. The first ordered-assembly private review round trip matched 2/2 and yielded the same receipt on retry.

The complete combined Modal review admitted 5 of 6 distinct episode/action pairs for 150 imitation windows. The M24 nut lower-phase failure went to the recovery queue. Source-bound round trips matched 4/4 mixed and 2/2 ordered. Repeated admission and repeated learner export were identical. A separate Modal volume download verified both manifest and recovery-queue hashes.

| Artifact | Volume-relative path or SHA-256 |
|---|---|
| Combined batch receipt | `datasets/episode-review/v1/reviews/aa94fa6e7ea668ea258b5a547e122ec392dc81a5bc8324c6e6c222f4a82fc6ac.json` |
| Reviewed learner dataset | `datasets/episode-review/v1/attempts/203d3bfd1e2f4815bf209ce997e60f1a/learner/8b9294f292130684585fd4558591711c17d766e38ce24507934e65ece1f2b611` |
| Learner manifest SHA-256 | `d77c115a3d08c0f8b68a60cfc75bedc89d43733fe932a108be10187f54fd4330` |
| Recovery queue SHA-256 | `d478110ca677542aaeee1c4459e56bf6e66059483b45edbb868b474d58fb851d` |

For a new failure that lacks recorded pixels, the data owner can produce independently verified replay media on the originating native runtime. The worker replays each original command, compares every measured state, applied action, simulator hash and terminal result, then encodes a private six-view video with source timestamps. The original journal remains immutable. Reused pixels between captured samples are disclosed in the video mapping.

```sh
"$py" -m data_pipeline.episode_review.modal_worker failure-media \
  --manifest datasets/episode-review/v1/attempts/203d3bfd1e2f4815bf209ce997e60f1a/review/batches/da619295ff98100619034ec136b3a41e5d22d9eafc9ee9c96654b6d70dc34438/manifest.json \
  --episode 62222f9245499a42b20a9e3b7bd3dd086788780dcc7fac7026e3e5ffa63d93a5 \
  --producer-root "$producer" --producer-revision e4a069dd85738a13c079e9c6e89987b94f38ed1e \
  --engine-dir "$engine"
```

The Linux replay of the M24 nut matched 324/324 measured states, applied action rows and post-step hashes, plus the terminal result and safety peaks. Its native post-step witnesses recorded first nut/finger contact at step 126, bilateral contact at 127 and a 25.997 mm bilateral lift at 158. TCP force reached 151.310 N while lowering, exceeding the 150 N data gate. The engine's protective-stop flag remained false. The learner keeps this trajectory in the critic/recovery queue.

The original collection used a live producer working tree. Its mixed.py checksum differed from the pinned replay commit, and the replay attestation records both replay source hashes. The full per-step equivalence checks above passed on the Linux runtime. New recording jobs also preserve the allowlisted producer source beside the capture as `producer-source/`.

The private replay receipt is `datasets/episode-review/v1/media/378333f38a5fb76bceb93a069269447b2f5a0113e47caef5db5151d00b1fe268.json`. It references a 16.2-second MP4 with 42 synchronised camera samples, 324 held output frames and SHA-256 `73088f3ed0e7b3883a2b6714373808b0212eb5f11d28be7743115489cce21855`. A private local readback matched the MP4, metadata, review-manifest and replay-attestation checksums. An independent FFmpeg binary decoded all 324 frames. The local readback and review inventory are in `.local/encord-intake/modal-failure-21860403/`. Compact learner and capture receipts are in `.local/episode-review/modal-pilot/`.

## Bespoke learner release on private Modal

The reviewed union from 270 distinct episode/action pairs is available unpacked on `reality-check-flux3-pilot` in `main`. Its 95 admitted episodes supply 2,638 imitation windows after removing 153 duplicate samples. Families contribute 773 washer-bore, 604 washer-tray, 573 nut-pocket, 294 bolt-bore, 293 washer-on-bolt and 101 upright bolt-tray windows. The private recovery queue contains 147 critic/recovery entries, of which 146 qualify for training, and 20 manual-review entries. Eight held-out entries are excluded.

The release root is `datasets/episode-review/v1/learner-releases/9aead42938359f1b9874716e32badd36a9d258ecf865dd9ccc6fd6196a2070a1`. All 2,640 files, totalling 614,821,047 bytes, matched their expected SHA-256 after commit and volume reload. A second independent API read matched the manifest SHA-256 `1f05ed6f6099fd06bf8c423f3a1b0bc667761e0d48dd7096162cb6cc1c6f71c3` and recovery queue SHA-256 `f8e111a661d5c57b0046604fe9c1ec745d9c6b3c2b45bd87fce16980dc3a2976`. The verification receipt is `datasets/episode-review/v1/learner-receipts/4b0e5e7b8e4da0004c2204174407f91509f28cd39107bd714a19541e7b71790e.json`.

The review audit index is `datasets/episode-review/v1/learner-audits/9aead42938359f1b9874716e32badd36a9d258ecf865dd9ccc6fd6196a2070a1/17b361466225352f2b90710c24501ad2c7c6c00433733403194ef2ef053d87f2/index.json`. The index resolves each of three review batches to its canonical manifest, selected feedback and receipt with relative paths and SHA-256. All 16 files passed independent volume readback. Held-out rows carry identifiers and gate metadata only. Queue entries preserve their original evidence locations. Raw local journals outside the five remotely filmed successes and the separately re-rendered failure still require their producer source to replay.

For future releases, materialise the reviewed dataset locally, then run the two one-shot publishers from the repository root.

```sh
python -m data_pipeline.episode_review.learner --store .local/bespoke-review-v1 \
  --out .local/bespoke-training-inputs > .local/bespoke-training-inputs/latest.json
"$py" -m data_pipeline.episode_review.modal_worker publish-learner \
  --receipt .local/bespoke-training-inputs/latest.json
"$py" -m data_pipeline.episode_review.modal_worker publish-audit \
  --store .local/bespoke-review-v1 --receipt .local/bespoke-training-inputs/latest.json
```

The frozen-source retry of the six-episode Modal pilot returned the same job key and function call ID on consecutive CLI invocations; the repeat reported a cache hit. Both receipts are under `.local/episode-review/modal-pilot/frozen-{first,retry}.json`. The larger release and audit proofs are `.local/episode-review/modal-pilot/bespoke-{published,audit}.json`.
