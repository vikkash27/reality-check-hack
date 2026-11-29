# F demonstration collection

Task ID MOD-F-DEMO-DAGGER. Human owner Vikkash. Agent core Codex worker. Input e1648d03cbc4a7f2064ee17f354805fed6b4633a. Branch data/mod-demo-dagger. Owned paths data_pipeline/modular_coverage/modal_demos.py and this lane. Acceptance uses exact recorder replay, training.modular_imitation.records.validate_episode, LeRobot v3 reload and disjoint parent/seed/room/phrase splits.

At 01:27 GMT, bounded single-parent pilot ap-7l9koBKdPOG1Fh9yErePpo is running. Receipt path rc-data:/demos/f-demo-pilot-20261129-0126/progress.json. App ap-y3LwHAudjH21A5IgPlbDoW failed in local selection before execution due CLI NumPy absence. App ap-mV7fnqGRS3SASYPnxHZIGP failed during remote module import. Both defects are corrected. The current cloud launch moves selection into pinned image and handles Modal remote module paths.

Production will use dedicated Volume rc-modular-demos-20261129-f1. Raw replay PNGs stay ephemeral. Each successful replay archive is one immutable tar with SHA256, plus episode metadata and receipts. Every attempted scene records success, unsupported, steps, rejection, protective stop and requested/applied clamp row counts. Authoritative commands are actual post-action commanded targets in radians plus absolute gripper. Three current and three goal RGB views are aligned before the action at 20Hz.

Budget cap $125 including retries. Rate for 2CPU/4GiB recorder is $0.1266 per worker hour. Production spend and 1k ETA await measured accepted throughput and converter fps. No 1k or 3k snapshot exists yet.

Real source audit from C is verified at /private/tmp/c-expert-real-audit-v1.json. Official v3.0 revision39a058fa has59human plus31policy recordings, zero in-episode J6 jumps over pi, and arm actions equal next measured joint state. Those have achieved-state label provenance. No unconditional wrap correction is valid. Goal views and equivalence calibration must be resolved before combining with sim commanded targets.

## First accepted cloud episode, 01:30 GMT

App ap-I10kS6Lpnx9eGkrORcNqaY completed. Dedicated volume rc-modular-demos-20261129-f1 has /demos/f-demo-fullpilot-20261129-0128/progress.json and episodes/modular-38c09f457ce0ce2e39a2fb3f.receipt.json. It admitted 1/1, seed2000200, public-profile ours_tray_b16, real_cell,258steps,zero clamp rows or protective stops. Physical rollout1.485s, full recorder165.002s, controller wall178.994s. Exact replay and12recorder/records tests passed. Raw pilot TAR223621120bytes SHA256ff8004b6e0d64e436974010be81110b7a0de39ae9285062caf441e30fad76903. Measured recorder cost about$0.0058 plus controller overhead. The120s smoke failure was RGB replay time.

At01:30, capped compact pilot ap-CgMGHub4opcOzUjDnpjSyJ is active, run f-demo-cappedcompact-20261129-0129b. Function handles are saved in calls.json. The preceding0129 launch failed its image build because pip installation followed local mounts. The replacement builds dependencies before mounts. There was no healthy duplicate. CPU threads are LP2,OMP1,OPENBLAS1. Recorders timeout1800s,retries2 with checksum-verified immutable receipt resume. Controllers run detached, commit each attempt and batches of20progress updates. A next wave must fit the worst-case retry reservation within$115, leaving$10for export/overheads.

Local exact compact source verification passed for358frames. Three libx264rgb CRF0 streams plus3goalPNGs and metadata use82039615bytes. Compaction19.197s, rematerialisation17.017s. All1074decoded RGB frames have identical pixel SHA256 to the replay images. LeRobot H264CRF18GOP20sixview export uses11MiB and took14.73s locally,24.3trajectory frames/s. LeRobot v3 preserves numeric action/state/timestamps and instruction. Earlier GOP2 readback at3timestamps across6views gavePSNR35.93–38.27dB. GOP20 readback and cloud export timing remain pending.

Projection from the single uncapped recorder assumes200productive workers and70%admission, giving roughly20minutes to1k and60minutes to3k before export. This is a planning bound from one success. A real200worker wave and accepted throughput remain unmeasured. Cost at165s per accepted recorder plus failed attempts is approximately$25for3k/70%,with export and retries additional.

Training parent banks are generated once per task/profile and consumed without raw-offset guessing. IDs and seeds must be unique before spawn. Breadth starts with51training combinations acrosspublic/eval profiles. Productive routes then receive extra parents. All20held combinations remain excluded. Eval-only collection, real-data equivalence calibration and learner-stateDAgger remain pending.

## Compact cloud verification and production preparation, 01:38 GMT

The four-parent capped pilot ap-J2RZegrVA5wgbsNS4RxlLE reached four physical successes. Three exact replay plus compact readbacks are committed so far. Seed2000500 ours_tray_b16 took263.72s total,64MiB TAR,all254frames exact; seed2160500 ours_washer_hole took330.66s,88MiB,355frames; seed160500 ours_tray_w33 took360.84s,96MiB,400frames. All three have zero clamps or stops. Fourth378frame nut replay is finishing. Child callfc-01M8JEVW122SA3PB6WXF78PT1N corresponds to the first accepted compact source.

The deployment uses explicit collect.spawn() and persists root and child IDs. It recovers existing FunctionCall handles and committed leaf receipts before spawning missing parents. Rolling admissions start64wide, pass a2archive v3 aggregate gate, then allow200live recorders. Outstanding worst-case three-attempt reservations plus completed source cost remain below$110,leaving$15for previous pilots,exports and controller. Each32accepted block is streamed to a content-addressed immutable v3 shard. The1k/3k snapshots reuse full32episode shards. Their8episode/24episode tails are separately certified. Final outputs are staged, reloaded, hashed, atomically renamed and committed withREADY.json.

Local archive-to-v3 export and official aggregation both passed. One358frame compact archive materialised and exported in26.71s to11425429bytes. Aggregation0.112s. Reload checked numeric actions,states,20Hz timestamps,instruction andall6camera tensor shapes. Every final file is SHA256certified. GOP20 sampled readback PSNR35.63–38.67dB.

At the measured264–361s productive recorder timing, ideal200worker source throughput is about33–45accepted/minute before mixed-route failures and startup. Planning ETA1k around30minutes after full200concurrency plus export tail,3k about90minutes. Production observed throughput remains pending. The earlier20/60minute estimate was optimistic for richer room renders and is superseded.

## Production launch at 01:38:45 GMT

Source 01fda19 is pushed on data/mod-demo-dagger. Deployed app rc-modular-f-demos. Durable root call fc-01M8JF8R2ZP7ADTZKRB3JP6G8P runs f-demo-production-20261129-0139. Dedicated Volume rc-modular-demos-20261129-f1 stores /demos/f-demo-production-20261129-0139/plan.json, calls.json, progress.json and immutable episode TAR/metadata/receipt leaves. Initial concurrency is 64. It expands after a two-archive official-runtime export/aggregate check, then fills 200 live slots as parents complete. Healthy and completed saved FunctionCalls are reused on recovery.

The compact smoke finished 4/4 accepted, zero clamps or stops. Mean worker 335.84 seconds, controller wall 396.19 seconds. Source cost estimate was $0.0473 plus controller overhead. Final fourth source seed140500 took388.13seconds and has archive SHA25657470522be79a107eeccf2301a8b4ed4d8f04667f764576af01e5a40e14132e2.

Frozen snapshot roots will be /snapshots/f-demo-production-20261129-0139/accepted-1000/dataset and accepted-3000/dataset. Each includes conversion.json, READY.json and train/provenance/episodes.json. Shared 32-episode shards live under /v3-shards/<content-hash>. Every source block is hash-pinned, split-certified and reloaded before publication. Actual 1k/3k counts, timestamps, output hashes and throughput will be recorded as they arrive.

## Provider limit applied at 01:50:02 GMT

Parent reduced effective recorder concurrency to100 for shared workspace capacity. Function.update_autoscaler returned min_containers0,max_containers100,scaledown_window2,buffer_containers0. Before and immediately after, provider counters were200running inputs,200runners,zero backlog. Existing productive calls are draining, with future manager requests queued behind the provider cap. Root fc-01M8JF8R2ZP7ADTZKRB3JP6G8P remains active and no workers were killed. The static source decorator and future manager admission are now100. They are committed without redeploying over the live app, because deployment resets provider overrides.

The two-archive official-runtime export completed and reloaded in177.24seconds,20.5MB. Its original handle isfc-01M8JFH12YBNHNNF1K4A0HDGCW. Aggregate handlefc-01M8JFQVDNNP47M65FF9QKZG5T was launched. Production subsequently expanded to200 before the reduced provider cap, so the gate passed. Conversion and raw source ETAs are reported separately. Local streaming encoding with one codec thread took8.43seconds for358frames, compared with14.73seconds non-streaming. No healthy producer was restarted for exporter tuning.

The59-source real proxy intake is frozen separately, with six upstream J6 correction flags preserved and zero additional corrections. A single local224frame real proxy shard passed v3 export and reload in9.88seconds. Goal views are explicitly the final raw JSON observation, and task text is an annotation-derived template. Command-target and older palm-frame equivalence remain unmatched. Separate staged real proxy rootfc-01M8JFPGG7M67M3573SEW0HNMJ uses /real-proxy/real59-39a058fa-terminal-goal-v1/. Its output is explicitly ineligible for simulation snapshots. No additional coverage collection app has been launched.

Held-out preservation uses the existing pinned truth benchmark's160rows for20held combinations in evidence/held20-eval-only.jsonl. It records5successes,88unsupported,zero clamped episodes and31278applied steps. These are imported teacher benchmark rows, with no camera demonstrations and no learned-policy performance claim. They remain outside all training exports.
