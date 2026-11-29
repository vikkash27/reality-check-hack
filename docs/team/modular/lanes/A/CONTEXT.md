# A — MOD-LABEL

Task MOD-LABEL; input a5d812c247e9dd159aba339d7578d69693b02e86; branch data/mod-label-wave.
Owned paths: this lane file, rc-modal/rc_modal.py CPU orchestration, data_pipeline/modular_perception and focused validation.
Expected artifact: corrected 25-scene pilot followed by bounded 497-shard labelled render wave on rc-data, plus eligible snapshot inputs for B.
Acceptance: exact hash verification, six images per parent, unique parents, office only validation and non-office training, >=10k valid image allowlist including validation.

Status: inspecting corrected sources and available CPU execution environment. No new cloud app submitted. Old label-pilot-20261129b and all earlier outputs excluded.
Budget: additional Modal ceiling $90 including retries and CPU/RAM/storage. No GPU training authorised for this lane.

## Corrected pilot submitted — 00:55 UTC
Run `labels-corrected-pilot-20261129c`, one 25-seed shard, rc-data; log `/private/tmp/mod-label-pilot-c.log`. Detached remote coordinator survives local client exit. Source uses original organiser engine from `/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/.local/contestant-pack`, marker pinned 60b22acaa2deda6b93b18d8af04e178f62a7c561.
Local admission regression tests: 3 PASS; old-run paths, duplicate parents and missing validation rejected. Corrected renderer retains non-office train split; office maps to val. Production not yet approved.

## B interface agreement
Accepted B's `modular-production-approval-v1` schema. Production will publish `/data/frames/RUN/production_approval.json` only after pilot passes and >=10k fully hash-verified production images include both train and val. It will include status APPROVED, production_run_id, run_root, label_writer_sha256, participant_revision and exact completed shard paths/manifest hashes. Whole-shard overshoot preserves parents. `eligible-10k.json` is immutable at threshold; `progress.json` advances; no output from any earlier run is admitted. B should independently reverify before snapshot copying.

Pilot c app `ap-lS5oG9l34gJbvcFbRQmihG` failed during remote module import before rendering: local source pack preflight incorrectly ran in the container. Corrected preflight to `modal.is_local()`; retry uses fresh run `labels-corrected-pilot-20261129d`. No pilot c images admitted.
Pilot d app: `ap-zkpbh4gsFNuhSDgFHTNgdM`. Remote coordinator and shard mounted and running, no geometry result yet. Full-wave worst-case CPU/RAM timeout reservation is $15.73; coordinator < $0.05; additional $25 reserved for storage/startup/validation, total < $41 plus pilot/retry. Using official rates B checked: CPU $0.0000131/core/s, RAM $0.00000222/GiB/s, Volume $0.09/GiB/month. No automatic retries. Storage budget assumes 24-hour retention and will be updated from measured pilot bytes; no indefinite storage expense claim.

## Offline verification
`/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python -m unittest training.modular_perception.test_labels data_pipeline.modular_perception.test_eligibility`: 7 PASS. Python compile of CPU orchestrator and admission module: PASS.
Runtime safeguards: two CPU and 4 GiB RAM per render worker; 900s hard timeout, retries=0, scaledown=2s, max_containers=500; remote coordinator one CPU/2 GiB/2400s. Actual concurrent service capacity is not assumed; observe scheduling during wave. 71 tasks ×7 shards ×25 seeds=12,425 unique parents and74,550 current+goal camera images. No new model training.

## Corrected pilot PASS — 00:58 UTC
App `ap-zkpbh4gsFNuhSDgFHTNgdM` completed:25 parents,150 images,108 train and42 val. Office7 parents exclusively val; workshop10,real_cell5,industrial_bay3 all train.754 shard file hashes verified both cloud and downloaded local.20 overlay frames visually inspected: fixture masks, part overlays and landmark projection align across current/goal and all three cameras. Maximum reprojection error5.68e-14px. Render52.07s on2 CPUs. Validation evidence `evidence/pilot-validation.json` and `evidence/pilot-progress.json`.
Label writer SHA256 `88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a`; organiser engine source hash `3d0ceb2d7066a440cd552aa0897c9b84b25a1fa9472e963eb194f394b2640631`.

Production submission now:run `labels-corrected-wave-20261129a`;497 shards/12,425 parents/74,550 images,seed_base100000,25 seeds/shard,7 shards per71 tasks. Sole allowed production root `/data/frames/labels-corrected-wave-20261129a`. Pilot d is certification evidence only and is excluded from production training.

## Detached production RUNNING — 00:58:17 UTC
Active app `ap-AnAGh7Q3pLG8Z2ItIQDxIc` ([Modal](https://modal.com/apps/vikkash27/main/ap-AnAGh7Q3pLG8Z2ItIQDxIc)); source64a1a47,local client session11829. Remote coordinator owns497 calls; source is detached and no local process is required for workers to survive.
Shard layout: `/data/frames/labels-corrected-wave-20261129a/eval/TASK/SEED0:07d/`; task order from `configs/modular_coverage/packs/coverage/tasks.txt`; seed0=100000+10000*task_index+25*shard_index. Immutable source allowlist for B will be `/data/frames/labels-corrected-wave-20261129a/production_approval.json`; currently pending >=10k successful images including validation. Progress `/data/frames/labels-corrected-wave-20261129a/progress.json`; immutable threshold evidence `eligible-10k.json`; final `final.json`.
Monitor: `tail -20 /private/tmp/mod-label-wave-a.log`; `modal volume get rc-data /frames/labels-corrected-wave-20261129a/progress.json /private/tmp/mod-label-wave-progress.json --force`; `modal app list --json`.
Pilot disk84,220,751bytes implies38.98 GiB production,~$0.117 for24h storage. Measured render cost projection497*52.07/3600*$0.1266≈$0.91 before startup/verification; hard render timeout reservation$15.73,coordination<$0.05,plus$25 storage/startup/validation reserve. Additional $90 ceiling retained. Pilot/retry costs not separately invoiced; metered workspace billing is shared/lagged,so report estimates rather than claiming exact spend.
ETA from measured52s/shard:~2–5min if >=200 workers become available; capacity unverified,hard worker timeout15min and coordinator40min. Failure monitoring active; retries0.
Observed service state00:58:35 UTC:160 active tasks; app ephemeral(detached). Requested max500 is a cap, not a promise of concurrent capacity. Milestone branch successfully pushed to origin at115e978. Production approval remains pending hash-verified >=10k including val.
