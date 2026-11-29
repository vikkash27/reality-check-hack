# B — MOD-TRAIN

Task: MOD-TRAIN. Input: a5d812c247e9dd159aba339d7578d69693b02e86. Branch: learning/mod-training-launch.
Owned: training/modular_perception/, rc-modal/rc_training.py, this lane status.
Artifact: certified immutable first-valid-10k snapshot, bounded real training smokes, detached segmentation/keypoint jobs if gates pass.
Acceptance: python -m unittest discover -s training/modular_perception -p 'test_*.py'; cloud smoke must prove forward/backward on each rank and durable metrics/checkpoints. Losses are perception metrics, never harness scores.

## Current status
Pinned CPU runtime and real child-process Volume commit PASS. Corrected pilot d is explicitly user-approved for separate runtime smokes only. Latest segmentation and pose smoke attempts c are submitted; actual per-rank forward/backward evidence pending. Production approval for first10k remains pending from A. Old buggy pilotb is excluded. ETA pending measured realGPU throughput.

## Budget ledger
Additional allocation maximum: $350 total including GPU, CPU, RAM, retries, storage. Pessimistically reserved about70.72USD after preparation and three smoke attempts perkind (cancelled/failed reservations retained); fullpair+freeze forecast stays below122USD. Actual cloud spend is not isolated by provider billing; successful runtimeCPU work and failed earlyGPU starts exist. No implicit retries. Guard timeout worst-case reservation before each launch and report any unexpected escalation. Coordinator tracks other lanes/workspace.

## Decisions and gates
- Use external torchrun on 4 H100 for segment, global batch256,20 epochs,AMP,cache=ram,640px. Pose:1 H100,30 epochs. At least16CPUs.
- Every epoch durable checkpoint/hash/metrics/ETA. Segment epoch >180s requests resumable512px fallback. Resume requires frozen dataset/kind match.
- Wait for A explicit new production approval and verify all shard hashes/splits; freeze only completed shards from that one run. Nonempty train and held-out validation required. Freeze once and keep later data for v2.
- Run real bounded120s training smokes before full launches; inspect actual backward evidence for all4segment ranks and1pose rank.
- Evaluate newYOLO versus existing learned detector and classical baseline on identical untouchedRGB/held-out rooms/combinations, then paired executor seeds; checkpoint losses alone cannot promote.

## Next actions
Implement wrapper/certification, run existing baseline tests, poll A status. Prepare launch commands and measure resource envelope. Cloud credentials/runtime/data readiness remain unverified.

## A → B approval interface requested
A should publish a small production approval JSON on rc-data at `/frames/RUN/production_approval.json` (cloud `/data/frames/RUN/production_approval.json`) and name it in lane A status. Required: `schema: modular-production-approval-v1`, `status: APPROVED`, `production_run_id: RUN`, `run_root: /data/frames/RUN`, `label_writer_sha256: HASH`, `participant_revision: 60b22acaa2deda6b93b18d8af04e178f62a7c561`, `shards: [{path: /data/frames/RUN/.../SHARD, manifest_sha256: HASH}]`. Include only corrected pilot-certified production shards. B independently verifies hashes, geometry, parent/split integrity and label writer identity, freezes whole shards to >=10k images (small overshoot preserves current/goal parents). Approval may list more than10k; remaining shards stay outsidev1. Please notify lead through lane status when ready.

Baseline:4 existing label tests PASS. Modal credentials/profile verified: workspacevikkash27. No B cloud function launched. Runtime pinned Ultralytics8.4.216 wheel fetched to /private/tmp for source inspection (actual backward hook and resume allowance checked). Pricing source https://modal.com/pricing inspected2026-11-29: H100$0.001097/s,CPU$0.0000131/core/s,RAM$0.00000222/GiB/s,Volume$0.09/GiB/month. Wrapper will reserve conservative timeout cost,16physical cores and128GiB max forseg,16cores64GiB forpose; no implicit retries or premium region.

## Preparation milestone
Implemented production approval certification and whole-shard >=10k immutable freeze; independent geometry/hash verification and office validation gates; isolated `rc-modal/rc_training.py` leaves A orchestrator untouched. Added per-rank real backward plus finite nonzero optimizer-update proof, preserving resumable checkpoints each epoch. SingleGPU uses direct Python; only segmentation uses torchrun. Added CPU-only pinned-runtime/assets preflight to build/check environment while A data is pending.
Planned conservative reservations include900s startup+120s drain and25% overhead: all GPU smokes/full jobs combined well below350;25USD retained for imagebuild/storage. These are reservations, not measured spend. No GPU launch until A production certificate and real smoke pass.

## Verification milestone
12 focused tests PASS: original4 geometry plus8 admission/budget/deadline guards. AST compilation PASS and Modal wrapper import PASS. Reserved CPU-only runtimepreflight launched with log `/private/tmp/b-training-preflight.log`; image currentlybuilding, appID tofollow. GPU jobs0; modelmetrics unavailable; no10k snapshot yet. Full conservative envelope: prepare,freeze,bothsmokes,bothfullruns plus25USDbuild/storage is below100USD (well within350). Worst-case reservations include900sstartup+120sdrain and25%overhead; actualelapsed spendstill pending.

CPU runtime preflight app `ap-Ma7auHEtUTi726W1V4qCZV` ([Modal](https://modal.com/apps/vikkash27/main/ap-Ma7auHEtUTi726W1V4qCZV)) is building pinned CUDA runtime onCPU; zeroGPU jobs. Initial implementation milestone commit2f91d72. A corrected pilotPASS and production run `labels-corrected-wave-20261129a` is active; only `/data/frames/labels-corrected-wave-20261129a/production_approval.json` may admit v1. Its approval is pending.

Updated 2026-11-29T01:00:01.062352+00:00: isolated source pushed at4fc5674; runtimeCPU imagebuild has installed pinned torch/Ultralytics and is fetching packaged pretrainedassets. NoGPU has been allocated. Production remains pending A approval; next action freeze immediately when published.

2026-11-29T01:00:56.099462+00:00: runtime imagebuild complete, CPUpreflight queued (Bapp tasks0; Aproduction tasks250, observed workspace container pressure). Actual localledger reserved25.071USD including25USD build/storage. Last downloaded Aprogress:600 verifiedimages,516train/84val,100parents,0failures; approvalnotyetpublished. NoGPUjob. Next freeze at Aapproved10k.

## User adjustment 2026-11-29T01:02:31.632866+00:00
Immediately smoke on the exact corrected pilot d only, while A production reaches10k. Exactpilot manifest c7598b09b985fd1887d71899321884d95bb937e23787731fd42299d67fc3e314, writer88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a,108train/42val. Eachkind gets separate immutable smoke-only snapshot `/data/datasets/pilotd-smoke-only-segment` or `-pose`. No pilot record can receive productioncertificate or enter first10k.
Segment smoke uses globalbatch64 (16/rank,108train divided exactly27/rank, nonzero forward/backward), posebatch32. Epochcycling during120s smoke, no duplicatedimagefiles. Fulltraining remains256segment/64pose and10kproductiononly. Pilot runtime smoke is explicitly allowed to gate fullproduction launch despite different datasetsha; exactsource match and actualeveryrank updateproof stillrequired.

2026-11-29T01:03:08.806179+00:00 — immediate pilot smokes submitted. Segment app `ap-QbNbXcQcYjomNBSSzFNkSf`,local session9549,log`/private/tmp/b-seg-pilot-smoke.log`; pose local session36968,log`/private/tmp/b-pose-pilot-smoke.log` (appIDpending). Bothrun with120s actual trainingbudget and900soutertimeout, noimplicitretries. Seg64global,pose32,epochcycling untilbudget; fullproduction retains256/64. Sourceproofs distinguish smoke metrics from harnessscores.

## Checkpoint interface for C
Volume`rc-data`,cloud`/data/training/JOB/weights/{best.pt,last.pt,resume.pt,epochN.pt}`. YOLO11s segment14classes (13parts+fixture), pose1fixtureclass with14keypoints. Actual durable availability requires `metrics.json` plus `wrapper_result.json` PASS andcheckpoint hash; `last.pt` may be optimizer-stripped afterfinaleval,`resume.pt` retainsoptimizer. Initialpilot paths `/data/training/b-seg-pilotd-smoke-20261129a` and `/data/training/b-pose-pilotd-smoke-20261129a`. These are runtime-smoke weights only, never promoted performance evidence. C can instantiate Ultralytics8.4.216 YOLO(path) and consume class-aware masks or fixture keypoints; same held-outRGB/pairedexecutor criteria remainmandatory. ProductionjobIDs will be published here onlaunch.

2026-11-29T01:03:47.794463+00:00: posepilot smoke app`ap-SLXgu7KgiMadKmoVr2fTGA`. Bothsmokes submitted/queued; noactualGPUforward resultyet. Ledgerreserved40.264USD including25build/storage,11.7162segsmoke,3.4768posesmoke,.071CPUpreflight. Fullproduction pair would add50.8018USD; envelope remains<92USD versus350cap. Queue/coldstart time may delay immediateexecution; noallocationescalation requested.

## Runtime failure and fix 2026-11-29T01:04:21.486376+00:00
CPUpreflight and posepilot smoke failed beforemodeltraining: safe_data incorrectly compared resolved Modal symlinkmount to literal `/data`. This is a wrapperpathguard bug, not a data/model failure. Fixed guard to validate logicalpath under/data and resolvedpath underresolved/data; snapshots preserve logical/data in YOLOyaml for crosscontainer portability. Segment a queuedcall beingstopped toavoidknownfailure; fresh Bsmokes b will retain previous reservations and each get newledgerentry. No successfulbackward hasbeenclaimed.

2026-11-29T01:05:30.646069+00:00 — Mountfix retries submitted: segmentation b app`ap-xrY6KZYookYD9zRX4shBX6`,pose b app`ap-XjJGlKTIpDyOnfsI4jjvD2`; logs`/private/tmp/b-{seg,pose}-pilot-smoke-b.log`. Priorseg a explicitlystopped,priorpose a/runtimepreflight failedbeforetraining. Aactualapproval stillabsent; lastparent watermark2850 at01:04. 13focused testsPASS, including symlinkmount retainedlogicalpath,symlinkescape rejected and../traversal rejected. Fullproductiondatasetlogic nowpreserves stablelogical/data YAMLpath acrosscontainers. No fulltraining launched; actual backwardevidence stillpending. Additionalreserved inclbothretrycalls55.457USD,fullpair+freeze would remain<107USD.

## Child runtime failure 2026-11-29T01:06:12.803368+00:00
Pose b reached verified immutablepilot snapshot and real model loading, then failedbeforetraining because subprocess PYTHONPATH overrode Modal injected `/pkg`, so `import modal` was unavailable. Fixed subprocess PYTHONPATH to preserve `/pkg:/app` and inheritedpaths. Added CPUpreflight that actually imports Modal and commitsVolume from a childprocess beforeGPUscale. Segment b queuedcall stopped toavoidknownfailure; no actualbackward successclaimed. Existingpilot immutablecopies remainhashverified and reused; freshjobIDs/reservationsrequired.

## CPU runtime PASS 2026-11-29T01:07:44.049177+00:00
Durable `/data/training/b-runtime-preflight-20261129b/runtime_preflight.json`: actual childprocess importedModal and committedrc-data, then bothofficialpretrainedassets loaded. torch2.9.1+cu128,torchvision0.24.1+cu128,Ultralytics8.4.216. Segassetsha1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3 (20,669,228bytes),poseassetsha1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba (20,373,161bytes). Remote preflightPASS; localclient reporting hitTorchVersion-deserialization becausePyTorch isabsentlocally. Converted runtimeversions toplainstrings tofix reporting. ActualGPU smokes c nowlaunched, `/private/tmp/b-{seg,pose}-pilot-smoke-c.log`; priorGPU failures allbeforebackward.

## RealGPU smoke finding 2026-11-29T01:08:23.086694+00:00
Pose c reached actual H100AMP backward, then our instrumentation aborted on an initial nonfinite *scaled*gradient. AMP GradScaler is designed to skip overflowed earlypasses and reduce thelossscale; aborting insidegradienthook prevented that recovery. Fixed instrumentation to count scaledoverflows and letGradScaler skip them; acceptance stillrequires laterfinitegradient,finiteforwardloss and actualnonzerooptimizerupdate. This is not a successfulsmoke; d retriesrequired withnewtrainingsourcehash. Segc queued0tasks isstopped toavoidrunningoutdatedinstrumentation.

## Timed-scheduler compatibility finding 2026-11-29T01:10:11.488719+00:00
Pose d performed actualforward/backward/updates and saved its firstepoch, then Ultralytics timedmode rebuilt LambdaLR and rejected our plainfunction optimizer.step wrapper (`__func__` missing). Replaced monkeypatch with PyTorch-native optimizer pre/post step hooks, which preserve scheduler behavior and still observe onlyactualsteps after AMPskipchecks. Next e smoke uses newsourcehash. Segd queuedcall stopped beforework toavoidsameknownbug. Budget remainsguarded withallfailed/cancelledreservations retained.

Newleadcontrols: globalcap1200USD, Blane unchanged350USDallin. Keep11schampion, then evaluate11m-seg challenger onlyafter bothreal11sseg/pose aretrained; larger/l onlyifmeasuredjustified. SelectbyvalidationmAP ANDmatchedobservation-only harnesscompletion, nevermAPalone. ONNXexport requestedbyC: static640,opset17,FP32,nms=False,batch1 withsha,class/keypointorder andexacttrainingrevision; prepare CPUexport/ORTvalidation afterfirstsuccessfulsmoke.

## Metric serialization finding 2026-11-29T01:11:51.458558+00:00
Pose e trained4epochs withfiniteprinted trainloss, actualoptimizerupdates andsavedcheckpoints; an earlyvalidationmetric becameNaN and strictJSON serialization aborted instead ofrecordingthefinding. Changed metricsreporting toexplicitnull plus `nonfinite_metrics` mapping withoriginalNaN/Infstrings. No nonfinitevalue isreported asvalidscore; thisonlyallows boundedruntime smoke tofinish and surfaces theissue forfullvalidation. SmokeETA nowreflects remaining120s, not nominal1000epochceiling. Seg e queuedcall stopped beforeoutdatedcode runs. FurtherGPUrun f usesnewsource; reservations remainallcounted.
C staticONNXexport path prepared at `/data/exports/perception/EXPORT_JOB/{model.pt,model.onnx,export.json}`. Export requireswrapperPASS andmatchingdataset,includes actualheld-outRGB ORTforward, class/keypointorder, exacttrainingsourcehash andSHA256; nmsFalse/static640/opset17/FP32/batch1.

## Durable continuation 2026-11-29T01:13:57.887286+00:00
Prepared andsubmitted bounded cloudmanager `b-production-watch-20261129a`,log`/private/tmp/b-production-watch.log`. Itwaits atmost30minutes forboth f pilotruntimePASS gates andAproductionapproval, then separatelyspawns andrecords freeze,11ssegment20epochsH100:4,pose30epochsH100 andCPUONNXexports. Everypotentialdownstream job isreservedupfront inlocalledger; noautomaticretry. Allfulloutputs useimmutableproductionfirst10k, neverpilotdata. Managerhardtimeout3hours andabsoluteUTCdeadline05:00; individualGPUhardtimeouts90minutes,smoke120sactual/900souter.
State: `/data/training-watchers/b-production-watch-20261129a/state.json` (VolumeCLI path `/training-watchers/...`). ExactspawnedFunctionCallIDs andcompletedresults arepersistedthere. FulljobIDs: `b-production-watch-20261129a-segment` and`-pose`; ONNXexportIDs`-segment-onnx`/`-pose-onnx`. Dataset`/data/datasets/labels-corrected-wave-20261129a-first10k-b1`. Ifgatefailed/datawaitexpired itstopswithFAILED_OR_BLOCKED andlaunchesnofullGPUjobs. Thisallowsworkerslotrotation withoutstranding authority inlocalprocess.
