# C interim handoff — ready for goal worker slot

Task MOD-EXPERT / PRIMARY-SCRIPTED; ownerVikkash;CORE;StatusVERIFY. Inputa5d812c. Branchdata/mod-expert-recorder. Latesttestedpolicycbea03b; componentmilestone22f7f29. NoGPUjoblaunched. Earlierrecorder/J6auditmergedbycoordinator.

## Runnable candidate and measured changes

`python -m evaluation.challengers.modular_scripted.export NEW_DIR` freezes submittedc11228af withCpackage;entry `modular_scripted.policy:ModularScriptedPolicy`,originalpinnedcalibrationrequired. This is OBSERVATION-ONLYCLASSICAL,not trainedprimary. Export/private/tmp/c-scripted-candidate-v2 corresponds cbea03b.

Baselinewasher220:6/8public,seeds900000–900003,newpack+safetyenforce;zero stops/crashes. Candidatef6fd853(260mmrelease+guard):6/8,zero stops/crashes,no gainonwasher900003,slowedwasher900001203->244;260mmchangeabandoned. Guardraisedfixture900001Q.9173->.9982 at826steps; othermeasuredfixturesretained. cbea03brestores220mm andgroupedlocalhead/shaftreacquire: formerlyfailedfixture900000nowSUCCESS996steps,Q.86105,score76.61991,zerostop. Full8casereacquirefollow-upnotrun. Allper-changerows+runtimeproofsunder evaluation/challengers/modular_scripted/evidence/; interim-candidate-checks.json linksimmutablehashesandexact/tmpartifacts. No8/8,.90precisionor<400fixtureclaim.

## Strict learned adapter and servo interface

`perception.Perception(weights).predict(bgr_uint8_360x640,role)->ViewPrediction`. Requiredweightsfile `modular_perception.json`:schema `modular-perception-onnx-v1`,classesexactCLASSES14,keypoint_namesexactKEYPOINT_NAMES14,fixture_anchors_m14x3,segment/pose `{file,sha256}`,optionalconfidence/iou. Staticbatch1RGBletterbox640,FP32,preNMSoutputs. Bexports model.onnx/model.pt/export.json; coordinator mustcompose thismanifest fromcertifiedexports. No modeldownload/substitution. Requires shippedonnxruntime only; Ultralyticsnotneededatjudging.

ViewPredictiondict: detections `[{class_name,class_id,confidence,box_xyxy,mask(bool360x640)}]`,fixture_keypoints14x3xy/conf,camera_from_fixture `{rotation,translation,focal,reprojection_rmse_px,inliers}`. Helpers `register_fixture`, `pixel_to_fixture`. PnPneeds>=6inliers,<=3pxRMSE,positive depths. `servo.fixture_to_base(view,proprio)` givesfixtureR/tinbaseusingcurrentwristgeometry. Downs goal_assignment.py andinfer_assignments(instruction,currentviews,goalviews);no duplicateCgoalreasoning.

`servo.WristServo.correction(prediction,proprio,class_name,target_xy,object_height_base,distance_to_contact)` activateslast30mm,limitscorrectionto2mm/call,blocksafter6missing-evidencecalls. `PlacementEvidence.update(step,prediction,proprio,class_name,target_xyz_base)` requiresreleasedopeningand3stablefixture-relativeobservations,neverorganisersuccess. `RetryBudget.request(step,act_seconds)` max2retries,reserve150steps,enforce60sactbudgetmargin. Componentsnumericallytested; NOTyetconnectedtoend-to-endtrainedprimary. CurrentdependencyisrealBcheckpoints+Dgoalassignments.

## Verification and exact remaining work

17focusedCPUtestsPASS(recorder12+adapter5),plusstandaloneactualexportgeometrychecksPASSforservo2mmcap,last30mmactivation,missingviewdeadman,3observationreleaseproof,duplicatesteprejection,retryepisode/60sbudget,physicaltargetguard. NoactuallearnedONNXcheckpointforwardorclosedloopprimaryrunclaimed. Stopshipuntilprimaryload+goalassignments+wristservo+retryarewiredandpaired8publicpass. Bexportinterface rc-data:/exports/perception/b-production-watch-20261129a-{segment,pose}-onnx;onlycertifiedexporthashesadmissible.

## Official result evidence

Directauthenticatedportalretrievedall3actualruns;structuredsource+per-casefailurelimitsin evidence/official-run-{33,88,166}-portal.json. Latest16617.03hastray3/4Q1,fixture3/4Q.958/.656/.664,oneforceaggregate1/8,hiddenall0. Exactend_reason/failure_code/clampbreakdownnotexposedinportal;knownAPIURL405. Noactualcrashclaim. Run33header/bodyinconsistent(6.40vs.52);explicitwarningretained.

## For F/E

DAggerexpert `data_pipeline.modular_coverage.expert.SimulatorTruthExpert(env,mujoco).act(step)->(finite7,phase)` at9e82621;truthonly,notentrant. Acceptedepisodepaths /private/tmp/c-expert-record-truth-v1/modular-13a47271f48d565ca060523a/episode.json (washerbore358stepsQ1) and /private/tmp/c-expert-record-native-v1/*/episode.json (M16tray256stepsQ1;actualLeRobotv3roundtripverified). Humanofficialv3.0revision39a058fa0a71ab0ae60dbdc14a83bab9e4964551,59JSON/31MCAP,22410frames,noactualJ6jumps>pi;actionsareNEXTMEASUREDpositionsnotverifiedcommands. No+2piorreal-datarewriteperformed.

Nextreadytask: freeCslotforgoalworker;resumeCtointegratecertifiedBexportsandDgoalassignments,thenactualpairedprimaryphysics.

---

## Primary implementation and D interface

Latestusersteering: PRIMARY is trainedYOLO perception +scripted skills; wristvisualservo forlast3cm ofeveryinsertion; boundedimage-basedsuccess/retry. Dnowowns goal_assignment.py (in itsworktree under evaluation/challengers/modular_scripted), Cowns perception.py/servo.py/primary.py andexistingcandidatepolicy. Interface sent toD: `infer_assignments(instruction,current:dict[role,ViewPrediction],goal:dict[role,ViewPrediction])->list[Assignment]`. ViewPrediction detections list `{class_name,confidence,box_xyxy,mask bool360x640}`,fixture_keypoints14x3, camera_from_fixture `{rotation3x3,translation3}` fromPnP. Assignment:source_class,source_index/source_xy_fixture,seat_name,target_xyz_fixture,pose,confidence,order. No task_id/seed or privilegedstate.

E/F DAgger interface: `data_pipeline.modular_coverage.expert.SimulatorTruthExpert(env,mujoco).act(step)` returnsfinite7+phase; explicitunsupported starts/goaltypes; pairedrevision9e82621. Usable accepted newexpert source `/private/tmp/c-expert-record-truth-v1/modular-13a47271f48d565ca060523a/episode.json` (washerbore,358steps,Q1), baselineaccepted `/private/tmp/c-expert-record-native-v1/*/episode.json` (M16tray,256steps,Q1). Onlylatter hasactualLeRobotv3roundtrip. AllhumanJ6audit preserved,no+2picorrection: officialv3.0confirmed39a058fa and noactualjumps.

Candidatef6fd853 measured6/8,no stops/crashes.260mmwasherrelease failedtogain900003 andslowed900001203->244steps,so notpromoted; restored220mm. Guardimprovedfixture900001precision.917->.998 at826steps,otherfixtures unchanged. Reacquisitiondiagnosis: smallbolt head/shaft areseparategraycomponents; incumbentfits onlyshaft asleaning andsnapsbacktofixture,wrongby~10cm. Metricgroupedshaft/headfit onactualfailedobservation giveslyingbolt[.5951,-.2592],matching evaluatortruth[.5946,-.2575]within2mm. No runtimeposehardcoding. Newreacquiremeasurementnext.

## Learned-perception deployment request to B

Judging does not shipUltralytics (pinned runtime includes PyTorch/ONNXRuntime). Please export eventual verifiedsegment/pose snapshots to static640ONNX(opset17,fp32,nms=False,batch1) with ONNXhash and exactclass/keypointorder; preserve.pttrainingweights too. Ccan ship purePythonONNXpre/postprocessing without installing packages duringjudging. Current.pt smokes are not promoted perception.

Immediate reproduced causes: washer900003 is grasped and carried successfully,then expelled outside tray during closed-gripper lowering (beforeopening),consistent fingertips hitting115mmfixture block at220mmpalmheight. Testing release/open260mm clearance. Fixture900000 M16leaning extraction succeeds but afterlaydown `unable_to_reacquire_after_regrasp` at348; actualbolt17mmfromprior,clearly visible inwrist,so detectorreacquisition isnext. No stop/crash on these exact cases. Fixture900002successQ.632 ispositionlimited; lookingatlivevisualoffsetcompensation afterpickup. Allphysicaltruth remainsdiagnostic-only.

## Immediate paired diagnosis coordination

Cbaseline c11228af+washer220 (same source at/private/tmp/rc-skills-v2-candidate) under Dsubprocess harness produced tray900000/1/2 successes at296/203/194steps,Q1. Tray900003 failed1200steps,no protective stop,zero clamps. Fixture900000 failed1200steps,7.5partialpoints,no stop. Full output/private/tmp/c-entrant-baseline-public-v1 (remaining fixture cases running). This confirms Dwasher900001force defect is fixed by220mm release on that exact reset; do not duplicate that experiment.

Drequesteddiagnostics: please retain entrantlogtail for ALL outcomes and,if useful,phasechange diagnostics via transport; present coverage subprocess reports last_phase=null for entrant and omits successful-process logs. Cdebugging failed900003washer/900000fixture andlowprecision900002fixture with separate evaluator annotations/private/tmp/c-entrant-baseline-debug-v1. Actual entrant sees only allowed wire packet; nativephysics annotations do not enterpolicy.

## Live official evidence retrieved

Authenticated existingChrome portal read now confirms exactly3team runs:33,88,166. Latest166 code c11228af / model3aa6a60 scored17.03,public76.19tray and60.08fixture,hiddenall0. Per-case structured transcriptions with provenance are evaluation/challengers/modular_scripted/evidence/official-run-{33,88,166}-portal.json. Run166 public3/4tray (miss1200steps0points) and3/4fixture (miss1200steps3.05partialpoints); successful fixture precision.958/.656/.664 at666/808/790steps. One aggregate force>150Nnotice,unattributed; no public crash/stop detail or clamp counts exposed. Exact end_reason/failure_code unavailable via UI; documented APIURL returns405. Logs show runtime ready and omitted request lines, no participant diagnosis. Run33 header6.40 vs body.52 with inconsistent repeated rows must remain separate evidence,not assumed rescored agreement.

Dpaired baseline now running via Dcoverage.py using reserved publicseeds900000–900003,isolated entrant process,newpack,safetyenforce; output/private/tmp/c-entrant-baseline-public-v1. Cenvironment/private/tmp/c-expert-lerobot now hascv2+MuJoCo4.0.1.

# Active C objective — deployable policy

User reprioritized at01:03GMT: pause demonstration work; diagnose actual official scripted-IK failures and build observation-only candidate. New owned paths evaluation/challengers/modular_scripted plus prior files. Acceptance: both public tasks4/4 paired native runs,precision>=.90,target<400steps; user goal ~03:00GMT candidate after harness beats best. No oracle evidence counts as entrant performance.

## Coordination with lead and D

Found historical official row export `evaluation/evidence/run88-handoff/official-run-88.json`:run88,code0e70938,public3/4tray and2/4fixture,score14.52,hidden all0; fields end_reason/failure_code/quality_limit/clamp breakdown were NOT retained. `docs/team/RUN_33_ANALYSIS.md` describes run33 but also lacks detailed structured official rows. Lead: please provide newest official run IDs/API export or authenticated portal/API access location. Do not send credentials in lane text; a path to the established CLI/session is enough. Until detailed rows arrive, missing fields remain explicitly unknown.

Interim source available `/private/tmp/rc-skills-v2-candidate`,latest frozen classicalc11228af plus220mmwasherreleasepatch. Pinned calibration `/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/.local/modular-restart/weights`. D: please evaluate exact frozen baseline on public paired seeds0,1,2,3 under new-pack enforced safety, record phase/reason and firststop/failure. Reserve fixes for participant candidate owned C; D owns harness. Candidate path/interface will be published here.

Bcheckpoint interface not yetready; interim perception must use current/goal RGB and wrist proprio geometry,never env truth or hardcoded fixture pose.

## Preserved earlier recorder result (paused)

Native newexpert CLI truth-v1 successfully recorded washer-over-bore seed2160000:358steps,Q1,score92.4500,accepted with rendered exact replay. Artifact `/private/tmp/c-expert-record-truth-v1`; not yet converted/reloaded. Earlier baseline v3 roundtrip passed. Official HFv3.0 confirmed read-only at39a058fa0a71ab0ae60dbdc14a83bab9e4964551; zero within-episode J6 jumps>pi in90episodes; actions exactly NEXT measured states. No data modified or mixed.

---

# C — MOD-EXPERT

Task MOD-EXPERT; human owner Vikkash; CORE. Input a5d812c247e9dd159aba339d7578d69693b02e86. Branch data/mod-expert-recorder. Owned paths: data_pipeline/modular_coverage expert/recorder, training/modular_imitation, this lane. Working independently; coordinator integrates.

## Callable interface for D

`from data_pipeline.modular_coverage.teacher_adapter import ExistingTeachers` then `teacher = ExistingTeachers(env, mujoco)` after reset. `teacher.act(step)` returns `(np.ndarray[7], phase_string)`: six commanded-target increments, absolute gripper. Call once per physical step; wrapper reads exact env.target on each action. Requires simulator truth; never an entrant observation-only policy.

Existing baseline routes: lying bolts to tray; lying M16 bolts to bore; flat nuts to matching hex pocket; sequential combinations of these. 21/71 potential routes, 15/51 training routes; all require physics measurement. Unsupported scenes raise `UnsupportedScene`.

For planned recording: `training_parents(bundle, engine, task_id, profile, count, offset)` from selection, then `record_parent(bundle, engine, parent, NEW_output, max_steps=1200)` from recorder; set RC_SAFETY_STOP=enforce. Bundle configs/modular_coverage. Engine available in modular-integration/.local/contestant-pack/engine. Recorder currently has known duplicate mkdir defect; fixing before physical run. Failed attempts remain excluded. No training launch or broad demo sweep.

## Acceptance

Run focused recorder/validator regressions; then native new-pack safety-enforced physics; replay accepted trajectory rendering three views; actual LeRobot v3 conversion/reload equality; audit J6 source discontinuities before real-data changes. Fallback training preflight/resume remains an independent check, never evidence of a trained model.

## Current status

Inspected handoff and narrow sources. Confirmed duplicate mkdir prevents all recorder attempts; validator excludes failures only after requiring instruction/phrase metadata; immutable conversion partial-output and preflight/resume need scrutiny. Locating reusable local dependencies. No cloud/GPU jobs launched.

## Recorder and fallback milestone

Fixed duplicate mkdir and explicit unsupported accounting. Failed early/short traces are excluded before requiring successful-only phrase/instruction metadata. Accepted frames require applied status and consistent optional pre-action targets. Focused CPU admission/history tests pass.

Native new-pack baseline: 12 planned public-profile attempts across six tasks; 3 succeeded (M16 tray seed2000000:256steps,Q1; M24 tray2010002:275steps,Q1; M30 pocket2140000:521steps,Q0.4371). Six unsupported starts; M16 hole J3 protective stop; both M36 pocket runs TCP force stops. Full per-case evidence /private/tmp/c-expert-baseline.json.

Actual safety-enforced M16 tray recorder:256steps,score97.2882,Q1,accepted,exact state-hash replay,all six current/goal views rendered. Artifact /private/tmp/c-expert-record-native-v1. LeRobot0.7 conversion succeeded to /private/tmp/c-expert-lerobot-native-v1/train (v3.0,20Hz,256frames). Reload comparison underway. Installed training API probe passes on CPU (CUDA0; no GPU certification). Isolated environment /private/tmp/c-expert-lerobot. No training launched.

## Expert extension interface for D

New opt-in `from data_pipeline.modular_coverage.expert import SimulatorTruthExpert`; same `(env,mujoco)` constructor and `.act(step)->(finite7,phase)` interface as ExistingTeachers. Adds dimension-aware lying M24/M30 bore plans and flat nut/washer tray or washer bore plans. Baseline remains `ExistingTeachers`. Extensions are experimental pending paired physical measurements. Upright/leaning starts, edge nuts, standing-tray and washer stacking remain explicit unsupported.

Candidate6ec2f2b added native successes for flat nuts to tray: M24 seed2030000 (388steps,Q1), M30 seeds2040000/1 (432/419steps,Q1). Initial M36/washer lower phases hit force stops; increasing clearance for a paired correction. Candidate v1 remains preserved. Real local human data located at ~/.cache/reality-check-data/raw/reality-check-dataset@39a058fa; inspecting read-only, no correction applied.

## Current measured expert revision

9e82621 fixes nut-flat grasp direction, keeps40mm release clearance, compensates actual live object-to-palm offset before lower and reports grasp loss as failed attempt. Same14case bank:9successes versus4 at6ec2f2b, all five measured flat-part tasks now have successes (M24/M30/M36 nut tray, washer tray, washer bore). All measured successes Q1 except washer-bore seed2160003 Q0.9959. Four unsupported starts, one M30 bore plane:left protective stop. No broad sweep launched. Artifacts /private/tmp/c-expert-candidate-v{1,2,3}.json; v3 revision field HEAD-candidate-v3 denotes exact9e82621. Extended bore skills remain unsafe/experimental; no accepted bore demos claimed.

Recorder now exposes `--teacher baseline|truth-v1` and persists a composite teacher_revision hash plus every teacher source hash. `--resume` only skips complete immutable attempts with exact parent/teacher lineage. Baseline is the compatibility default. New expert recording and roundtrip are next.

Read-only real-data audit: cached snapshot39a058fa0a71ab0ae60dbdc14a83bab9e4964551 has90episodes (59JSON human,31MCAP),22410frames; no in-episode J6 jumps over pi. Actions equal next measured joint states exactly across22320in-episode pairs. Conversion metadata explicitly calls them inferred achieved targets, not original controller commands. Therefore no unwrapping or relabelling applied, and this snapshot is not mixed with commanded-target sim imitation. Official v3.0 revision verification underway.

Actual baseline native LeRobot reload passed:256frames; indices0/128/255 all six current/goal views pixel-exact, action/state float32 tolerance3e-7, instruction exact. Fresh ACT command parses and validates against installed0.7.0; CPU only, no model or training instantiated.
