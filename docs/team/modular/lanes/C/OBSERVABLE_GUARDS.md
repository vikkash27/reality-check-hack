# Stock observable motion guards

Task MOD-STOCK-GUARDS. Owner Vikkash. Sole implementation worker parallel_pose. Input frozen trained source dabd284 plus target-ambiguity milestone21d54aa. Isolated branch runtime/mod-target-ambiguity. No replay, benchmark, training, deployment or submission was started or stopped by this task.

## Target acceptance

Relevant subjects and live supports retain class-specific ambiguity. Matching-pocket candidates exclude small nut classes without a compatible published seat; explicit small nut tray and M33 washer requests remain eligible. Confidence below0.50, absent first-move multiview evidence, inconsistent registered views or source identity disagreement veto actuation. Fixture evidence requires two registered views with six keypoints at confidence>=0.50. A target's last accepted base-frame position is keyed by entity/seat; >50mm jumps, nonfinite confidence/transforms and out-of-workspace/reach targets reobserve. Invalid estimates do not replace accepted baselines.

## Actual commanded motion

Every generic and locked proposal passes through one common boundary. Exactly one row is emitted per request, with each executor synchronized to the emitted joint target. This also applies to stationary phases. Gripper-only close/release requires the same evidence. The guard retains the producing assignment after terminal proposals, reads locked stage properties, handles next-leaf handover and rolls back rejected executor/retry/follow-up state. Unassigned source-recovery scans cannot actuate.

The commanded flange, SDK palm/TCP and fingertip displacement are capped at0.10m/s. Descending motion in the final50mm requires a downward vertical approach. The emitted joint path is sampled at nine points against joint-origin workspace limits, table/tool envelopes and the registered public fixture block/tray walls. Public forearm-capsule versus wrist/gripper-base swept geometry is reused from reviewed Skills commit56b3239 and applied to both measured-to-command and emitted-command paths, across both executor families.

Measured joint velocity is mapped through the public palm Jacobian, including fingertip rotational motion; speed above0.12m/s triggers a stop/brake proxy. Measured-to-command deviation above25mm or0.12rad, or a measured-pose jump above50mm, also triggers a stop/brake proxy. A zero-delta hold preserves the prior servo target, so the guard explicitly unwinds that target toward measured joints with bounded increments and preserved gripper command. Recovery has the same speed checks and may only maintain or reduce the checked geometry penetration; unsafe recovery is blocked and diagnosed.

## Observable limits and tradeoffs

Stock schema3 supplies RGB, joint positions/velocities, gripper and palm pose. It supplies no force, wrench or contact. Consequently this patch cannot enforce80N/120N or detect first physical contact, and does not claim that it does. Tracking/speed signals are labelled proxies, never Newton estimates. There is no scorer data in policy.

The collision checks cover documented analytic envelopes and forearm/tool geometry, not a full continuous rigid-body collision certificate. Fingertip/table and fixture checks are deliberately conservative and can reject a legitimate grasp. One feedback step with fresh current views increases /act cost and may reduce completion before the unchanged55-second watchdog. Unit/self-test success establishes command behavior and offline runtime compatibility, not physical clearance or task success. The separate evaluator owner controls any future replay/panel and its cumulative /act/safety/outcome evidence.

## Focused verification

61controller tests PASS, including ten new stock-guard tests: nonzero valid single-step output, actual locked target synchronization, same-call next-leaf evidence, terminal-proposal rollback, pure close/release veto, normal unresolved choose-to-scan veto, confidence0.49/0.50, contradictory second view,49/51mm target changes, invalid target baseline retention, measured speed, checked nonzero braking, blocked recovery, folded-link sweep and below-table tool despite safe flange. Lint and diff whitespace checks PASS.

The exact final local participant overlay is /private/tmp/rc-c-stock-observable-guards/participant and uses unchanged weights from /private/tmp/rc-c-trained-main-e2-dabd284/weights. overlay.json pins all modified runtime files and the original capsule receipt. Official actual-weight self-test:10passed,0skipped,ALL PASS. Raw log /private/tmp/rc-c-stock-guards-selftest.log. The source/receipt hashes and final test evidence are in evidence/stock-observable-guards.json. No new physical result is claimed.
