

## 02:38 UTC — Durable fine-tune dependency queued, protected B untouched

Task MOD-POSE-V1-FT owns the isolated learning helpers and CPU dispatcher. Separate authorised app `rc-support-pose-finetune-v1`, app `ap-pAlzWtAMv1bAgkhxsZIWef`, durable CPU call `fc-01M8JJMBRDAVMA0D6NNH5EHER3`, spawned 02:37:31 UTC. No fine-tune GPU has been requested or reserved with the provider. Protected B app and its current H100/A10G calls were neither stopped, redeployed nor altered.

Dispatcher requires the successful fanout merge `fc-01M8JJBBXGBZEA8S1QSPSKJX05` and independently read immutable full release `rc-pose-support-v1:/compact/support-pose-v1-expanded-fanout-20261129a/release.json`, SHA256 `f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496`: 3,600 train / 1,200 validation images, 4,800 found and zero corrupt/missing/empty. It then waits the protected A10G predecessor to finish. The cancelled original expansion is not a dependency.

Single-use queue `rc-support-pose-v1-a10-admission` is the sole resource release path. The integration owner must provide the exact job ID, their owner ID, an exclusive lease ID, ACT and Smol priority satisfaction, and reconciled projected global spend at or below $1,200. No GPU requests occur while this queue or predecessor is pending. Full clearance command and run parameters are in `mod-v0-training/training/modular_perception/POSE_FINETUNE_HANDOFF.md`; receipt/config are in `docs/team/modular/lanes/V0/evidence/pose-finetune/`. Deadline to request GPU is 05:00 UTC; no automatic retry.

The admitted trainer selects the latest immutable A10G pose epoch matching its completed journal hash. Real epoch 2 transfer was tested from `weights/epoch1.pt`, SHA256 `ff43f0dae4b379dbd458feb191d4b140fa16ffcc310e2f43d7012cfadc350454`. All compatible backbone/neck tensors, fixture class channel and the original fourteen landmarks are preserved through 42→54-channel hidden expansion. Seven focused tests and native pinned-Ultralytics CPU transfer/forward/restored-schema checks passed. New model has four classes and eighteen landmarks; new support capacity alone is initialized. This is not a trained expanded model yet.

Bounds: one A10G, 16 CPU / 64 GiB, one hour plus bounded startup, 30 epochs / 640 / batch 16 / AMP, AdamW 0.001, patience 6, per-epoch immutable/resumable checkpoints and loss/metric commits. The locked V0 ledger reserves $10, total $62.4152 of $65; $2.5848 remains. Reservation is not charged compute. Conservative worst estimate stays below $10; projected actual $3–5 awaits measurement. No other lane allocation increases.


## 02:41 UTC — User prioritised warmstart pose on next free GPU before ACT

This supersedes the preceding ACT/Smol-first and legacy-A10G-exit gate. B's GPU jobs remain unchanged. Fast segmentation shares A10G with legacy pose and cannot release a separate slot. Once a different physical slot is actually free, fine-tune may run while legacy pose continues, using its latest immutable completed checkpoint. G2's real priority-release.json now retains valid cleared state with `allowed_episode_counts=[]` to avoid an ACT race; no ACT launch receipt existed at this update.

Sole revised durable CPU call `fc-01M8JJTNSFXX2M1P6AHYA7M3JR`, isolated app `ap-pAlzWtAMv1bAgkhxsZIWef`. It validates the existing full release and waits on `rc-support-pose-v1-a10-admission`, with no GPU allocated or requested pending actual clearance. The previous CPU-only wait call was cancelled and provider-terminal-verified before replacement; exact receipt is `evidence/pose-finetune/dispatcher-revision1-terminal.json`. No GPU spawn/claim existed.

The single-use permit now requires exact job/owner, exclusive lease ID, `pose_before_act=True`, `free_gpu_slot_id` naming the actual free physical slot, and reconciled `projected_global_usd<=1200`. It requests one eligible H100/A10G/L4 fallback only after this permit. Same one-hour / no retries / $10 V0 reservation, latest trained A10G source hash at dispatch, and per-epoch durability. Full exact command is in `training/modular_perception/POSE_FINETUNE_HANDOFF.md`.
