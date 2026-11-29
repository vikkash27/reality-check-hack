# Physical-support pose fine-tune handoff

Task MOD-POSE-V1-FT, owner Vikkash/integration, worker ft_pose. Input learning tree 565c015; owns pose_transfer.py, pose_finetune.py, pose_dispatch.py, rc-modal/rc_pose_finetune.py and focused tests. Default checkout and protected B deployment remain untouched.

## Verified source and data

Current legacy producer is B's shared A10G call fc-01M8JH0KEG1TMGK4TNP91E2MSQ. At 02:28 it had completed actual pose epoch 2 and was training epoch 3. Epoch 2 was325.312 seconds with pose_loss0.8869829, valpose mAP50=.995 and mAP50-95=.98763. These are legacy fixture metrics, not expanded support metrics or manipulation scores. Estimated remaining then4,579 seconds. Epoch 2 checkpoint rc-perception-models:/training/ssd-active2520-main-yolo11s-pose-16ep/weights/epoch1.pt SHA256 ff43f0dae4b379dbd458feb191d4b140fa16ffcc310e2f43d7012cfadc350454. It includes optimizer state. Latest completed immutable journal-hash-matched checkpoint is selected again at actual dispatch and inside the admitted trainer. Epoch 1 exported fallback remains16741606a87b6ee96c94fe712d59371bcc9c3335b5844cb46ae09561b4db3bb1; no scratch fallback exists.

Full merged support release producer fc-01M8JJBBXGBZEA8S1QSPSKJX05, rc-pose-support-v1:/compact/support-pose-v1-expanded-fanout-20261129a/release.json. Independently read SHA256 f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496. APPROVED, 3,600 train / 1,200 val, 800 independent parents; scanner 4,800 found, 0 missing/empty/corrupt. Original split562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f is preserved. The cancelled original expansion call is not a dependency.

Class order fixture,bolt_post,nut_support,washer_support. Slots 0–13 preserve block_top_0..3,bore_m16,bore_m24,bore_m30,hex_m24,hex_m30,hex_m36,tray_inner_0..3; slots 14–17 are bolt_tip,bolt_under_head,nut_top_center,washer_top_center. Raw output 62 channels. Only new capacity is initialized; trained backbone/neck, fixture score and all old landmark tensors/channels are explicitly transferred. YOLO11s cv4 hidden width 42→54 is handled by retaining the old subnetwork and zeroing added fan-in to old outputs. All 499 same-shaped tensors and 42 expanded tensors passed preservation checks. Real epoch 2 CPU forward error: boxes0, fixture1.49e-7, legacy landmarks1.14e-5. This used a test-only contract and is architecture proof, not an expanded trained model.

## Ordered allocation and durability

Separate app rc-support-pose-finetune-v1, functions dispatch_support_pose_v1(CPU) and train_support_pose_v1(A10G). No stop/redeploy/register against rc-modular-perception-training-b. CPU dispatcher waits the completed merge, validates the final pinned hash, then blocks on single-use resource queue rc-support-pose-v1-a10-admission. The latest explicit user priority assigns pose fine-tune the next eligible free GPU before ACT. The legacy A10G pose may keep running when the separate main-segmentation GPU frees; fast segmentation shares A10G and does not free a separate slot. No GPU is requested while waiting. Sole release owner must grant an exclusive lease after verifying free capacity, recording the actual freed slot, pose-before-ACT priority and global projected spend ≤ $1,200. CPU dispatcher is 0.125 CPU / 1 GiB, 10,800 s ceiling, no retries. Atomic ModalDict rc-support-pose-v1-dispatch prevents duplicate dispatcher, spawn and GPU input. Failure after an exclusive claim requires explicit reconciliation; never blind respawn.

GPU bounds: 1× eligible H100/A10G/L4 fallback, 16 CPU / 64 GiB, 3,600 s timeout + 900 s startup, no retries, 30 epochs / 640 / batch 16 / AMP / AdamW lr .001 / warmup 1 / cosine / patience 6, no reflections. Native training time budget leaves 15 min for source staging/final export. Epoch weights, last, best, resume, loss/metrics/source hash/data hash commit every epoch to rc-perception-models:/training/support-pose-v1-expanded-ft-a10-20261129a/. SSD staging refers original RGB and compact expanded labels. New schema gets a fresh optimizer, preserving trained network weights. Class-aware ONNX metadata includes 18 slots / four classes with checkpoint/release/sourcehashes. No automatic promotion.

Budget reservation $10 is in locked V0 ledger, total $62.4152 / $65; remaining $2.5848. This is reservation, not charged compute. Conservative H100-rate upper bound for 4,620 s with 16 CPU / 64 GiB and 25% margin is $8.37 plus ≤ $0.06 CPU dispatch and $0.50 build allowance, inside $10. Expected $3–5 is a projection from predecessor throughput and 3,600 training images, not a measurement. Parent retains globalcap and resource admission.

## Resource clearance command

Only sole release owner may issue after reconciling the latest pose-before-ACT lease and real free Starter capacity:

```python
import modal
modal.Queue.from_name('rc-support-pose-v1-a10-admission',create_if_missing=True).put(dict(
    job_id='support-pose-v1-expanded-ft-a10-20261129a',
    owner='01a2251b-7ca9-73c3-ad5d-f86c77297864',
    lease_id='OWNER_EXCLUSIVE_RESOURCE_LEASE_ID',
    pose_before_act=True,free_gpu_slot_id='ACTUAL_FREED_PHYSICAL_SLOT',
    projected_global_usd=ACTUAL_RECONCILED_PROJECTED_USD))
```

Dispatcher admission does not cancel any call or claim another team allocation. Fixed deadline is 05:00 UTC for requesting GPU. No predecessor cancellation or completion is required when a separate GPU is actually free. The source checkpoint must still be an immutable completed journal-matched trained snapshot, selected at dispatch. Dataset partial fallback is unnecessary now the full 4,800release exists.

## Verification and remaining evidence

Seven focused tests PASS: hidden-channel/fixture preservation, unreviewed shape / shrink / missing key guards, completed-journal checksum selection, no-scratch failure, budget/owner/release admission. Actual pinned Ultralytics 8.4.216 CPU transfer/restoredschema/nativeforward PASS. Dataset release independently read and hashed. Not yet measured: expanded-model optimizer/loss/checkpoint/AP/PCK or runtime. Dispatch call/app IDs are appended to V0 CONTEXT and the global resource lease as soon as spawned. Source code gate and source-data proof do not establish training completion.


## Latest actual dispatch, 02:41 UTC

App `ap-pAlzWtAMv1bAgkhxsZIWef`, sole live CPU dispatcher `fc-01M8JJTNSFXX2M1P6AHYA7M3JR`. This revision validates the full merged release then waits for the first-free pose-priority permit; it does not wait for current A10G pose termination. Prior CPU call `fc-01M8JJMBRDAVMA0D6NNH5EHER3` was cancelled and terminal-verified before replacement, preserving its evidence under `dispatcher-revision1-terminal.json`. No fine-tune GPU request existed during replacement. Protected B app and calls remain unchanged. G2 actual admission has `allowed_episode_counts=[]` until the release owner restores it after respecting pose priority.
