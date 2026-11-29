
## CPU tail fanout cutover — 02:31:05 UTC

Sole implementation/dispatch owner: parallel_pose under V0 coordinator. Separate app `rc-physical-support-pose-tail-fanout-v1`; code `rc-modal/rc_pose_fanout.py`. Original `fc-01M8JHB8H37EE4REWEPRAWNKXY` was cancelled only after reading its 650-parent committed boundary; a subsequent exact parent-receipt listing preserved **663/800**, leaving **137** parents. Eight durable independently spawned tail calls process unique contiguous sorted ranges, in unique shard directories. Original source/old 120 batch and all original prefix receipts remain unchanged. No B/GPU modification.

A locked ledger reservation `seat-v1-tail-fanout-20261129` is $2; inclusive A $89.1018/$100. Hard worker bound: eight CPU2/4GiB calls, 600s, startup120s, retries0; one equivalent consolidation. Upper compute at published A rates including25% margin $0.2842 plus $0.10 storage/metadata. Every source image/mask and output label hash is checked using existing `process_parent` and pinned parser. Consolidation requires all800 parent identities and copies only compact labels into a new immutable release root.

Launch receipt `/private/tmp/pose-fanout-launch.json`; copied to `expansion/fanout-launch.json` once spawn returns. ETA ~2–4min, capacity dependent. Owner retains terminal verification and final B notification.

Exact launch receipt:
```json
{
  "status": "SPAWNED",
  "app_name": "rc-physical-support-pose-tail-fanout-v1",
  "original_call_id": "fc-01M8JHB8H37EE4REWEPRAWNKXY",
  "original_prefix": 663,
  "original_parent_receipts": 663,
  "calls": [
    {
      "index": 0,
      "start": 663,
      "end": 681,
      "call_id": "fc-01M8JJ8HT4G3V2HWQJAHC6KAJT"
    },
    {
      "index": 1,
      "start": 681,
      "end": 699,
      "call_id": "fc-01M8JJ8HY6RYF42H9DPSW3N9VG"
    },
    {
      "index": 2,
      "start": 699,
      "end": 717,
      "call_id": "fc-01M8JJ8J2C89AT6647C476BTFB"
    },
    {
      "index": 3,
      "start": 717,
      "end": 735,
      "call_id": "fc-01M8JJ8J71BMPS5AKSGV28C5AD"
    },
    {
      "index": 4,
      "start": 735,
      "end": 753,
      "call_id": "fc-01M8JJ8JB57HZF4111M7XJQD0V"
    },
    {
      "index": 5,
      "start": 753,
      "end": 771,
      "call_id": "fc-01M8JJ8JF92MDP205RE70HFQ97"
    },
    {
      "index": 6,
      "start": 771,
      "end": 789,
      "call_id": "fc-01M8JJ8JKA76M5Y9F86095AM5A"
    },
    {
      "index": 7,
      "start": 789,
      "end": 800,
      "call_id": "fc-01M8JJ8JQ7KHMVW8CDP2YZS3A4"
    }
  ],
  "spawned_unix": 1795919465.27751,
  "source_panel_sha256": "c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228",
  "output_root": "/pose-data/compact/support-pose-v1-expanded-fanout-20261129a",
  "budget_reserved_usd": 2
}
```

All8 tail calls terminal PASS: 137parents/822frames. Measured per-shard23.32–82.87s. App ID `ap-iOFiVX0qS1WLXShD1Fb7Pi`. Consolidation durable call `fc-01M8JJBBXGBZEA8S1QSPSKJX05`, spawned02:32:36UTC. Original graph TERMINATED. Result receipt `expansion/fanout-results.json`. No retry or duplicate source labels generated.

## Full immutable release PASS — 02:36 UTC

Consolidation returned APPROVED. Stable path `rc-pose-support-v1:/compact/support-pose-v1-expanded-fanout-20261129a/release.json`; exact SHA256 `f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496`.600train parents/3,600frames,200fixed-val parents/1,200frames.18×3 keypoints,4classes (`fixture`, `bolt_post`, `nut_support`, `washer_support`). Independent local transport verification checked all5artifact SHA256/byte counts,all4,800label archive members against index label hashes,4,800unique originalRGB identities,800parents with exactly6aligned frames,source mask identities,allhost/ref alignments and provenvisible flags. Parser found4,800,missing0,empty0,corrupt0. Baseline120frames matches all451classifications (309visible,139occluded,3offframe),no promotions. Evidence `expansion/fanout-release.json`, `fanout-verification.json`, `fanout-budget-receipt.json`.

Visible anchors train/val:bolt_tip876/241,bolt_under_head1,040/288,nut_top_center2,138/903,washer_top_center3,357/1,239. Upright-tip-up bolt_tip491/117. Intended goal-contact visible bolt_tip137/28,bolt_under_head91/25,washer_top_center80/8. No nut-on-bolt contact-goal support is claimed. Source/frozen split hashes unchanged; no reserve reassignment.

Budget metadata: final generator's `budget_ceiling_usd:1` is an inherited fixed field for the original expansion. Separate fanout receipt truthfully records original$1 + new$2 reservations =$3 combined; inclusive A$89.1018/$100. Tail's observed summed function elapsed is recorded; actual shared billed spend remains unisolated. No further cloud job is required or authorised by this receipt. All existing originals remain intact; B owns any subsequent pose training.

Three additional exact-source RGB views were downloaded with source SHA256 checks and visually inspected:flat washer annulus (433.30,32.50px),upright M30 bolt tip (161.26,221.85px),flat M36 nut upper annulus (403.11,272.63px). All match visible physical hosts; the nut is explicitly generic support,not a contact-goal example. Full source/frame/proof metadata is in `expansion/fanout-visible-samples.json`; RGB stays in `/private/tmp/pose-fanout-final/` only.
