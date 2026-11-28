# No-washer checkpoint on 24 matched diagnostic starts

Native weighted score was 0.00 for the direct model and 15.58 for the frozen Run 166 policy. All six camera images, the instruction envelope and physics reset matched on each pair. The previously scored development suite uses four starts per family. Each public family carries 12.5% and each authored transfer family 18.75%.

| Family | Direct score | Incumbent score | Direct settles | Incumbent settles |
|---|---:|---:|---:|---:|
| bolt_to_tray | 0.00 | 48.59 | 0/4 | 2/4 |
| bolt_and_nut_to_fixture | 0.00 | 76.01 | 0/4 | 4/4 |
| local_washer_tray_with_nut_bolt | 0.00 | 0.00 | 0/4 | 0/4 |
| local_nut_before_bolt | 0.00 | 0.00 | 0/4 | 0/4 |
| local_washer_over_standing_bolt | 0.00 | 0.00 | 0/4 | 0/4 |
| local_washer_before_bolt | 0.00 | 0.00 | 0/4 | 0/4 |

Direct model contacted a requested part in 0/24, lifted a contacted target at least 20 mm in 0/24, settled 0/24, and stopped on a protective limit in 19/24. Peak TCP force was 170.56 N. Stop counts were {'tcp_force_n': 4, 'plane:front': 4, 'joint:J3': 4, 'plane:right': 4, 'plane:back': 3}.

Incumbent contacted a requested part in 8/24, lifted a contacted target at least 20 mm in 7/24, settled 6/24, and stopped on a protective limit in 0/24. Peak TCP force was 55.15 N. Stop counts were {}.

Checkpoint SHA-256 `31eff268855dec4722942cead9d76d6c57372b11b9ba2cfc2dbdb22781cf4b49` used the normal SpatialParticipant entry. The incumbent used the frozen Run 166 transfer-dispatch source and calibration. Both ran on local CPU MuJoCo with native protective stops. Per-case GIFs, applied-action traces and model/source hashes are under `.local/washer-iteration/panel/{no-washer-1250,incumbent-166}/`. The aggregate receipts pin every replay. The prior exact runtime check verified the neural output against all 42 decoded values. The no-go decision stands.
