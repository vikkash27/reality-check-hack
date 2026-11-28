# Scratch actor V1 on 24 matched starts

**Keep the washer-to-tray result as research evidence. No-go for submission or hardware.** Relative to the pure V1 control, the frozen actor gained six correct settled placements and lost none. It completed 2/8 public and 4/16 mixed cases. Its locally weighted score was 24.19 versus 0.00. Ten repetitions ended at the 150 N force limit. The worst crossing reached 345.01 N.

| Family, four starts each | Pure V1 → actor settled | Actor target contact / any target lifted ≥20 mm after contact | Actor force stops | Actor score |
|---|---|---|---:|---:|
| Public tray | 0 → 2 | 3 / 3 | 2 | 49.43 |
| Public fixture | 0 → 0 | 1 / 0 | 0 | 0.00 |
| Washer to tray among bolt and nut | 0 → 4 | 4 / 4 | 0 | 95.55 |
| Ordered smaller nut then bolt | 0 → 0 | 4 / 2 | 3 | 0.41 |
| Washer over standing bolt | 0 → 0 | 4 / 4 | 4 | 0.11 |
| Washer before bolt | 0 → 0 | 1 / 1 | 1 | 0.01 |

Each contact column counts repetitions with contact on any requested part. The lift count requires contact and ≥20 mm elevation on the same part; it does not require the correct order in a multi-object case. Native completion additionally requires all correct goals held, released and at rest, correct sequence, and protected decoy seats.

The mixed washer completed in all four rooms, without any recorded decoy contact or seat violation and with a family maximum force of 40.05 N. The two successful public washers scored 103.54 and 90.81. The third public washer touched at step 68 and lifted 192.4 mm before force-stopping at step 180. It was still held, outside the tray, when it stopped. The public bolt stopped at step 249 without requested-part contact. Every fixture start reached the 1,200-step limit. Across all 24 runs there were no wire/joint/gripper clamps or TCP/elbow speed scales. The observed maxima were 345.01 N, 5.18 kg·m/s and 78.67 W. Maximum cumulative in-process policy time was 0.058 s; the policy decodes images at reset. This does not qualify offline v13 /act transport.

The two largest crossings were examined in the final native step. In mixed-2-2, the instruction requested the nut first but the actor contacted and lifted the bolt 55.0 mm. The nut moved less than 1 mm. Both gripper pads contacted fixture geometry at the 345.01 N crossing on step 260. In mixed-3-1, the actor lifted the washer 202.0 mm and still held it while a pad contacted fixture geometry at the 342.26 N crossing on step 225. Contact identities are evaluator diagnostics. The policy supplied a generic learned stage; per-step latents were not archived by this runner.

**Freeze and reproducibility.** Case suite frozen at 23:17:22 UTC. Actor source and weights frozen read-only at 23:24:16 UTC before any actor panel scores, with no fitting or edits to the actor. The checkpoint is `d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb`. Entry point `actor:LearnedActor`. Exact inference files, tensor and config hashes are in [the pre-run freeze](actor-v1-freeze.json). The four-file snapshot lives at `.local/washer-iteration/panel/actor-v1-freeze`. Every actor start matched the V1 control for initial physics, complete wire observation, instruction and all six camera JPEGs. [Matched outcomes and per-artifact hashes](actor-v1-result.json)

Each case has a six-view GIF and a gzipped per-step command/outcome journal at `.local/washer-iteration/panel/actor-v1/<case>/`. Inspect `public-02` for the first public completion, `mixed-1-3` for a mixed completion and `mixed-2-2` for the highest force crossing. The new arm is a separate independent evaluation on the frozen bank. Any development changes prompted by these disclosures need fresh confirmation.
