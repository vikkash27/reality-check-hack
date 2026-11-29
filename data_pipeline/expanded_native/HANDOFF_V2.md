# DATA-02 v2 physical demonstration handoff

Vikkash owns integration; the simulation/data lane owns these artifacts.
Input revision `bc23cc77ce12e625996c30d2e84e814af2c9a6dd` on the isolated
`data/expanded-native-collection` branch. Three Astra workers implemented the
teachers and independently reviewed the physical traces. The participant pack
remains `60b22ac`, native MuJoCo 4.0.1, local macOS and Modal Linux CPU.

## Completed release

The v2 bank contains **76 accepted trajectories from 88 attempts, 3,152 windows,
59 scene groups and 22 executed instruction contrasts**. All 33 Modal source
shards were downloaded and independently replayed on the matching Linux stack.
The 49,868 accepted control steps preserve commanded actions, measured state and
native physics hashes. Maximum admitted 5 ms TCP force is **147.303 N**.

| Previously missing family | Admitted trajectories |
| --- | ---: |
| M16 washer to tray | 8 |
| M20 washer to tray | 8 |
| M20 washer over M16 bore | 8 |
| Leaning M16 bolt to bore | 10 |
| Leaning M24 bolt to bore | 10 |
| M20 washer then M16 bolt | 5 |
| M33 washer then M24 bolt | 12 |
| M33 washer then M30 bolt | 3 |
| Bolt then matching nut, no washer | 3 |

The remaining nine positives are other-part alternatives from the same thin-
washer scenes. Each ordered washer assembly held the released washer before
bolt pickup, guided the held bolt into the bore before opening, and preserved
the washer. Every accepted task met native released-at-rest scoring and the
same physical safety limits. Nine first-pass audit mismatches involved scalar
metric rounding; all passed the bounded recheck. Only derived scalar evidence
permits up to eight float64 ULPs, with every difference recorded. Native state,
action and geometry arrays stay bit-exact. Force and displacement limits have
no tolerance.

Private Modal volume: `reality-check-flux3-pilot`, environment `main`.

- Receipt: `datasets/expanded-native/v2/receipts/b8e8ea695891a777d5d9e76eb3b4eca50613bc9d77d9ab51113f895d7eff2283.json`.
- Archive: `datasets/expanded-native/v2/releases/a11789a9afe90dcbbab31374eda90ef5933405c2d096c5cd53a7efa73c88a760.tar`.
- Manifest SHA-256: `1622fb8fa7f6759232a9f5f877bcb63e44106254be344f6a48b540a4ff1392f3`.
- Local manifest: `.local/expanded-native/release-v2-r1/manifest.json`.

Both learners read every new window with the independent reference: 3,697
combined rows, including 65 reference validation rows. All v2 rows are training
data. The release excludes frozen train/development membership, scorecard and
confirmation layouts, both Moondream panels, the previous expanded release,
and the separate new holder evaluation's initial and post-setup states.

## No-washer fit inputs

Use [NO_WASHER.md](NO_WASHER.md) for volume extraction and loader commands.
The combined selection has **69 trajectories and 2,216 windows**: 20 common,
44 medium and five hard. It includes the original 37-parent selection. Use
v2 alone; adding v1 duplicates those parents. The clean 201-parent comparison
is separate. A washer can remain stationary as labelled clutter, but no
selected goal moves one.

- Receipt: `datasets/expanded-native/no-washer-v2/receipts/83e7d71a1fc86b5f64875e6bbd63cdbf55ab90e34809469b84ed2850af80459b.json`.
- Manifest SHA-256: `5c147828286b0e889d1024f4911ca699a45b7336fbc09da880e5312f180002a0`.

An additional **one-of-four learner-visited correction** supplies 22 expert-only
windows. Exact checkpoint `31eff268855dec4722942cead9d76d6c57372b11b9ba2cfc2dbdb22781cf4b49`
actually drove the first 126 steps on fresh training seed `21861203`. Its 21
observation/action calls were reproduced from pinned source. The expert then
placed the M30 nut safely from that state; every student-prefix action is
excluded from imitation. Peak force was 90.94 N and test lift 49.46 mm.

- Receipt: `datasets/expanded-native/policy-correction-v1/receipts/4ae06c770c81b90147c647b8d1225941b69a0808cb64faa17f61e35caa4af59a.json`.
- Manifest SHA-256: `dac73371e396e8508e41c036eae440dc84d3960b6b011d1296034f1bfbd8b571`.
- [Correction reproduction and limits](../policy_correction/README.md).

Three append-only terminal windows complete the release commands missing from
three older clips. They preserve the existing parent IDs and contribute **zero
new trajectories**. Original releases are unchanged. The supplemented no-washer
selection plus the separate correction bank contains **2,241 windows from 70
unique trajectories**. Both learners loaded all of these alongside the frozen
reference: 2,786 total rows, including 65 validation rows.

- Terminal-window receipt: `datasets/expanded-native/release-tail-v1/receipts/22b4e87320180a55f9c2bebc97c381085e0e3e715dbf8c5a322bc49946108310.json`.
- Terminal-window manifest SHA-256: `1bf043c26c7415cd2e555359de6f926c0a395d6c4993fd851d7fa348bf06e500`.
- Use the receipt's `combined-r2` archive; its report records the correct
  validation split count. The earlier metadata revision is superseded.

Its report also contains 158 measured precontact target/jaw labels; ten
training-window starts fall in that interval. Automatic approval review
blocked the separate raw correction archive upload, citing the instruction
against raw local-data transfers. That archive stays local; the verified
expert-only learner bank was published and read back successfully.

## Grounded label sidecar

The original no-washer bank has an append-only sidecar of **158 precontact
windows across 14 parents**, including all five nut-size-selection parents and
both opposed target pairs. Target XYZ and the midpoint of native left/right
pad centres are measured before action. Source trajectory, window, state and
all six freshly rendered camera tensors were verified. Visibility is unknown,
not guessed. The 23 Linux-origin parents left to the other worker are listed
explicitly for deduplication. Join by parent, frame and window hash.

- Receipt: `datasets/expanded-native/jaw-labels-v1/receipts/f63702423056f865d7e70fbda29a5db44a8dcdb7de9fa0ef08ca91f0360cb1b0.json`.
- Label payload SHA-256: `a9198346b8ce568f79258275e95b3fc7b2e35586340d6ea06ea3aad77e5ef039`.
- Manifest SHA-256: `29bf22fd552d5f68f4350d6a4c46108f828a096bf8740d045641e8ac23221385`.

## Held-bolt diagnostic and limitations

The supplied nut collider fills its visible hole, the bolt collision shank is
smooth, and the native parser rejects a nut-on-bolt goal. There is no measured
turn-to-advance relationship. Genuine screw engagement requires an open female
collision bore, compatible helical contacts or a validated screw constraint,
and an engagement scorer.

The accurate native fallback seats the bolt in its bore, retains it, then puts
the correct nut in its separate hex pocket. Its isolated local evaluation has
**9/9 oracle successes, 0/9 hover and 0/9 wrong-nut successes** from identical
post-setup states. These are scorer controls, not learned-policy results.
One of three calibration layouts failed setup and received no candidate score.
See [the runnable evaluation](../native_nut_engagement/README.md).

Standing-bolt insertion, missed-grasp recovery without washers, and some
single-goal flat-nut placements remain weak. The M30 leaning-bore combination
and M36 edge-pocket combination remain reserved and unexecuted. A flat M16
washer cannot bridge a stock bore. No official submission or hidden task was
accessed. These teacher successes do not establish the student's public score.

## Checks and handoff

Ruff, 32 focused tests including native rollouts, and the pinned-pack
`make check` passed (261 scaffold tests; 30 optional skips). Both training
loaders passed. Every published archive was read back against its content
address. Six core collection/audit apps and the single-CPU release-tail app
closed with no infrastructure errors;
job IDs and measured resource time are in `.local/expanded-native/handoff-v2.json`.
Original 300 training parents and their holdouts were left unchanged.

Next owner action: load the no-washer v2 selection and the distinct correction
bank and the three terminal windows for the expanded-data challenger, keeping
all scene siblings together.
Use the existing held-out comparison plus the new holder diagnostic; preserve
the clean 201-parent fit as its paired baseline.
