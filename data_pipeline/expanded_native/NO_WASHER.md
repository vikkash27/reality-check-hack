# Non-washer manipulation curriculum

## Combined v2 learner release

Use v2 as a single training source. It includes every one of the 1,044 windows in the first selection and 1,172 additional windows from 32 successful trajectories. Adding the two selections to the same fit would duplicate the original 37 parents. The separate clean 201-parent model remains the baseline.

| Curriculum tier | Successful parents | Windows |
| --- | ---: | ---: |
| Common | 20 | 474 |
| Medium | 44 | 1,465 |
| Hard | 5 | 277 |
| Total | 69 | 2,216 |

The 69 accepted parents span 65 distinct scene groups and four retained instruction contrasts. The selector inspected 178 eligible attempts. Sixty-four accepted parents include a stationary washer among the distractors and five have only nuts and bolts. Both learners’ data loaders read 2,761 rows when combined with the frozen reference, including all 65 validation rows. The manifest SHA-256 is `5c147828286b0e889d1024f4911ca699a45b7336fbc09da880e5312f180002a0`.

| Requested outcome | Successful parents | Windows |
| --- | ---: | ---: |
| Nut in matching pocket | 24 | 629 |
| Select the requested nut size | 5 | 143 |
| Bolt in matching bore | 34 | 1,175 |
| Stand bolt in tray | 3 | 101 |
| Seat bolt, then seat matching nut | 3 | 168 |

The hard tier combines two edge-nut regrasp trajectories with three ordered bolt-then-nut trajectories. The ordered set contains one M24 and two M30 layouts. The arm placed the bolt in its round bore and released it, held the first native goal for 39–42 steps, then selected and placed the matching nut in its hex pocket. Independent replay observed zero unmet bolt-goal steps during the nut stage. The largest displacement of a placed bolt was 0.022 mm. Both objects finished released and at rest. No successful non-washer missed-grasp recovery is present. These measurements describe the teacher.

### Open v2 inside a Modal training job

Mount `reality-check-flux3-pilot` from environment `main` at `/volume`. The immutable receipt is `datasets/expanded-native/no-washer-v2/receipts/83e7d71a1fc86b5f64875e6bbd63cdbf55ab90e34809469b84ed2850af80459b.json`. The archive SHA-256 is `360589a4df11859d87c2bd92a6e4698b8a8bbd21120888f712b82d3711c3b168` and its verified size is 512,911,360 bytes. These commands extract the training-ready directory into this job’s scratch space.

```sh
set -eu
archive=/volume/datasets/expanded-native/no-washer-v2/releases/360589a4df11859d87c2bd92a6e4698b8a8bbd21120888f712b82d3711c3b168.tar
echo "360589a4df11859d87c2bd92a6e4698b8a8bbd21120888f712b82d3711c3b168  $archive" | sha256sum -c -
mkdir -p /scratch/no-washer-v2
tar -xf "$archive" -C /scratch/no-washer-v2
echo "5c147828286b0e889d1024f4911ca699a45b7336fbc09da880e5312f180002a0  /scratch/no-washer-v2/train/manifest.json" | sha256sum -c -
```

Use `/scratch/no-washer-v2/train` as the training root. Parent-level physical evidence and the retained contrast pairs are in the adjacent `report.json` file, SHA-256 `decbaf1d658351b8b92962b9c307938d9662e7cf1942bd80857bd46973db82b8`. The cameras, observations and actions retain the v1 transfer contract below.

## First learner release

The first release contains 1,044 train-only windows from 37 successful teacher trajectories across 33 scene groups. The source was the 23:10 native demonstration release. Its 137 nut- or bolt-target attempts include 100 rejected attempts recorded for diagnosis. Only accepted trajectories supply training rows. The existing clean 201-parent fit remains the comparison.

| Curriculum tier | Parents | Windows | Selection evidence |
| --- | ---: | ---: | --- |
| Common | 16 | 380 | Flat nut pickup and direct pocket placement |
| Medium | 19 | 555 | Matching bore insertion, standing tray placement, explicit nut size selection or a retained alternate instruction from the same scene |
| Hard | 2 | 109 | On-edge nut lifted with bilateral contact, turned, set down, picked up again with a second verified lift, then seated in its pocket |

The tiers describe teacher operations. No student has been evaluated by this selection. The two hard trajectories each have more than 69 mm of verified lift on the first grasp and more than 38 mm on the second. This release has zero successful ordered nut-and-bolt trajectories and zero non-washer missed-grasp recoveries.

| Requested outcome | Parents | Windows |
| --- | ---: | ---: |
| Nut in matching pocket | 20 | 535 |
| Select the requested nut size | 5 | 143 |
| Bolt in matching bore | 9 | 265 |
| Stand bolt in tray | 3 | 101 |

Four retained scene pairs have two verified non-washer goals, different goal images and different executed actions. All siblings and retries preserve their source scene group. A stationary washer is allowed as clutter. The first release records its presence for 32 mixed-scene trajectories. Five two-nut trajectories have a null clutter flag in that manifest. The original generator, Git blob `6c9fb484ac104cc77bec9ea575c0a2cc1144ff00`, identifies the third object as a washer in three of those five and a nut in the other two.

## Load v1 from the team volume

Mount private Modal volume `reality-check-flux3-pilot` in environment `main`. The archive holds its manifest, report and all windows under `train/`. Use these immutable references.

- Receipt `datasets/expanded-native/no-washer-v1/receipts/5af4c9db360774c453d5e50b6f4fcb7eeae2e0ae538cd7e3d70aa017d360334e.json`.
- Archive `datasets/expanded-native/no-washer-v1/releases/65b7045ab9df100a7ac832e1c6211b3a0b68180ea3e797cd751a8f961f18c2ae.tar`.
- SHA-256 of `train/manifest.json` is `44ce459fdd90da2714d8e9ff6c73aafad97f2e83264fde03771bd461c5ebe125`.
- SHA-256 of `train/report.json` is `4d25b78db935d13908fc81ecf3f660f10716f4790bfcc2474701915beb90f397`.

In the learner container, verify the archive SHA against its filename and extract it to scratch. Pass the extracted `train/` alongside the existing independent validation reference to the existing loaders. The `training.transfer_fit_data.read([reference, train])` and `training.playground_fit.read_manifest([reference, train])` checks both read 1,589 rows, including 65 validation windows. The reference manifest SHA-256 is `c1106dd5ebef3a24600252a3186f9304519d82a9dd4bc70fc2f8e72af93af2bd`. The delivered archive contains the 1,044 selected training windows from v1.

For a Linux learner job with the volume mounted at `/volume`, these commands prepare the existing bank directly in its scratch space.

```sh
set -eu
bank=/volume/datasets/expanded-native/no-washer-v1
receipt="$bank/receipts/5af4c9db360774c453d5e50b6f4fcb7eeae2e0ae538cd7e3d70aa017d360334e.json"
echo "5af4c9db360774c453d5e50b6f4fcb7eeae2e0ae538cd7e3d70aa017d360334e  $receipt" | sha256sum -c -
archive="$bank/releases/65b7045ab9df100a7ac832e1c6211b3a0b68180ea3e797cd751a8f961f18c2ae.tar"
echo "65b7045ab9df100a7ac832e1c6211b3a0b68180ea3e797cd751a8f961f18c2ae  $archive" | sha256sum -c -
mkdir -p /scratch/no-washer-v1
tar -xf "$archive" -C /scratch/no-washer-v1
echo "44ce459fdd90da2714d8e9ff6c73aafad97f2e83264fde03771bd461c5ebe125  /scratch/no-washer-v1/train/manifest.json" | sha256sum -c -
```

Each NPZ preserves its source digest. It holds wrist, left and right RGB and the three corresponding goal views, measured pre-action joint state and aperture, and 16 applied commands at 20 Hz. Each command contains six joint-target increments in radians followed by absolute gripper opening. The manifest carries the original instruction, source frame and phase, parent and scene group. The report retains the raw trajectory digest, native success, release evidence, hold length, force peaks and non-target displacement. All 37 parents met at least six consecutive native hold steps. The maximum recorded 5 ms force peak was 149.964 N.

The source archive and shard identities remain in `manifest.json` under `source.input_releases` for raw-trace audit. The selector copies every available window for an eligible parent.

## Append-only release completion and learned-prefix correction

Three legacy clips stopped before the recorded gripper-open command. Their
missing terminal windows were freshly rendered on their original native
platforms and checked across all 948 replay steps. The added starts are bolt
parent `21860420` at frame 462, and M24 nut parents `21860203` at 223 and
`21860205` at 215. All three reach released, settled native six-step holds.
They retain existing parents and introduce no new scene membership.

The supplement's receipt is
`datasets/expanded-native/release-tail-v1/receipts/22b4e87320180a55f9c2bebc97c381085e0e3e715dbf8c5a322bc49946108310.json`.
Its archive is
`datasets/expanded-native/release-tail-v1/releases/f582b6c1a9931a3d6b654ba41e35d9cbd467aadd628328a3dec9dcbdbabc99ea.tar`.
Extract its `train/` separately and add that root alongside no-washer-v2.
Do not duplicate its rows by including the superseded `combined` metadata
revision; this final receipt identifies `combined-r2`.

The separately certified learner-visited correction supplies 22 further
windows from one new training parent. Its receipt is
`datasets/expanded-native/policy-correction-v1/receipts/4ae06c770c81b90147c647b8d1225941b69a0808cb64faa17f61e35caa4af59a.json`.
See [the correction recipe](../policy_correction/README.md). Both existing
loaders successfully read the frozen reference, no-washer-v2, this correction
and the three terminal windows together: **2,241 new training windows, 70 unique
trajectories, and 65 independent reference validation rows**. The reference
also contributes its existing 480 training windows; those are not counted as
new data here. Scene grouping and the original 201-parent baseline stay fixed.
