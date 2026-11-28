# Non-washer manipulation curriculum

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

## Load from the team volume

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

The source archive and shard identities remain in `manifest.json` under `source.input_releases` for raw-trace audit. The selector copies every available window for an eligible parent. Some original v1 clips end before release, so the parent’s terminal outcome comes from the full archived trajectory.
