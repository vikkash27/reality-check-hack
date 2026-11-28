# Run 88 release and FLUX evidence

Vikkash coordinates the team submission slot. Kazy owns scripted release review. The official Run 88 used code `0e7093872f5d566e50d3d9917dfa797b77c45910` and `Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127`. It scored 14.52 with five public placements and zero on each hidden task. At the same public means, a hidden average of 87.30 would bring the total to 80. [Official record](official-run-88.json)

## Frozen comparisons

All comparisons used the supplied portal pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`. The handoff is pinned at `fe715440f211271b6cbacc51aa0d691f778d4bcd`. The grey-kit candidate is pinned at `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`. All three use the same five publicly downloaded Hugging Face files. Each package passed the ten organiser self-tests in the offline AMD64 v13 runtime on RTX PRO 6000. [Verified model bytes](hf-pins.json) · [Runtime, startup, image digest and matched reset hashes](runtime.json)

| Test | Run 88 | Handoff | Grey-kit candidate |
|---|---:|---:|---:|
| Native tray, 32 seeds | 15/32 | 19/32 | 19/32 |
| Native fixture, same 32 seeds | 23/32 | 30/32 | 30/32 |
| AMD64 HTTP tray, four independent seeds | 2/4 | 2/4 | 2/4 |
| AMD64 HTTP fixture, same four seeds | 3/4 | 3/4 | 3/4 |

The 64-case panel gained eleven placements with zero losses versus Run 88. The eight-case official practice client showed two partial-score gains and unchanged completion. Both measured an episode to success, protective stop or 1,200 steps. No protective stops occurred on these two panels for the kit candidate. Matched pairs share initial physics and six camera hashes. The eight HTTP starts used the team's 60-second cumulative request gate. The native panel used direct participant calls. [Native pairs](kit-native.json) · [HTTP pairs](kit-amd64.json) · [Seed protocol](native-protocol.json)

For independent reproduction, use the two scripts in `infra/modal/run88`. Supply the portal ZIP and handoff ZIP, a local directory containing the five verified weights, and an unused output directory. Run `qualify.py --help` for the parameters. Select the full grey-kit Git commit with `--candidate-commit`; omitting this option tests the exact handoff export. For native evaluation run `native_screen.py` in separate processes per participant and public task with the project root, SDK and OpenCV on the Python path. Use `compare.py amd64 INPUT OUTPUT` or `compare.py native INPUT OUTPUT` to validate the full paired panel.

## What the learned policy has demonstrated

The first specialist used native frozen FLUX.3 Action features and trained 8,102 parameters to select short action sequences from two grey-bolt demonstrations. It reproduced both seen placements. On three held-out starts the teacher placed 3/3, Run 88 placed 1/3 and the student placed 0/3. The student never contacted the target on any of the three. Its gripper first closed at steps 12, 42 and 0, against teacher steps 78, 103 and 102. The student's last trial stopped at the left safety plane. This is the reason for keeping the learned candidate out of the release. [Training report and first divergence](https://github.com/vikkash27/reality-check-hack/tree/f0a86ebabfac2bdbffa85ff7713dfc09117b2754/training/evidence/fastener-phase-ace7ebde2ec9)

## Data and generalisation

The pilot attempted 100 independent grey-kit layouts on four rooms. It preserved rejected attempts and grouped all counterfactuals and retries with the original parent. Verified successful trajectories from 50 parents furnished 2,775 training windows and 1,036 validation windows. The one assisted missed-grasp recovery furnished 26 windows starting after the corrective retry. The matched nut/washer alternative changes instruction and goal together. Its entire parent is in validation. [Coverage, data hashes and private Modal artifact location](data-pilot.json) · [Split audit](window-audit.json) · [Predeclared new parents](data-seeds.json)

The event kit has three bolts (M16, M24, M30), six nuts (M12, M16, M20, M24, M30, M36) and four washers (M12, M16, M20, M33). Placement targets include a tray, three bores and three hex pockets. The archive has no dedicated hand-tool mesh. The cosmetic threads and filled nut collision hull do not support a physically verified threading label. The public hardware catalogue and the separate Project Sim general assets catalogue have different inventories. The latter offers wrenches and pliers for independent lab use. [Organiser rules](../../../docs/competition/contestants/RULES.md) · [Pinned hardware source](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a) · [Separate Project Sim catalogue](https://huggingface.co/datasets/projectsim/simready-assets/tree/88e8b69c9e1b62ec471cdb60cea1161209b88bc2)

The Rerun record for the success/failure review is `kit-replay-review.rrd` in the same Modal volume directory as the training archive. Both records can be downloaded by the team with `modal volume get`. The reproduction archive holds the 100-layout collector, camera observations, trajectories and outcomes. [Replay diagnosis](replay-review.md)

## Release decision

The grey-kit revision is a measured classical challenger. The two-demo FLUX checkpoint stays experimental. Confirm the live team cooldown and the release owner's pins on the portal before acceptance. The leader records the official ID, timestamp and six task scores after a run. Practice scores and the estimated hidden mean required for 80 are separate from official scores.

## Sealed stock-kit transfer

The evaluator froze 11 fresh parent layouts and both participant revisions before running 13 physical cases. Two extra cases changed a goal or paraphrased an instruction within a parent. Seven event geometries served as targets and the other six as distractors. Each sibling stays with its original parent for scoring.

| Authored family | Run 88 | Grey-kit candidate |
|---|---:|---:|
| Nut pocket | 0/5 | 4/5 |
| Bolt insertion | 1/3 | 1/3 |
| Tray | 0/4 | 0/4 |
| Ordered placement | 0/1 | 0/1 |
| All siblings successful, per parent | 1/11 | 3/11 |

Neither participant hit a protective stop or touched a decoy. The challenger grounded the correct M24 and pocket on one matched alternative but misclassified the flat nut's posture and failed to acquire it. These authored episodes use the stock current-pack engine and parts, with anonymous episode/task identifiers at the policy boundary. [Protocol](sealed-kit-protocol.json) · [Results](sealed-kit-summary.json)

A separate development cohort tested M24 and M36 pocket placements from 12 identical starts with M12 nuts and M16 washers as distractors. The candidate placed 8/12 M36 and 0/12 M24. Eight replay-verified M36 trajectories furnished 325 development windows. Keep these out of any independent evaluation of a later fit that consumes them. [Data and failure breakdown](size-training-pilot.json)

The [original 64 native pairs](native-reset-pairs/) include the reset state and the six current/goal JPEG digests for both arms. All 64 matched exactly.
