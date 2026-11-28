# DEX-12 public washer release correction

**Keep the current champion.** On 12 predeclared public washer starts the frozen FLUX correction placed 11 washers, up from eight for the scripted controller. The zero-embedding intervention also placed 11. A strict RGB-only readout and a fixed training-mean correction each placed 12. These results do not justify collecting more of the same terminal-offset labels for FLUX.

| Release controller | Placed / 12 | Mean engine score | Recovered / lost vs stock |
|---|---:|---:|---:|
| Stock grey-kit script | 8 | 64.65 | — |
| FLUX wrist and proprioception | 11 | 89.70 | 3 / 0 |
| Same FLUX head, zero visual vector | 11 | 88.08 | 3 / 0 |
| Same FLUX head, seeded random visual vector | 10 | 82.84 | 2 / 0 |
| RGB wrist and proprioception | 12 | 96.88 | 4 / 0 |
| RGB wrist only | 12 | 96.87 | 4 / 0 |
| Fixed training-mean XY offset | 12 | 97.72 | 4 / 0 |

The fixed-offset control was added after the RGB result. Its offset is the unmodified mean training label, 1.11 and 11.32 mm in the controller's release-heading frame. On this panel a systematic release bias explains the placement gain without requiring visual input. FLUX missed 923107, whereas the zero control missed 923117. The visual input changes individual outcomes even though the counts tie.

Both FLUX and stock completed the two public bolt-to-tray and two bolt-and-nut fixture probes. Their four matched action traces were byte-identical. A second physical run replayed all 16 cases for stock, FLUX and the separately exported RGB-only participant. All 48 runs matched their reference applied-action hashes, scores and completions. The scorer recorded zero wrong seats, decoy/order violations or protective stops at any physics substep. [Independent replay](evidence/substep-audit.json) The exact matched resets, scores, joint commands, measured target increments and hashes are in [paired.json](evidence/paired.json).

## Frozen experiment

DEX-12, core learning lane, Codex. The human owner is the learning workstream under Vikkash's integration coordination. Input main was `bd8fc0ef4ffcdfeb3b4f5a3729683a3961aecfc3`. Changes are confined to `training/public_washer_correction/`. The seed protocol was pushed at `b4d7464`, with the four clean incoming training parents reserved at `7ac3927`. The incumbent was grey-kit `7dc723c6ce81fac35d72a179f6be42bc5663d0c3` with pack `60b22acaa2deda6b93b18d8af04e178f62a7c561` and calibration SHA-256 `a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060`.

The six pilot training washers all lifted 191–197 mm. Three missed the tray after transport by 29–44 mm according to the scorer. This froze the experiment at the first release observation. Targets are the baseline terminal tray-to-washer XY displacement expressed as tray centre minus washer centre and rotated into the release heading, bounded to a 30 mm radius. Successful parents get a zero target. The predictor sees one public wrist JPEG, measured gripper opening and the wrist heading selected by the baseline. Simulator part poses and terminal outcomes enter the training labels and evaluator only.

The head shifts the executor's tray waypoint before the stock IK generates the first descent command. The same target carries through opening and retreat. Head and baseline share the grasp, heights, gripper schedule, IK and action limits. Every physical test case used a fresh reset. The baseline and all arms received identical decision JPEGs on all 12 washers. Earlier sealed banks and the incoming curriculum holdout supplied zero training parents.

Training covered 34 independent parent layouts. Six came from pilot100, four from the incoming curriculum's train split, and 24 were collected prospectively on the local native simulator. The external ten reproduced every archived applied-action byte, state hash and release wrist JPEG. A room lookup error on three initial pilot reruns was corrected from their archived metadata before admission. The 34 labels contain 21 successes and 13 misses. All hashes for the admitted images, maps, labels and frozen heads are in [frozen.json](evidence/frozen.json).

## What reached the arm

FLUX.3 Action's pretrained KinoVAE used revision `d540a6a8034004c43eb81758d2ca6ab645882126`. The encoder's weight file SHA-256 is `db1c3211548371cf42c7230d52b5a99df5072f246d6bdfdc8fee99208ef58f01`. The Mac path runs the complete frozen encoder, including its output projection and latent normalization. A portable PyTorch single-frame neighbourhood attention operation replaces the CUDA-only kernel. Its boundary behaviour was checked against dense masked attention. Numeric parity with CUDA on these frames is unmeasured.

Each 640×360 wrist JPEG is edge-padded to 640×384. A 12×20×96 latent map is pooled to 3×5×96. The ridge readout has 1,443 inputs and two metre-valued outputs. Random ablation substitutes Gaussian input with that frame's mean and standard deviation using a deterministic JPEG-derived seed. The strict RGB head takes a 20×12 RGB reduction with the three state inputs fixed to zero. Its classical executor still uses public proprioception. Independent refitting reproduced all three head files and the frozen dataset manifest byte for byte.

On two identical forks of training seed 861401 at step 168, substituting only another training wrist JPEG moved the prediction from (12.04, 24.30) to (0.93, 6.92) mm. The simulator applied a different joint-target increment, with a largest difference of 0.001268 rad. The proposed and applied commands are saved in [wrist-intervention.json](evidence/wrist-intervention.json).

A local M4 Pro GPU served the actual FLUX encoder and frozen readout over the organiser SDK. The 29-call public replay through release at step 168 took 5.26 seconds cumulative HTTP, including 4.59 seconds on the release call. Startup took 2.99 seconds. The earlier 28 responses matched the scripted first rows, and the release row matched the physical FLUX rollout's proposed row exactly. An initial HTTP attempt timed out during contention. The successful retry used one Torch and one OpenCV CPU thread and a 90-second per-call cap. These timings cover the replay prefix only. The physical comparison reused content-addressed maps only after matching the exact release JPEG. [HTTP receipt](evidence/http.json)

One Modal RTX PRO 6000 sandbox was allocated. It exited on a missing encoder wrapper before inference. Modal reported 1.25 seconds of allocation and 0.0 metered GPU seconds. The driver now includes the pinned wrapper and encoder sources explicitly. That repair has not been run on a second sandbox. The successful extraction and HTTP replay used the local Mac, with one saved map per distinct frame. CUDA deployment, hidden tasks and hardware remain unverified. [Resource meter](evidence/usage.json)

## Handoff

The model decision is **reject FLUX promotion**. The strict RGB research export reproduces the stock Git tree with an isolated washer release hook and its exact small head. Two independent builds yielded the same file inventory SHA-256, `35c4d636c863ed2dd0d0548c2368a2a1fddf5b08bfdaf9ea7fb47afe2acbe682`. It passed the local official self-test, 10/10. [Self-test output](evidence/rgb-selftest.txt) It is a comparison candidate for the integration owner. The train-mean offset merits an independent prospective comparison before any release choice. No official submission was made.

Runtime dependencies for the incumbent were untouched. The research run used local MuJoCo 4.0.1, a standalone native-engine environment and a separate PyTorch 2.11 MPS environment with safetensors 0.8.0. Experiment files are in the shared checkout under `.local/dex12-public-washer-v2/`. The exact RGB bundle is `rgb-export/{source,weights}`. The 16.7 MB private reproduction archive includes the three heads, dataset admission hashes, all 46 maps, the JPEGs, HTTP replay prefix and the deterministic RGB export. A fresh Modal Volume readback matched SHA-256 `5ebd3aa4f352bfecc5a055612eae468e8fdaa06200a8361e8b934bdc5beba5a5`. [Volume name and immutable path](evidence/reproduction.json)

To reproduce the CPU check from the worker checkout with the shared artifacts mounted, point `PYTHONPATH` at the stock source, organiser SDK and compatible OpenCV. Set `RC_ENGINE_DIR` to the pinned participant engine, `RC_WEIGHTS_DIR` to the stock calibration directory and `WOUTPUT` to the shared artifact directory. The portable encoder additionally needs the pinned flux_action source on its import path.

```sh
python -m unittest discover -s training/public_washer_correction -v
python -m training.public_washer_correction.report "$WOUTPUT" /tmp/washer-paired.json
python -m training.public_washer_correction.export /tmp/washer-rgb-export "$WOUTPUT" "$RC_WEIGHTS_DIR"
```

The per-mode native runner is `python -m training.public_washer_correction.panel ROOT MODE --groups washer_test bolt_test fixture_test`. Run `scripted` first to collect the release frames and training labels. The fixed case list and room names are in [protocol.json](protocol.json). The focused physical test requires the frozen local artifacts. The neighbourhood attention test requires the Torch environment. The repository scaffold also passed 251 tests with 29 optional skips.
