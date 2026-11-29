# G1 SmolVLA

## Task

G1 starts at integration commit `e1648d03cbc4a7f2064ee17f354805fed6b4633a`. The lane owns `training/modular_smolvla/`, `policy/backends/smolvla.py` and this handoff. The owner is Vikkash Sureshkumar, with Codex on core implementation. The lane cap is $185, inclusive of smoke runs and both training snapshots. H100 allocation is requested only for bounded smoke or eligible training. The local smoke input is excluded from all candidate initialization, production metrics, and promotion.

## Verified data mapping

The LeRobot 0.7.0 derivative validates every source command against a hash-pinned provenance row, reconstructs applied increments from signed target history as a cross-check, and replaces only the seven-channel `action` column and associated statistics. Joint labels are six applied commanded-target increments in rad, followed by absolute gripper opening. Normalization uses training rows only. Six RGB streams remain wrist, left, right, followed by the same three goal roles. Inputs include measured joint position and gripper plus instruction under `task`.

C's 256-frame native demonstration passed the actual LeRobot v3 readback. All 256 seven-channel labels match recorded applied commands exactly as float32. At frames 0, 128 and 255, all 18 sampled camera views were pixel-identical and state and instruction were unchanged. Predict-32 action windows and episode-tail padding matched recorded actions. The maximum applied joint increment is 0.021931799 rad.

- Source train manifest SHA-256 `750d1084ffa768d31a678bafb1b8f7dab27e82689080065e2798112c79e0e6b5`
- Source conversion SHA-256 `25ef593433dd63e53b7d786414578346877fb02d8d6d7817603549411f823a20`
- Derived action parquet SHA-256 `2dadcbb5b29a8bca40a21bbf8476752c1e5b23cc4e02e417411a40164141f364`
- Derived stats SHA-256 `9a9fe5baf50024dbd059d0edae9098e1de6bc5d446f4485c28d8b4a26f1a52b5`
- Derived Modal input `rc-data:/g1-smolvla-pilot-native-increment-20261129-v1`

## Modal job ledger

- GPU smoke v1 `ap-McaK2CrW2JCz1Ty8E4yGFQ`, call `fc-01M8JEDWBP2YKYKKYC6PMNC983`, code `b99316a102f86c9f4546eddee8843a7537f1a950`. Queued at 01:24:02 GMT and obtained four H100 80 GB GPUs at 01:26:59 GMT. CPU/GPU runtime verified LeRobot 0.7.0 and Torch 2.14.1+cu130. The initial process used the absolute source labels for pipeline shape only. The network-blocked container's standalone c10d endpoint selected hostname `modal`, which repeatedly failed DNS. No optimizer or loss observed. After the 120-second local deadline the provider call was still pending. The operator cancelled that exact call and verified zero live tasks before retry. Provider app stopped at 01:31:05. The interval from receipt start to app stop is about 4m06s or $1.08 at the H100 rate, plus CPU and memory. This is an upper-bound reservation, pending metering. The receipt and trainer log are under `rc-data:/training/g1-smolvla/native-smoke-v1-20261129-g1/`.
- Supplemental CPU smoke `ap-ZunF5K4MDNfrpUChzq3xAR`, call `fc-01M8JEPSHK6PX6DYZ4XB88CVNT`, code `45b3e2ec4bfece58c28ddaf18232791a8ea13aba`. Queued at 01:28 GMT. One actual LeRobot step followed by export and local-weight reload, bounded to a seven-minute CPU task. Receipt under `rc-data:/training/g1-smolvla/native-smoke-cpu-v1-20261129-g1/`. This supplements four-GPU BF16 verification.

- GPU smoke v2 `ap-lrgXhz4C4FkGCY9GoiLsG6`, call `fc-01M8JES6YCZRDJ9T3555Q3XQEZ`, code `45b3e2ec4bfece58c28ddaf18232791a8ea13aba`. Queued at 01:30:14 GMT. Uses the isolated increment derivative and static loopback rendezvous on one node. Four H100s, train process cap 120 seconds and 5 optimizer steps, world batch 8. Receipt under `rc-data:/training/g1-smolvla/native-smoke-v2-20261129-g1/`. Last observed state at 01:31 GMT was queued, zero running containers, no step measurements or stable ETA yet.

 Both training and inference use the organiser's v13 image, digest `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. Base is `lerobot/smolvla_base@5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`. The bundled SmolVLM processor is `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@4cde9d208e19519c36917aa170fffc7e381aa0ad`. Both staged source assets are Apache 2.0. Only the action expert and state projection fine-tune. Predict 32, serve 16, six views resized to 256×256 with aspect padding, BF16 on H100. Use the lane entry point `policy.backends.smolvla:SmolVLAEventPolicy` when packaging an isolated candidate for the organiser self-test.

## Production prerequisites

F owns the source Volume `rc-modular-demos-20261129-f1`. The launcher accepts a source Volume override through `G1_DATASET_VOLUME`. Prepare the train-only action derivative on CPUs as soon as F confirms the frozen 1,000 accepted snapshot and manifest digest. Train on the derivative with the source videos mounted read-only. Repeat from the immutable 3,000 accepted snapshot after verifying current spend. Every launch uses a distinct run directory and stores its source, dataset, base, policy image and runtime pins.

Production steps and ETA depend on measured throughput. For each bounded run the GPU rate is $15.80 per hour plus CPU and memory. The hard infrastructure timeout is six hours. The default training process limit is one hour and the launcher accepts an upper limit of two hours per attempt. Checkpoint at least every estimated epoch, or every 200 steps when that is sooner. A verified numbered checkpoint includes the safetensors weights, optimizer and random-state payloads, scheduler and train configuration. Each is committed with its own receipt. A resumed production attempt uses a fresh output path and the last verified committed optimizer step, with bound dataset, model, runtime and batch pins. Closed-loop public and held-out results are pending. G1 requires positive paired held-out improvement and at least 6/8 public successes before promotion.

Acceptance commands are the actual LeRobot dataset replay, detached four-H100 BF16 smoke, offline SDK smoke and organiser self-test once the intended checkpoint exists. The integrated `make check` contract portion passed. The host's unrelated baseline unit suite hit five OpenCV errors due to a missing Homebrew `libx265.215.dylib`.

## 01:33 GMT retry and durability

The v2 GPU attempt was waiting for H100 capacity. The CPU v1 run exposed an import error common to both launches, `IndexError(2)` resolving the local repository from Modal's remote `/root/launch.py`. The two affected calls were cancelled by exact ID. There were no optimizer steps or check-point outputs in either attempt. Code `40116faa899951bcd88b28fa0905f6180174345f` confines mount construction to the launch host. A local simulation of off-host import passed.

- GPU smoke v3 `ap-Teg4q7p4N2b8c8MozIdVyQ`, call `fc-01M8JEYNXRKKDVA36NJXXH4WWE`. Detached at approximately 01:33 GMT using the increment pilot. Five steps, global batch 8, zero DataLoader worker processes inside this bounded smoke. Receipt under `rc-data:/training/g1-smolvla/native-smoke-v3-20261129-g1/`.
- CPU smoke v2 `ap-20JZO63NuTgE3oi00z0KUX`, call `fc-01M8JEYPARV72JQJNXGJ7X12HB`. Detached at approximately 01:33 GMT to perform one real optimizer step and warm an exported snapshot with network blocked. Receipt under `rc-data:/training/g1-smolvla/native-smoke-cpu-v2-20261129-g1/`.

A local safetensors fixture verified discovery of a numbered optimizer checkpoint, receipt contents, source hash rejection, and construction of the resume configuration path. These checks verify the guard logic. A real trainer resume measurement remains pending.

## 01:38 GMT exact liveness

The five-minute check at 01:38:15 GMT found GPU v3 still detached and waiting for four co-located H100 GPUs, zero active tasks. The most recent scheduler logs were at 01:34:23 and 01:35:12 GMT. There is no GPU start receipt or optimizer metric and the provider gave no start ETA. The campaign has one intended GPU request. GPU v1 stopped at 01:31:05. The operator explicitly stopped the superseded GPU v2 and CPU v1 apps at 01:36:28, with zero running tasks in each.

CPU v2 reached the actual LeRobot invocation but stopped in configuration parsing. Draccus interpreted the CLI value `--accelerator.mixed_precision=no` as the string `'False'`. Omit the CPU flag to use the upstream `no` default. A local test on LeRobot 0.7.0 verified both the default CPU precision and explicit BF16 GPU mode. The CPU call result was terminal `RuntimeError: CPU CLI exited 1`. The persisted logs are `rc-data:/training/g1-smolvla/native-smoke-cpu-v2-20261129-g1/train.log`.

F inspected state still contains only pilot/collection directories. No production run was triggered. The latest verified source is published on branch `learning/smolvla-g1`.

## 01:39 GMT F release pin and recovery

F's detached production root is `fc-01M8JF8R2ZP7ADTZKRB3JP6G8P`. Its planned train source is `rc-modular-demos-20261129-f1:/snapshots/f-demo-production-20261129-0139/accepted-1000/dataset/READY.json`. F confirmed there was no READY receipt yet. The CPU preprocessor checks the READY file against the conversion and train provenance hashes and verifies zero held-out combinations, reserved evaluation seeds, and office rooms. It records F's source input, READY and conversion pins before committing the derivative. Run the equivalent preparation for the 3,000 release only after its own READY.

CPU v3 `ap-gS2cFH8QUDKOdMfw3ADl66`, call `fc-01M8JF97CFQKYRNH7MMNTFK48N`, launched at approximately 01:39 GMT from `1e98fa47626f31c76971dd21ad9e3caa0ea5a797`. It relies on the verified upstream CPU precision default. GPU v3 stays on its existing BF16 call. If that four-GPU job reaches allocation and stalls in DDP again, stop that exact attempt before switching to the implemented single H100 BF16 route. The single-device route keeps predict-32 and serve-16 and costs $3.95 per GPU-hour plus CPU and memory.

## 01:46 GMT verified BF16 training smoke

The parent switched G1 to one H100 after four-H100 v3 stayed in the capacity queue. That superseded application had zero running tasks and was explicitly stopped before launching the single-device attempt. Its latest queue log was at 01:40:42 GMT. The first single-GPU client attempt `ap-MIgYh9HJntfgKsFiFtD7yA` spawned no function because the entered code pin was incomplete. The successful retry resolved the full SHA from Git.

- Successful single-H100 app `ap-XCttcAS0F5xQ0MyjoXrfZ9`, call `fc-01M8JFM5T20Y7D7ZFW4WN6NVG7`, code `a5aba169709697501bace92193384ac6439c91a5`. Work started at 01:45:13 GMT. Provider receipt completed with exit code 0 and optimizer step 5 at 01:46:25 GMT. Model loss by step was 2.835, 3.097, 1.307, 0.808 and 1.055. Steps 2 through 5 took 0.938 to 0.977 seconds each at global batch 8, with logged peak 2.79 GB. Initial setup before step 1 was about 50 seconds.
- Immutable trainer checkpoint `rc-data:/training/g1-smolvla/native-smoke-single-v1b-20261129-g1/output/checkpoints/000005/`. Its commit receipt verified model weights, optimizer, RNG, scheduler, and training config. Model and optimizer payloads were respectively 1,197,789,256 and 412,659,164 bytes. Job receipt and full `train.log` are under the same run directory. Measured receipt interval 68.97 seconds gives about $0.076 GPU cost, plus startup time, CPU, and memory.
- CPU v3 completed one real optimizer update on the same isolated 256-frame data, loss 2.608, step time 34.95 seconds. Model checkpoint `rc-data:/training/g1-smolvla/native-smoke-cpu-v3-20261129-g1/output/checkpoints/000001/`. Its bundled offline reload failed after training because the exported preprocessor declared a relative `tokenizer` artifact omitted by the exporter. The repaired exporter preserves every declared relative processor artifact and uses the saved tokenizer. No need to repeat the CPU fit.

The smoke's steady training rate is about 1.05 optimizer steps per second, or 8.4 samples per second. That gives a rough first 200-step checkpoint estimate of four minutes after allocation. A fixed 10,000-step run would take about 2h38m at this pilot rate. F's video-backed stream and production loader workers differ, so measure the production rate before using that projection. At a one-hour cap the pilot-rate estimate is approximately 3,700 updates before adjustment for checkpoints and production I/O.

Both smoke checkpoints remain excluded from production. Production is awaiting F's certified 1,000 and 3,000 datasets and any trained promotion requires matched held-out and public practice outcomes.

## 01:50 GMT offline proof and production status

The independent network-blocked v13 probe `ap-WXrudWpdzAx2jzCWkOxnQf`, call `fc-01M8JFRP6AB5D8ZGPZY0APK2Z3`, re-exported the exact single-H100 step-5 checkpoint and successfully loaded it from local weights on CPU. Its subprocess completed with two valid 16-action chunks and an identical repeated response. Load was 21.407 seconds, first action took 1.841 seconds and the next distinct action took 1.802 seconds including the repeated-call check. CPU peak RSS was 7,611,292 KiB. Model manifest SHA-256 `572162b39f62a82a2f44b273e76d6bf71dfa8c0776372215e7b718204f22c038`.

The Modal wrapper subsequently failed to decode stdout as JSON because LeRobot prepended a status line. The report was recovered from the persisted bytes and is linked below. The launcher now sends runtime metrics to a dedicated file. No second cloud run was needed. These timings measure the offline CPU smoke. Judged GPU request latency and closed-loop outcomes still require measurement.

- [Recovered runtime report with raw-byte digest](evidence/offline-v13-smoke-report.json)
- Actual trained proof output `rc-data:/smoke-proofs/g1-smolvla/single-v1b-step5-runtime-v1`
- Four-GPU v3 was stopped after remaining unallocated. The completed single-H100 smoke holds no GPU reservation.
- F production progress around 01:49 was 399 attempted, 54 accepted and 245 unsupported, with 200 active. The 1,000 and 3,000 READY receipts were absent.
- Parent priority is perception, then single-H100 ACT production, then single-H100 SmolVLA. No new G1 cloud work is queued. The train pipeline, portable export, and conditional production launcher are ready. The certified F data and parent allocation order gate the full train run.

## 01:53 GMT export guard and hold

The release exporter checks the trainer receipt and checkpoint commit record before it starts an export worker. The receipt must describe successful single-H100 training, exit 0 and a numbered committed optimizer step for the same immutable manifest. The worker verifies the model, optimizer, RNG, scheduler and configuration files, then requires a complete offline action report for the exact staged export digest. It publishes a new directory containing READY atomically after those checks. Existing release files are preserved. Missing or invalid receipts, incomplete checkpoints, failed runtime checks and previously used destinations skip publication. A timed-out training attempt remains resumable from its committed state. It needs a successful continuation before release export.

Five local tests passed with `python3 -m unittest training.modular_smolvla.test_export -v`, including empty, whitespace and failed inputs, valid checkpoint and runtime reports, and preservation of a previous READY and model. No new cloud job was launched for this guard.

At 01:52:37 GMT all G1 compute was stopped with zero live tasks. Superseded four-H100 applications stopped at 01:31:05, 01:36:28 and 01:44:09, the completed single-H100 training app at 01:48:00, and the offline CPU proof app at 01:49:57. G1 made no workspace billing or plan changes. Production remains single-H100 at F's 1,000 and 3,000 accepted thresholds and follows the parent's sequence of main perception, fast v0, and single-H100 ACT.

If an eligible production single-H100 call waits longer than five minutes for device allocation, stop that exact superseded call and verify it has no live task. Choose a fresh run ID with `--single-gpu --gpu-kind L4` or `--single-gpu --gpu-kind A10`. The Modal selector for A10G is `A10`. Keep the same F derivative, action schema, BF16 setting and checkpoint topology. If a prior single-device attempt already committed an optimizer checkpoint, use `--resume-run` to preserve it. On November 29 the read-only Modal rate endpoint showed H100 $3.95/h, L4 $0.80/h and A10G $1.10/h, plus CPU and memory. The run receipt records both the requested selector and the GPU name read from CUDA. No fallback compute was started.
