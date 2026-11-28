# Current-pack close, lift and hold contact probe

The native and PhysX runs both retained the 64.53 g public bolt through a two-second hold. Native relative slip was **0.094 mm** and PhysX slip was **0.677 mm**. PhysX ended **0.906 mm** from the native object position. Peak forces differ substantially. Native total pad contact-wrench peaks were **44.97 and 44.53 N**, while PhysX normal-force peaks were **519.46 and 526.55 N**. These measurements fail the contact-force parity gate. The accepted action-label count is zero. [Measurements](contact-v1.json)

## Native contact check

The existing native bolt teacher ran the current participant pack `60b22acaa2deda6b93b18d8af04e178f62a7c561` on fresh seed `8625200` in workshop. It closed, lifted and held the bolt, then stopped before tray transfer. The protocol contains 160 close samples, 410 lift samples and 400 hold samples at the native 5 ms physics timestep. Maximum lift was 141.57 mm. Bilateral pad contact occurred in 900 of 970 samples and all 400 hold samples. The native task scorer remained at zero because this diagnostic ended with the object held above the table.

## PhysX contact check

The converter copied the compiled current-pack collision geometry, including actual UR12e arm, Robotiq 2F-140 links and pads, fixture, table and bolt. The USD contains 24 rigid bodies and 323 colliders. The robot body poses follow the measured native trajectory at 200 Hz while the bolt remains a dynamic rigid body with the source mass and inertia. Static and dynamic sliding friction use the source coefficient. PhysX uses explicit 1 mm contact offsets and zero rest offset. MuJoCo torsion, rolling friction, soft-contact settings and robot servo compliance have no validated PhysX equivalent in this probe.

The 970-step PhysX run reached 141.22 mm maximum lift and maintained bilateral contact in 901 samples and all 400 hold samples. Force definitions differ slightly. Native sums each pad-to-target contact wrench magnitude, including friction, while the PhysX matrix supplies the net normal force. PhysX peaks exceed the native total-force upper bound by more than eleven times. This discrepancy precludes an equivalence claim even though the object remains held.

The first two sandboxes failed at default-stage tensor attachment. The successful worker uses the documented explicit stage attachment and passes that stage ID into the tensor view. All three receipts and usage are retained. [NVIDIA simulation control API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/110.0/dev_guide/simulation_control/simulation_control.html) · [Resource receipts](contact-usage-v1.json)

## Isaac Lab packaging check

The base Isaac Sim 6.2 container has no installed `isaaclab` module. NVIDIA documents Isaac Sim 6.2 with Isaac Lab 3.0 and supplies a prebuilt `nvcr.io/nvidia/isaac-lab:3.0.0` image. The public AMD64 manifest resolves to `sha256:88f1d5c1b588299897eeddc5c7f6376d11d1bfb8224896ae288ea13bf6e8f1e2`. Its CPU preflight confirmed Python 3.12.14, Torch 2.11.0+cu130, Warp 1.17.0 and NumPy 2.5.1. The image's `isaaclab` package metadata reports version 28.0.0, preserved in the receipt. [NVIDIA compatibility matrix](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/compatibility.html) · [Pinned Lab installation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)

The final run completed all 970 steps through an actual `isaaclab.sim.SimulationContext`, with CPU PhysX inside the allocated L40S sandbox. It retained the bolt at 141.34 mm final lift, with 0.079 mm final relative slip and 0.213 mm maximum relative slip during the hold. Its final position was 0.938 mm from native. The raw pad-force view returned zero throughout. Lab force and bilateral-contact telemetry remain unvalidated, and those zeros cannot establish contact absence or force parity. This run accepts zero action labels. [Lab retention comparison](contact-lab-comparison-v1.json) · [Framework and package receipts](contact-lab-v1.json)

Three preceding Lab requests exposed launcher gaps before producing contact measurements. Lab 3.0 replaced `--headless` with visualizer selection, the prebuilt image requires its supplied `./isaaclab.sh -p` wrapper to activate Isaac Sim correctly, and a NumPy tensor view cannot use the GPU physics pipeline. CPU activation tests verified the wrapper before the final allocation. The current launcher uses `--visualizer none --device cpu` and the same immutable trace. The GPU Lab SimulationContext also initialized successfully before its NumPy-view rejection. GPU physics contact replay still needs a Torch tensor frontend qualification.

The current export has zero articulation roots. The native scene contains fourteen robot hinge joints and five coupling/equality constraints, plus five free-part joints. A Lab runtime can step the prescribed-body contact probe, but importing the coupled gripper articulation, actuator transmission and servo dynamics remains a separate acceptance task.

## Reproduce

Use the current engine environment with MuJoCo 4.0.1, NumPy 2.4.6, Pillow and OpenUSD 25.11. Set `PACK` to the extracted current organiser pack, `PY` to that environment, `MODAL_PY` to the authenticated Modal Python, and `RUN` to an absolute fresh directory.

```sh
MOD=data_pipeline.isaac_fasteners
"$PY" -m "$MOD.contact_prepare" --engine "$PACK/engine" --out "$RUN/native"
"$MODAL_PY" -m "$MOD.contact_launch" --pack "$RUN/native" --out "$RUN/physx"
"$MODAL_PY" -m "$MOD.contact_usage" "$RUN/physx/run.json"
"$PY" -m "$MOD.contact_compare" "$RUN/native/trace.json" "$RUN/physx" "$RUN/comparison.json"
"$MODAL_PY" -m "$MOD.contact_lab" preflight --out "$RUN/lab-preflight"
"$MODAL_PY" -m "$MOD.contact_lab" run --pack "$RUN/native" --out "$RUN/lab"
```

## Handoff and resource envelope

The human owner is Vikkash, with this work in the core simulation/data lane. Source scope is `data_pipeline/isaac_fasteners/contact*`. Inputs use `f9b931e`. All large scene/trace/log artifacts live under `.local/isaac-fasteners/contacts-v1/`. The native trace and collision USD are hash-pinned in the receipt. Policy code, releases and submissions belong to their existing owners.

Vikkash requests active use of the team's existing Modal credits for ambitious parallel Isaac Sim and Isaac Lab work during this hackathon. He reports approximately $2,500 in credits. The live billing summary before launch showed $15.4243 metered and $0 billed, with $15.38 credited. This task avoids paid overage and external fees. The current cross-lane envelope is at most three concurrent job requests, two renderer requests and one contact or Lab request, with only one contact/Lab sandbox at a time and a 600-second hard timeout per GPU sandbox. The Lab CPU image build has a 480-second cap and its preflight sandbox a 90-second cap.

The seven GPU allocations and four CPU preflights used **178.0052 L40S GPU-seconds**, 1,076.031 CPU-core-seconds and 5,712.166 GiB-seconds according to provider records, estimated at **$0.1769** under the workspace's current sandbox rates. This sandbox-resource estimate excludes image build and transfer. Queue time is excluded from those resource units. The actual device was an NVIDIA L40S with driver 620.70.06. Startup for the successful direct PhysX run took 39.92 s and simulation completed at 45.15 s from worker entry. The final Lab run used 14.000 GPU-seconds. A post-run workspace billing summary showed $19.4029 metered and $0 billed across all chats, with $19.28 credited. Every contact/Lab sandbox was terminated. [Per-attempt IDs and actual usage](contact-usage-v1.json)

The next ready contact task is to reproduce the native closed-loop gripper's joint coupling and actuator/compliance behaviour in the Lab asset before any action-data collection. The force discrepancy above supplies a measurable acceptance target.
