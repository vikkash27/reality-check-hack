# Isaac Sim on a Modal L40S

The pilot uses the published Isaac Sim 6.2.0 Linux AMD64 container. Kit starts headless on Vulkan and renders the participant pack’s M30×100 bolt on a support. The standalone Python worker converts the supplied 3,002-vertex, 6,000-face OBJ into an OpenUSD mesh in metres, applies 65 g mass and an approximate convex hull, and uses PhysX gravity. Each environment has its own 640×360 camera. The four-environment test copies the authored USD environment three times, offsets the environments by two metres, and attaches a separate Replicator RGB annotator to each camera. [NVIDIA container instructions](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_container.html) · [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)

The independent graphics prerequisite test confirmed an L40S with 46,068 MiB VRAM, NVIDIA driver 620.70.06, Vulkan 1.4.357, ray tracing pipeline/acceleration structure support, and successful NVIDIA EGL readback from four headless targets. The procedural shader microbenchmark measures the driver alone. Isaac camera throughput is measured with Kit, PhysX, the bolt, and CPU readback. [Graphics preflight](graphics.json)

## Measurements

| Camera environments | Synchronous scene steps | RGB frames | Wall seconds | Aggregate frames/s | Frames/s per environment | Sampled VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 30 | 1.708 | 17.57 | 17.57 | 2,451 MiB |
| 4 | 30 | 120 | 1.903 | 63.07 | 15.77 | 2,777 MiB |

Kit started in 40.49 seconds on the successful run. Board VRAM use was 4 MiB before startup. Timings cover synchronous Replicator capture at 640×360 and CPU array access after four warmup steps per configuration. The two configurations shared one Kit process. Four clones delivered 3.59× the aggregate frame rate in this short trial. This result measures one camera per environment. A production three-camera robot scene needs its own throughput test.

The bolt began 160 mm above the support; its final origin was approximately 19.66 mm above the support in each environment. The renderer captured 29 distinct first-camera hashes in 30 frames for one environment and 30 in 30 frames for four environments. The PNG below is the actual one-environment output. [Measured run](result.json) · [Captured frame](bolt.png)

![Isaac Sim camera view of the participant bolt settling on a support](bolt.png)

The GPU sandboxes collectively spanned 264.8 seconds from create requests through cleanup, including a short upload failure and one one-environment trial whose client interrupted capture while reading a fragmented PNG. The final launcher handles stream fragmentation and transfers the frame as a file. Estimated sandbox compute at workspace rates is **US$0.26**, excluding CPU image preparation. All allocations ended. The official image took 179 seconds to prepare on CPU. [Usage assumptions and per-run IDs](usage.json) · [Modal pricing](https://modal.com/pricing)

## Reproduce

Use an authenticated Modal client, the supplied participant fastener OBJ, and an output directory that does not exist. The explicit licence option represents the operator’s acceptance of NVIDIA’s terms. Optional data-collection consent is omitted.

```sh
python -m infra.modal.isaac_probe_sim --accept-nvidia-license \
  --gpu-timeout 260 --out /tmp/rc-isaac-sim-pilot
```

The launcher builds the 10.65 GB compressed image on CPU before requesting a GPU. The source and OBJ are copied into an ephemeral sandbox, which the launcher terminates when the run finishes. `--bolt` accepts another local path to the same supplied mesh. To run just the headless graphics prerequisites, use `python -m infra.modal.isaac_probe --out /tmp/rc-graphics.json`.

## Transfer to the competition cell

The tested scene contains the actual event fastener visual, a simplified support and an experimental collision hull. Its camera, lighting, friction, contacts and solver differ from the official cell. The remaining work includes importing the UR12e, 2F-140, fixture and calibration, reproducing commanded joint increments and absolute gripper targets, synchronising wrist/left/right cameras and goal photos, and checking placements against the official evaluator. Isaac Lab training or an Isaac Lab reinforcement learning environment was outside this pilot. The MuJoCo participant engine remains the scoring reference.

The bolt is derived from *SimReady Hardware* by Project Sim, converted and decimated by the Reality Check team and converted to USD at runtime for this test. [Project Sim source](https://huggingface.co/datasets/projectsim/simready-hardware) · [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/)
