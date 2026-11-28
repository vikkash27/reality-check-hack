# Public fixture image grounding

Give the candidate only [the blind packet](blind/packet.json) and the two JPEGs it names. Keep [the evaluator labels](labels.json) private until both responses are recorded. Score each JSON answer against the label for the matching filename.

The pair uses full right-camera frames from two public fixture resets. The smaller bolt appears on opposite sides of the larger bolt in the two frames. Both scenes place the bolts in the left half of the image. Room, fixture pose, lighting and clutter vary between resets. This pair tests recognition of relative bolt size and position on two selected still images.

The capture script uses the imported participant pack and an existing MuJoCo 4.0.1 environment. Run it from the repository root on macOS with CGL. It starts no HTTP server.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.local/contestant-pack/engine \
  MUJOCO_GL=cgl RC_RENDER_OFFSAMPLES=0 \
  "$ENGINE_PYTHON" evaluation/evidence/planners/grounding/capture.py
```
