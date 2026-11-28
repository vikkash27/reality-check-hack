# RGB grounding by a development teacher

Across four previously unused MuJoCo layouts, a blind generalist model picked the correct loose nut and identified its posture on all eight requests. The requested size changed between M24 and M36 on each identical start. Six of the eight targets lay flat and two stood on edge. All eight predicted pixels landed directly on the visible target. C was the least confident posture decision. [Decisions and measurements](result.json)

This tests one component inspired by [Apple's agentic manipulation harness](https://apple-aiml-research.github.io/ml-amp/). A development teacher can inspect current and goal RGB, zoom or crop, and propose a source pixel and posture for verification before a training label is accepted. The teacher here was a fresh Codex agent with PIL access. It used visual comparison and enlarged source crops. There were no demonstrations, task-specific weights, simulator state or online calls from the participant. Apple's reference harness additionally uses depth and motion tools; this experiment used a single right-camera pair and produced no motion. The eight requests are four independent layouts and remain evaluation-only. Bright start/goal differences may make these examples particularly easy.

The evaluation owner froze [the split and pixel criterion](protocol.json) in cd070ab before generating the images. Each current and desired frame came from the pack via the participant encoder. The scorer used a separate segmentation mask, unknown to the teacher, and accepted a point within five pixels of the visible target. It scored settled posture against the part axis. The source-selection margin was zero distance on every example. [Public input fingerprints](public-inputs.json) · [Frozen answers](answers.json)

To reproduce, use the pack engine Python, OpenCV and the official SDK on PYTHONPATH. Export RC_ENGINE_DIR to the matching engine directory, run from the repository root, and use a new packet directory. The source generator is checksum-verified.

```sh
git show 70884103f7517f3aaa7dffef7d4887ca408d4c04:training/nut_perception/scenes.py > /tmp/amp-frozen-scenes.py
python -m evaluation.amp_teacher.grounding /tmp/amp-packet --scenes /tmp/amp-frozen-scenes.py
python -m evaluation.amp_teacher.grounding /tmp/amp-packet --predictions evaluation/amp_teacher/answers.json
```

A later teacher/student run should use independent training layouts, verify proposed labels in simulation, and evaluate whether using them changes the number of correct, released placements. FLUX weights were unchanged in this diagnostic. No Modal GPU was used.
