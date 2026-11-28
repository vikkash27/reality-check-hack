# Attribution and provenance

This package is the team's scripted camera/IK controller for Reality Check.
Its baseline controller source is the team's revision
`b875c3463ba0c9daad6aa56164bf22a02682d050`; release packaging adds explicit
numeric calibration loading without changing the calibrated control sequence.
The washer extension starts from team revision
`a57584c72fa6714431e67f9361070750d7716c20` on `eval/washer-pickup`. It adds live-wrist
washer localization and separate grasp/release calibration while retaining the
existing bolt sequence. Team source: <https://github.com/vikkash27/reality-check-hack>.

The official Reality Check contestant pack supplies the API, public robot and
fixture geometry, camera calibration and fixed goal capture pose used here:

- Official project: <https://github.com/lucasucal/reality-check-contestants>
- Pack `published_from`: `f864e36a1fd1d948222db176a43043a7e3b8db03`
- Uploaded archive SHA-256:
  `c0273d7860575cea92398587577cbc1ff540fd40af9e31ec07301dc9effcdffe`
- Reference paths: `docs/api.md`, `engine/rc_engine/embodiment.py`,
  `engine/rc_engine/assets/cell/cell.json`,
  `engine/rc_engine/assets/fixture/fixture_v3.json` and
  `engine/rc_engine/tasks/tabletop.py`.

`scripts/selftest.py`, `scripts/make_example_weights.py` and
`scripts/sample_obs/` are copied unchanged from that pack's `starter/scripts/`.
Their existing comments and notices are preserved. The sample images are the
organiser-supplied self-test observations. No simulator, robot meshes, room
assets, external pretrained weights or installed packages are redistributed.

The runtime uses the organiser-provided `rc_sdk` and the image's NumPy and
OpenCV packages. Their respective authors retain their rights. This attribution
does not assert a blanket licence for the official pack or third-party material.

The HF snapshot contains the team's controller tuning and factual public
calibration values in NumPy format. It is a scripted policy calibration, not a
trained neural model. The published goal-camera pose is a practice-renderer
assumption; real-arm goal photos require calibration verification.
