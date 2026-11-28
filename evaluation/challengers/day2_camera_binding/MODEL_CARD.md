---
tags:
  - robotics
  - reality-check
  - camera-guided-control
---

# Reality Check adaptive policy calibration

This snapshot supplies the numeric calibration for the team's camera-guided Reality Check policy. The participant code is [vikkash27/reality-check-hack at c11228a](https://github.com/vikkash27/reality-check-hack/tree/c11228afb56e525935cc41873a57bb8172a947c1). Mount this snapshot at `/weights` for the organiser's v13 offline runtime.

The new participant uses OpenCV and the current and goal photographs to choose the nut nearer or farther from the tray, confirm tray occupancy and pass a grounded target to the existing wrist-refined geometric executor. The snapshot contains no trained checkpoint or model tensors. The learned selector is a separate experiment.

## Files

- `config.json` selects the existing calibration format and practice goal-camera convention. SHA-256 `1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5`.
- `calibration.npz` contains the stage heights, goal-camera arm pose and controller tunings. SHA-256 `a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060`.
- `ATTRIBUTION.md` preserves the calibration authors' original provenance notice.
- `README.md` documents this use and the candidate code.

The configuration and calibration are byte-identical to the team's previous release, [Kazybek/dexterous-visionik-v1 at ab823f4](https://huggingface.co/Kazybek/dexterous-visionik-v1/tree/ab823f483316f619f091c7a2201249b8ef1f5127). The adaptation is in code. This package includes no engine assets or pretrained weights.

On four authored, matched local MuJoCo layouts, the participant made seven of eight requested settled placements versus two of eight for the frozen comparator. Both public controls completed with identical applied commands. These measurements cover the authored spatial nut-selection route and two public control episodes.
