# SmolVLA direct action experiment

This participant consumes the instruction, measured six joint positions and gripper opening, and three corresponding current/goal camera pairs. It emits six rows of six commanded-target increments in radians and an absolute gripper opening. Each new call takes a fresh observation. The three camera composites retain wrist, left, right order.

## Reproduce the candidate source

The existing learning branches contain the fit source and the strictly local loader. Fetch both into the same clone, then generate a new directory with the schema-3 root manifest and its complete participant imports.

```sh
git fetch origin learning/pure-vla learning/fastener-detector
python3 training/pretrained_action/package_source.py /tmp/rc-smolvla-code
```

The offline weights directory contains `base/` from `lerobot/smolvla_base`, `processor/` from `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, and the fitted `adapter.json` and `tuned.safetensors` at the root. Use the SHA-256 inventory for the upstream files. Place the selected adapter and its matching tensors together. Scoring mounts this directory read-only at `/weights`. The LeRobot and Transformers implementations come from the judged image.

- [Upstream file hashes and licences](evidence/upstream-files.json)
- [Strict offline base load](evidence/offline-load.json)
- [Fit implementation](https://github.com/vikkash27/reality-check-hack/tree/300317b66cfc06d9f79434788e24d1e0e44342f4/training/pure_vla/smol)
- [Learned weights handoff](../../docs/team/LEARNED_WEIGHTS_HANDOFF.md)
