# ML-03 Moondream 2 visual grounding

This experiment tests whether frozen Moondream points improve source-and-seat binding in the public practice cell. The input is a step-zero observation with contemporaneous left, right and wrist RGB, its same-reset rendered goal, instruction and proprioception. Generated examples describe perception. They contain no controller output or successful demonstration trajectories.

## Frozen design

- Input code: `f9b931eecc4407231d894b8780c8025e2bca1522`. Organiser pack: `60b22acaa2deda6b93b18d8af04e178f62a7c561`. RGB candidate generator: untouched files from grey-kit `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`.
- Train uses 12 parents in the office and workshop, development uses six different parents in those rooms, and final uses 12 parents in the industrial bay and real cell. A parent contains all of its camera frames and variants. Each parent has three matched requests and one inconsistent goal/instruction. One matched pair swaps both source and seat; another keeps the source and swaps the seat. Conflicts alternate a both-fields swap and a seat-only swap. Final adds M30/M36 nuts and M24/M30 bolts as previously unseen pairings. M30 twins, a washer decoy, random placement and yaw, and flat/standing bolt starts run across the splits. Cases count equally in raw accuracy. Parents are the sampling units for any inference about generalisation.
- Both frozen comparators use the same source proposals, public fixture centres, geometric scores and abstention guard. The frozen Moondream arm adds a fixed 35% point-score contribution. Single-image point estimates are gathered for all six images, with goal and current encoded independently. The scorer separately counts boxes hit, decoy hits and target visibility across views.
- The supervised arms fit two regularised logistic heads, one for source candidates and one for seats, from eligible matched train rows. Geometry features alone are an explicit learned control. The other arm gets the same features plus maximum and mean Moondream point support. Moondream and geometry weights stay frozen. The fit uses `C=.5`, train-only scaling, equal total candidate weight per eligible case, and no hyperparameter search. The decision guard checks a relative score, visible departure and requested-seat agreement. We report raw top-1 object, seat and joint accuracy before the guard, and joint accuracy, abstentions, decoys, and contradiction selections after it.
- A clean win requires strictly more correctly accepted final pairs than both geometry controls, without increasing wrong-source or wrong-seat selections or accepted contradictions. A clean win advances to paired fresh terminal trials with the same motor controller. The official release gate also requires an exact offline export and the live cumulative 60-second HTTP `/act` ceiling from the EngineExchange Run rules v8 shown 28 November around 21:50 London. The preserved pack's 90-second text is historical.

## Reproduce

Use Python 3.12, MuJoCo 4.0.1 from the organiser engine lock, OpenCV, NumPy, Pillow and scikit-learn. Set `PACK` to the imported organiser pack, `GEOMETRY` to an export of the exact grey-kit tree, and `OUT` to a new private directory. The process reads the existing organiser SDK.

```sh
PYTHONPATH="$PACK/engine" RC_RENDER_OFFSAMPLES=0 \
  python -m training.moondream_grounding.capture "$PACK" "$OUT"
python -m training.moondream_grounding.stage_modal
python -m training.moondream_grounding.infer_modal "$OUT" "$OUT/inference.log" --splits train dev final
PYTHONPATH="$GEOMETRY:$PACK/starter/rc_sdk" \
  python -m training.moondream_grounding.score "$OUT" "$OUT/development.json" \
  --inference "$OUT/inference.log"
PYTHONPATH="$GEOMETRY:$PACK/starter/rc_sdk" \
  python -m training.moondream_grounding.score "$OUT" "$OUT/report.json" \
  --inference "$OUT/inference.log" --final
```

`observations.json` references content-addressed JPEGs and contains the observation fields. `labels.json` holds poses, visible part boxes, matched or conflicting targets, parent IDs and metadata. `manifest.json` records parent layouts, counts and hashes. The GPU staging step sends only `rgb/` plus `packet.json`. GPU inference uses the judged v13 image without network access. The original release loader asks Hugging Face for the separate Starmie tokenizer. The experiment resolves that exact dependency in CPU staging and binds it locally at load. It loads the official safetensors into the native implementation with strict tensor matching.

The official Moondream checkpoint card declares Apache-2.0. The separately resolved Starmie repository does not declare a licence and its tokenizer differs from the one bundled in the checkpoint. This experiment has no redistributable competition export.

[Measured results and team handoff](HANDOFF.md)
