# Qwen local planner and image comparison

The official Qwen3.5-0.8B checkpoint selected the correct plan for **11 of 31 instructions** after syntax normalization. The keyword reference scored 29/31 on the same packet. Qwen abstained on 16 cases, including seven of eight public bolt-to-tray instructions. It correctly resolved both text-described left/right scenes. On the two camera frames it answered “left” twice, scoring **1/2** on the counterbalanced pair. [Scores by task](scores.json) · [Official checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

Each case received a fresh context on an Apple M4 Pro. The official unquantized weights occupied 1,746,942,600 bytes. MLX-VLM 0.8.1 used greedy decoding, thinking disabled and a 128-token cap. The model received the four skill names and the same exported text cases used by the other planners. The harness assigned each timed response its case ID and the shared model/packet metadata. Only the blind packet and two JPEGs were staged for inference. No labels, previous answers, repository tools, remote model APIs, or training calls were provided. Images were presented individually with the original blind question. Every case ran once.

The requested per-case JSON object was valid on 3/31 requests. The remaining 28 responses still specified unambiguous ordered lists of skills. A separate parser retained the 22 JSON lists and six lists of unquoted exact skill names and added the object wrapper. Every abstention is an explicit empty list from the model. Input prompts and returned text are available for each case. [Original text responses](text-raw.json) · [Original image responses](grounding-raw.json) · [Format for each response](normalization.json) · [Tester submission](submission.json)

Text latency included templating, decoding and device synchronization. The median was 126.3 ms and p95 was 450.5 ms over all 31 cases, including the first call at 2.71 s. Model loading took 1.15 s separately. The image requests took 1.80 s and 0.22 s. These results measure high-level planning and stationary-image grounding. They provide no robot action or completion measurements. [Runtime and model file hashes](provenance.json)

## Reproduce

Use Python 3.12 and the exact versions from the provenance record on a Metal-capable Mac. Download the pinned model into a local directory. In a separate folder containing only the blind packet and the blind images, run

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python run_blind.py \
  --packet planner.json --images-dir grounding --model-dir "$QWEN_WEIGHTS" --output new-results
python normalize.py planner.json new-results
```

After inference is complete, pass `new-results/submission.json` to `python -m evaluation.planner_bench compare`. The committed submission can be imported directly into the planner tester.


## Matched native tray episodes

The hybrid executor replayed the frozen Qwen submission on public seeds 4, 10005 and 10009 with the same source hashes, calibration and MuJoCo build as the Astra and Neon comparison. All three reached 1,200 steps with a score of zero. Qwen had returned an empty list for “Drop the bolt into the tray.” and “Place the washer in the tray.” The latter phrasing occurred on both washer seeds. Each episode recorded `plan_source=recorded` and `reason=planner_abstained`, so the executor held the arm throughout. Replay excluded model-generation time and made zero additional model requests. [Native episode records](tray-rollouts.json)
