"""One greedy local Qwen inference per blind text case and per blind camera frame."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TOKEN_LIMIT = 128


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_reply(text):
    """Only normalize a surrounding markdown fence; never repair model decisions."""
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    return json.loads(fenced.group(1) if fenced else stripped)


def main(packet_path, images_dir, model_dir, output):
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    packet = json.loads(packet_path.read_text())
    image_packet = json.loads((images_dir / "packet.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    statuses = []
    def answer(prompt, image=None):
        started = time.perf_counter_ns()
        prepared = apply_chat_template(processor, model.config, prompt, num_images=int(image is not None),
                                       enable_thinking=False)
        response = generate(model, processor, prepared, image=None if image is None else [str(image)],
                            temperature=0.0, max_tokens=TOKEN_LIMIT, verbose=False)
        mx.synchronize()
        return {"prompt": prompt, "raw_text": response.text, "formatted_prompt": prepared,
                "completion_tokens": int(response.generation_tokens),
                "latency_ms": (time.perf_counter_ns() - started)/1e6}

    provenance = {"model": MODEL, "revision": REVISION, "host_processor": platform.processor(),
                  "machine": platform.machine(), "python":platform.python_version(),
                  "macos":platform.mac_ver()[0], "model_files_sha256": {
                      p.name:digest(p) for p in sorted(model_dir.iterdir()) if p.is_file() and not p.name.startswith(".")},
                  "inference_software": {k:importlib.metadata.version(k) for k in ("mlx-vlm","mlx","transformers")},
                  "suite_sha256":packet["suite_sha256"], "packet_file_sha256": digest(packet_path),
                  "grounding_packet_sha256": digest(images_dir/"packet.json"), "temperature":0.0,
                  "enable_thinking":False, "max_new_tokens": TOKEN_LIMIT, "per_case_retries":0,
                  "decode_constraint":"none", "runtime":"local Mac MLX; HF_HUB_OFFLINE=1"}
    save(output/"provenance.json",provenance)
    started = time.perf_counter()
    model, processor = load(str(model_dir))
    mx.eval(model.parameters())
    mx.synchronize()
    provenance["model_load_s"] = time.perf_counter()-started
    save(output/"provenance.json",provenance)
    predictions = []
    for row in packet["cases"]:
        prompt = ("For this case, return the requested high-level placement skills. Use only the skill names "
                  "listed below. Use an empty list if the task is ambiguous or unsupported. "
                  "A scene_description, when supplied, is a textual observation. Preserve the requested order "
                  "when one is given. Return only one JSON object with a single field named skills, "
                  "whose value is the array of chosen skill names.\nAllowed skills: " + json.dumps(packet["skills"])
                  + "\nCase: " + json.dumps(row,ensure_ascii=False))
        record = {"case_id":row["case_id"]}
        try:
            record.update(answer(prompt))
            parsed = parse_reply(record["raw_text"])
            if set(parsed) != {"skills"} or not isinstance(parsed["skills"],list):
                raise ValueError("Expected a single skills array")
            skills=parsed["skills"]
            if any(skill not in packet["skills"] for skill in skills) or len(skills)!=len(set(skills)):
                raise ValueError("Unknown or duplicate skill")
            predictions.append({"case_id":row["case_id"],"plan":parsed,"latency_ms":record["latency_ms"]})
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        statuses.append(record)
        save(output/"text-raw.json",statuses)
        print(f"text {len(statuses)}/{len(packet['cases'])}",flush=True)
    if len(predictions)==len(packet["cases"]):
        save(output/"submission.json",{"model":MODEL,"revision":REVISION,"suite_sha256":packet["suite_sha256"],
                                       "predictions":predictions})
    images=[]
    for example in image_packet["examples"]:
        path = images_dir / example["image"]
        record = {"image":path.name, "sha256":digest(path)}
        try:
            record.update(answer(example["prompt"],path))
            parsed=parse_reply(record["raw_text"])
            if set(parsed)!={"answer"} or parsed["answer"] not in ("left","right"):
                raise ValueError("Expected left/right JSON")
            record["answer"]=parsed["answer"]
        except Exception as exc:
            record["error"]=f"{type(exc).__name__}: {exc}"
        images.append(record)
        save(output/"grounding-raw.json",images)
        print(f"images {len(images)}/{len(image_packet['examples'])}",flush=True)
    provenance["valid_text_rows"]=len(predictions)
    provenance["valid_image_rows"]=sum("answer" in r for r in images)
    save(output/"provenance.json",provenance)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","images-dir","model-dir","output"):
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    main(args.packet,args.images_dir,args.model_dir,args.output)
