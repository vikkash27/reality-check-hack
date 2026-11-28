"""Evaluate fitted V1 and the rules hybrid on the fixed public 2-task × 4-seed bank."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from evaluation.challengers.hybrid.export import DEFAULT_RELEASE, export as export_hybrid
from evaluation.kazy_release import CODE, MODEL
from infra.modal.check_flux_fit import IMAGE, VOLUME, snapshot_path
from infra.modal.pilot import GPU, make_image, save, stage
from tools.import_participant_pack import sha256
from training.package_flux_fit import ROOT, V1_RECIPE, package_source

REV = "2395282f0e3ade163b0840498e4b888506b35d58"
CAP = 620


def summary(rows):
    paired = []
    for seed in range(4):
        for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
            pair = {r["policy"]:r for r in rows if (r["task"],r["seed"])==(task,seed)}
            if pair.keys() != {"flux_v1","hybrid"}:
                continue
            flux, hybrid = pair["flux_v1"], pair["hybrid"]
            if any(flux[key] != hybrid[key] for key in ("initial_physics_sha256", "initial_observation_sha256")):
                raise ValueError(f"Unmatched initial state for {task}/{seed}")
            paired.append({"task":task,"seed":seed,"flux_v1":flux["score"],"hybrid":hybrid["score"],
                           "hybrid_minus_flux":hybrid["score"]-flux["score"]})
    return {"completed_pairs":len(paired),"expected_pairs":8,"paired_cases":paired,
            "paired_mean":{p:sum(r[p] for r in paired)/len(paired) for p in ("flux_v1","hybrid")} if paired else {}}


def launch(args):
    import modal
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    name = "rc-paired-bank-" + datetime.now(timezone.utc).strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:5]
    volume = modal.Volume.from_name(VOLUME,environment_name="main")
    snapshot = snapshot_path(V1_RECIPE)
    weights_manifest = b"".join(volume.read_file(snapshot+"/snapshot_manifest.json"))
    worker = Path(__file__).with_name("paired_policy_bank_worker.py")
    rows = []
    import hashlib
    record = {"id":name,"team_revision":REV,"bank":"public tasks, seeds 0/1/2/3, 1200 steps",
              "official_submission":False, "hybrid_plan_source":"rules", "classical_base":CODE,"classical_weights":MODEL,
              "v1_snapshot":snapshot,"v1_weights_manifest_sha256":hashlib.sha256(weights_manifest).hexdigest(),
              "image":IMAGE,"max_sandbox_s":CAP,"gpu":GPU,"worker_sha256":sha256(worker),"volume":VOLUME,
              "timing":"Direct TeamPolicy.act or HybridPolicy.act on engine wire envelope; one warmup per policy excluded; no HTTP policy overhead or 90s act cutoff."}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = stage(args.pack,args.archive,root)
        if pack["v13_image"] != IMAGE: raise ValueError("Image pin mismatch")
        record.update(pack_archive_sha256=pack["pack_archive_sha256"],pack_revision=pack["pack_published_from"])
        fit = package_source(ROOT,REV,args.upstream,root/"fit")
        hybrid = export_hybrid(root/"classical")
        for name_in_repo, name_in_export in [
                ("evaluation/challengers/hybrid/"+f, "hybrid/"+f) for f in ("__init__.py","planner.py","policy.py")
                ] + [("evaluation/challengers/washer_tray/washer.py","washer.py")]:
            data = subprocess.check_output(["git","-C",ROOT,"show",REV+":"+name_in_repo])
            if data != (hybrid/name_in_export).read_bytes(): raise ValueError("Hybrid export differs from frozen commit")
        record["source_manifests"] = {label:{p.relative_to(directory).as_posix():sha256(p) for p in sorted(directory.rglob("*.py"))}
                                      for label,directory in (("flux_v1",fit),("hybrid",hybrid))}
        base=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
        image=(make_image(base,root).add_local_dir(fit,"/fit-source")
               .add_local_dir(hybrid,"/hybrid-source").add_local_dir(DEFAULT_RELEASE/"weights","/hybrid-weights")
               .add_local_file(worker,"/eval/bank.py"))
        save(out/"launch.json",record)
        with modal.App(name).run(environment_name="main") as app:
            image.build(app)
            started=time.monotonic()
            sb=modal.Sandbox.create("/opt/venv/bin/python","-u","/eval/bank.py",
                name=name,app=app,image=image,gpu=GPU,cpu=4,memory=65536,timeout=CAP,block_network=True,
                volumes={"/fitted-weights":volume.with_mount_options(read_only=True,sub_path="/"+snapshot)},
                env={"PYTHONPATH":"/fit-source:/hybrid-source:/pilot","F3_NATTEN_BACKEND":"flex-fna",
                     "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONDONTWRITEBYTECODE":"1",
                     "MUJOCO_GL":"egl","PYOPENGL_PLATFORM":"egl","NVIDIA_DRIVER_CAPABILITIES":"all",
                     "__EGL_VENDOR_LIBRARY_FILENAMES":"/scratch/nvidia-egl.json","TMPDIR":"/tmp","HOME":"/tmp"})
            record.update(sandbox_id=sb.object_id,app_id=app.app_id,assembled_image=image.object_id)
            save(out/"launch.json",record)
            try:
                with (out/"stdout.log").open("w") as log:
                    for line in sb.stdout:
                        print(line,end="",flush=True);log.write(line);log.flush()
                        if line.startswith("ENV "): save(out/"environment.json",json.loads(line[4:]))
                        if line.startswith("EPISODE "):
                            rows.append(json.loads(line[8:]))
                            save(out/"episodes.json",rows)
                            save(out/"summary.json",summary(rows))
                sb.wait(raise_on_termination=False)
                record["exit_code"] = sb.returncode
                (out/"stderr.log").write_text(sb.stderr.read())
            finally:
                sb.terminate()
                record["elapsed_s"] = round(time.monotonic()-started,3)
                save(out/"launch.json",record)
    if record.get("exit_code") or summary(rows)["completed_pairs"] != 8:
        raise RuntimeError(f"Incomplete paired bank; inspect {out}")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack",type=Path,default=Path.home()/"Downloads/reality-check-practice")
    cli.add_argument("--archive",type=Path,default=Path.home()/"Downloads/reality-check-contestant-pack.zip")
    cli.add_argument("--upstream",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    launch(cli.parse_args())
