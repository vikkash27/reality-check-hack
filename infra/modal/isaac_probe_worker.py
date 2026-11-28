"""Check NVIDIA Vulkan capability and headless rendering without Omniverse components."""
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def command(*args):
    process = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if process.returncode:
        raise RuntimeError(process.stderr[-2000:] or process.stdout[-2000:])
    return process.stdout


def gpu_status():
    fields = "name,driver_version,memory.total,memory.used"
    row = command("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits").strip().split(", ")
    return dict(model=row[0], driver=row[1], total_mib=int(row[2]), used_mib=int(row[3]))


def enumerate_vulkan():
    env_dir = Path("/tmp/graphics-probe")
    env_dir.mkdir(exist_ok=True, mode=0o700)
    os.environ["XDG_RUNTIME_DIR"] = str(env_dir)
    manifest = env_dir / "nvidia_icd.json"
    manifest.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {
        "library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}))
    # Prefer a vendor-installed manifest when present.
    candidates = sorted(Path("/usr/share/vulkan/icd.d").glob("*nvidia*.json"))
    os.environ["VK_ICD_FILENAMES"] = str(candidates[0] if candidates else manifest)
    summary = command("vulkaninfo", "--summary")
    details = command("vulkaninfo")
    required = ("VK_KHR_acceleration_structure", "VK_KHR_ray_tracing_pipeline",
                "VK_KHR_deferred_host_operations", "VK_KHR_buffer_device_address")
    return dict(summary=summary[summary.index("GPU0:"):].strip(),
                icd=os.environ["VK_ICD_FILENAMES"], extensions={s: s in details for s in required})


def render(ctx, scenes):
    fragment = """#version 330
    uniform float shift;
    uniform float phase;
    out vec4 frag;
    void main() {
        vec2 p = (gl_FragCoord.xy - vec2(320, 180)) / 180.;
        vec2 d = p - vec2(shift + .25*sin(phase), .10*cos(phase));
        float h = sqrt(max(0., .42*.42 - dot(d,d)));
        vec3 n = normalize(vec3(d,h));
        float light = .25 + .75*max(dot(n, normalize(vec3(-.5,.6,1.))),0.);
        vec3 rgb = h > 0. ? vec3(.7,.5,.3)*light : vec3(.08,.1,.12);
        frag = vec4(rgb,1.);
    }"""
    vertex = """#version 330
    void main() {
        vec2 v = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
        gl_Position = vec4(v*2.-1.,0.,1.);
    }"""
    program = ctx.program(vertex_shader=vertex, fragment_shader=fragment)
    vao = ctx.vertex_array(program, [])
    surfaces = [ctx.simple_framebuffer((640, 360), components=3) for _ in range(scenes)]

    def draw(i):
        for scene, target in enumerate(surfaces):
            target.use()
            program["shift"].value = (scene - (scenes - 1) / 2) * .35
            program["phase"].value = i / 12
            vao.render(vertices=3)
        ctx.finish()

    def snapshot():
        return [hashlib.sha256(target.read(components=3)).hexdigest() for target in surfaces]

    draw(0)
    first = snapshot()
    start = perf_counter()
    for i in range(1, 91):
        draw(i)
    seconds = perf_counter() - start
    last = snapshot()
    if any(a == b for a, b in zip(first, last)) or len(set(last)) != scenes:
        raise RuntimeError("Frame readback failed motion or scene uniqueness checks")
    memory = gpu_status()
    for resource in [*surfaces, vao, program]:
        resource.release()
    return dict(independent_targets=scenes, width=640, height=360, frames_per_target=90,
                gpu_synchronised_s=seconds, aggregate_frames_per_s=scenes * 90 / seconds,
                first_sha256=first, last_sha256=last, sampled_gpu_memory_mib=memory["used_mib"])


def main():
    begin = perf_counter()
    result = {"gpu": gpu_status(), "probe": "Vulkan enumeration plus EGL shader render"}
    for api, probe in (("vulkan", enumerate_vulkan),):
        try:
            result[api] = probe()
        except Exception as exc:
            result[api + "_error"] = str(exc)
    egl_vendor = Path("/tmp/rc-egl-vendor.json")
    egl_vendor.write_text(json.dumps({"file_format_version": "1.0.0",
                                     "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl_vendor)
    try:
        import moderngl
        start = perf_counter()
        ctx = moderngl.create_standalone_context(backend="egl", require=330)
        result["egl"] = {k: ctx.info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")}
        if "NVIDIA" not in result["egl"]["GL_VENDOR"]:
            raise RuntimeError("Headless context is not using the NVIDIA driver")
        result["context_create_s"] = perf_counter() - start
        result["renders"] = [render(ctx, count) for count in (1, 4)]
        ctx.release()
    except Exception as exc:
        result["egl_error"] = repr(exc)
    result["elapsed_s"] = perf_counter() - begin
    print("RESULT " + json.dumps(result), flush=True)
    if "vulkan_error" in result or "egl_error" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
