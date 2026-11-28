"""Locate and import the supplied practice engine (`reality-check-practice/engine`) in-process."""
from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

IMPORTED_ENGINE_DIR = Path(__file__).resolve().parents[2] / ".local/contestant-pack/engine"
DEFAULT_ENGINE_DIR = (
    IMPORTED_ENGINE_DIR if IMPORTED_ENGINE_DIR.is_dir()
    else Path.home() / "Downloads" / "reality-check-practice" / "engine"
)
ENV_VAR = "RC_ENGINE_DIR"


def engine_dir(explicit: str | Path | None = None) -> Path:
    raw = explicit or os.environ.get(ENV_VAR) or DEFAULT_ENGINE_DIR
    path = Path(raw).expanduser().resolve()
    if not (path / "rc_engine" / "tasks" / "tabletop.py").is_file():
        raise FileNotFoundError(
            f"no practice engine at {path}; pass --engine-dir or set {ENV_VAR} to reality-check-practice/engine")
    return path


def load(explicit: str | Path | None = None) -> SimpleNamespace:
    """Import the engine modules the recorder needs. MuJoCo GL defaults to cgl on macOS, egl elsewhere."""
    path = engine_dir(explicit)
    os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import mujoco  # noqa: PLC0415
    from rc_engine import schema  # noqa: PLC0415
    from rc_engine.build_id import engine_image_id  # noqa: PLC0415
    from rc_engine.episode import EpisodeManager  # noqa: PLC0415
    from rc_engine.tasks.tabletop import HOLD_STEPS, TabletopEnv  # noqa: PLC0415

    return SimpleNamespace(dir=path, mujoco=mujoco, schema=schema, EpisodeManager=EpisodeManager,
                           TabletopEnv=TabletopEnv, HOLD_STEPS=HOLD_STEPS, engine_image_id=engine_image_id)


def task_env(eng, task_id):
    if task_id.startswith("lab_"):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        catalog = builtin_catalog()
        load_packs(Path(__file__).resolve().parents[2] / "configs/playground_tasks", catalog)
        return catalog.make(task_id)
    return eng.TabletopEnv(task_id)


def provenance(eng: SimpleNamespace) -> dict:
    bundle = eng.dir.parent
    published = bundle / "PUBLISHED_FROM"
    import numpy  # noqa: PLC0415

    return {
        "engine_dir": str(eng.dir),
        "bundle_published_from": published.read_text().strip() if published.is_file() else None,
        "engine_image_id": eng.engine_image_id(eng.dir),
        "engine_uv_lock_sha256": _sha256(eng.dir / "uv.lock"),
        "mujoco": eng.mujoco.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
    }


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
