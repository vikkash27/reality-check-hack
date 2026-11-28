"""Content hashes shared by the freezer, native worker and comparison."""

import json
from hashlib import sha256
from pathlib import Path


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tree(root):
    root = Path(root)
    return digest(
        {
            p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
            and not {".git", "__pycache__"}.intersection(p.relative_to(root).parts)
        }
    )
