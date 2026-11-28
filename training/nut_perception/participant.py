"""Research-only live encoder wiring for the 5ee65e4 participant source tree."""
import hashlib
import os
from pathlib import Path

from transfer_dispatch.policy import TransferDispatchPolicy

from .native import BASE, Encoder
from .readout import Head, install

HEAD_SHA = "3f798c951ff43d8cb5537356675f299df76ca8cbfbbcecea52a0baf10229c0be"


class NutPerceptionPolicy(TransferDispatchPolicy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        head = root / "head.npz"
        if hashlib.sha256(head.read_bytes()).hexdigest() != HEAD_SHA:
            raise ValueError("unexpected source/posture readout")
        os.environ.setdefault("F3_NATTEN_BACKEND", "flex-fna")
        encoder = Encoder(root / BASE)
        install("flux", Head(head), encoder)
        super().load()
