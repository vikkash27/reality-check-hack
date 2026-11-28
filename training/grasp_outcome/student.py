"""Participant-side observe/act/verify overlay over the two frozen tray executors."""

import numpy as np
from bolt_transport.controller import BoltTransport
from challenger import chunk
from transfer_dispatch.policy import TransferDispatchPolicy
from washer import WasherTray

from .common import PROTOCOL
from .model import features, probability


class Verify:
    def advance(self, obs):
        prev = self.stage
        if prev == "detect":
            self.retry_used = False
            self.pre_close = None
        if prev == "recovery_hold":
            return chunk(np.zeros(6), 0.0, 16)
        result = super().advance(obs)
        if prev != "close" and self.stage == "close":
            self.pre_close = obs
        if (
            prev == "lift"
            and self.stage in {"retry", "transfer"}
            and self.pre_close is not None
        ):
            p = probability(self.model, features(self.pre_close, obs))
            self.stage = (
                "transfer"
                if p >= PROTOCOL["probability_acquired_threshold"]
                else "retry"
            )
            self.pre_close = None
        if prev != "retry" and self.stage == "retry":
            self.stage = "recovery_hold" if self.retry_used else "retry"
            self.retry_used = True
        return result


class Bolt(Verify, BoltTransport):
    pass


class Washer(Verify, WasherTray):
    pass


def build(model):
    policy = TransferDispatchPolicy()
    policy.load()
    tray = policy.original.baseline.executor
    tray.bolt, tray.washer = Bolt(), Washer()
    for executor in (tray.bolt, tray.washer):
        executor.load()
        executor.model = model["paired"]
    tray.active = tray.washer
    return policy
