"""Standalone participant export. Apply the bolt transport only on the planned bolt tray skill."""
from fixture.guarded import GuardedFixturePolicy

from .controller import BoltTransport


class TrayExecutors:
    def __init__(self, washer):
        self.washer = washer
        self.bolt = BoltTransport()
        self.bolt.load()
        self.active = washer

    def act(self, obs):
        # HybridPolicy supplies this canonical instruction after parsing the public request.
        self.active = self.bolt if obs["instruction"] == "Put the bolt in the tray." else self.washer
        return self.active.act(obs)

    @property
    def stage(self):
        return self.active.stage


class TransportPolicy(GuardedFixturePolicy):
    def load(self):
        super().load()
        self.baseline.executor = TrayExecutors(self.baseline.executor)
