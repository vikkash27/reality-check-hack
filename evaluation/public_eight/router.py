"""Frozen public participant. Only the instruction selects the pickup controller."""
import json
import os

from rc_sdk.policy import Policy

BOLT_TRAY = frozenset((
    "Pick up the bolt and place it in the tray.",
    "Put the bolt in the tray.",
    "Drop the bolt into the tray.",
    "Move the bolt to the tray.",
    "Place the bolt in the tray.",
    "Pick up the bolt and put it in the tray.",
    "Set the bolt down in the tray.",
    "Carry the bolt over to the tray.",
))
FIELDS = ("episode_id", "step", "schema_version", "instruction", "images", "goal", "proprio")


class PublicParticipant(Policy):
    def load(self):
        os.environ["F3_NATTEN_BACKEND"] = "flex-fna"
        from training.act_flux_bolt.participant import Participant
        from transfer_dispatch.policy import TransferDispatchPolicy

        self.learned = Participant()
        self.learned.load()
        self.incumbent = TransferDispatchPolicy()
        self.incumbent.load()
        self.last_trace = None

    def act(self, obs):
        learned = obs["instruction"] in BOLT_TRAY
        actor = self.learned if learned else self.incumbent
        action = actor.act({k: obs[k] for k in FIELDS if k in obs})
        stage = self.learned.stage if learned else "incumbent"
        trace = (obs["episode_id"], stage)
        if self.last_trace != trace:
            print("PUBLIC_EIGHT_ROUTE", json.dumps([*trace, obs["step"]]), flush=True)
            self.last_trace = trace
        return action
