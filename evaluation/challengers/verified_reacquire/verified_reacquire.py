"""Check a grasp at the completed lift, before any motion toward the tray."""
from dataclasses import dataclass

import numpy as np

from bolt_transport.controller import BoltTransport
from challenger import chunk
from kinematics import TABLE_Z, on_plane, right_camera
from transfer_dispatch.policy import TransferDispatchPolicy
from vision import blobs, decode
from washer import WasherTray


@dataclass
class SourcePatch:
    x: np.ndarray
    y: np.ndarray
    initial: np.ndarray
    background: np.ndarray

    @classmethod
    def capture(cls, obs, prior, destination):
        # Bind once to the goal-changing component at the selected source. Pixels
        # inside the destination are never an eligible source for a second grasp.
        if np.linalg.norm(prior - destination) < .11:
            return None
        image = decode(obs["images"]["right"]).astype(np.int16)
        goal = decode(obs["goal"]["right"]).astype(np.int16)
        mask = ((image - goal).mean(2) > 24) & (np.ptp(image, axis=2) < 55)
        matches = []
        for pixels in blobs(mask, 50):
            xy = on_plane(pixels.mean(0), right_camera(), TABLE_Z + .014)[0, :2]
            if np.linalg.norm(xy - prior) < .045:
                matches.append(pixels)
        if len(matches) != 1:
            return None
        x, y = matches[0].T
        # Morphology may bridge pixels that belong to the table.
        x, y = x[mask[y, x]], y[mask[y, x]]
        if len(x) < 50:
            return None
        return cls(x, y, image[y, x].copy(), goal[y, x].copy())

    def measure(self, right):
        image = decode(right)
        # A covered camera can resemble a cleared source on a grey table.
        if np.ptp(image[::12, ::12].mean(axis=2)) < 8:
            return 0., 0.
        current = image[self.y, self.x].astype(np.int16)
        initial_error = np.abs(current - self.initial).mean(axis=1)
        background_error = np.abs(current - self.background).mean(axis=1)
        source = np.mean((initial_error < 30) & (initial_error + 12 < background_error))
        background = np.mean((background_error < 30) & (background_error + 12 < initial_error))
        return float(source), float(background)


class VerifyLift:
    """Mixin shared by the two existing tabletop tray executors."""

    def advance(self, obs):
        previous = self.stage
        if previous == "recovery_hold":
            return chunk(np.zeros(6), 0., 16)
        if previous == "detect":
            self.source = None
            self.contact_z = None
            self.verification = []
            self.verified_retries = 0

        result = super().advance(obs)
        if previous == "detect" and self.stage == "approach":
            self.source = SourcePatch.capture(obs, self.target, self.tray)
        if previous == "close":
            self.contact_z = float(obs["proprio"]["ee_pos"][2])
        if previous != "lift" or self.stage not in {"transfer", "retry"}:
            return result
        # The chunk just produced still holds the lift pose. Its successor
        # will be chosen by the verified stage without resetting joint targets.
        pose = obs["proprio"]
        height = float(pose["ee_pos"][2])
        rise = None if self.contact_z is None else height - self.contact_z
        grip = float(pose["gripper"])
        source, background = (self.source.measure(obs["images"]["right"]) if self.source else (None, None))
        decision = "preserve"
        if self.refined and rise is not None and rise >= .075 and grip <= .13 and self.source:
            if source >= .63 and self.verified_retries == 0 and self.retries == 0:
                self.verified_retries += 1
                decision = "confirm_native_retry" if self.stage == "retry" else "reacquire_at_source"
                self.stage = "retry"
            elif source >= .63 or (self.stage == "transfer" and background < .45):
                self.stage = "recovery_hold"
                decision = "stop_exhausted" if source >= .63 else "stop_ambiguous"
        self.verification.append(dict(step=obs["step"], gripper=grip, palm_rise_m=rise,
                                      source_fraction=source, background_fraction=background, decision=decision))
        return result


class VerifiedBolt(VerifyLift, BoltTransport):
    pass


class VerifiedWasher(VerifyLift, WasherTray):
    pass


class VerifiedPolicy(TransferDispatchPolicy):
    def load(self):
        super().load()
        tray = self.original.baseline.executor
        tray.bolt = VerifiedBolt()
        tray.washer = VerifiedWasher()
        tray.bolt.load()
        tray.washer.load()
        tray.active = tray.washer

    def diagnostics(self):
        diag = super().diagnostics()
        if self.goal is None and not self.original.fixture:
            active = self.original.baseline.executor.active
            if active.episode == self.episode:
                diag["verification"] = list(active.verification)
        return diag
