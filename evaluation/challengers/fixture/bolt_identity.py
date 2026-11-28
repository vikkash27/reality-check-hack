"""Keep the M16 separate from the M24 when a leaning bolt needs a second grasp."""
import cv2
import numpy as np

from kinematics import TABLE_Z, on_plane, wrist_camera
from vision import decode, fixture
from .bolt import BoltSkill
from .perception import _components, _fit, _side_camera


def footprint(points):
    values, axes = np.linalg.eigh(np.cov(points.T))
    del values
    return np.ptp(points @ axes, axis=0)


def visible_decoys(goal):
    """The goal photograph leaves the M24 on the table while the M16 sits in its bore."""
    camera = _side_camera(goal["right"], goal["wrist"])
    image = decode(goal["right"]).astype(np.int16)
    fixture_pixels = cv2.dilate(fixture(image).astype(np.uint8), np.ones((9, 9), np.uint8))
    mask = (image.mean(2) > 110) & (np.ptp(image, axis=2) < 46) & (fixture_pixels == 0)
    candidates = []
    for pixels in _components(mask, 60):
        xy = on_plane(pixels, camera, TABLE_Z + .016)[:, :2]
        width, length = footprint(xy)
        # The M24x70 is 85 mm long including its head. Perspective on
        # the 16 mm plane broadens the side silhouette at the raised head.
        if .075 < length < .15 and .019 < width < .063 and length > 1.6 * width:
            candidates.append(xy)
    return candidates


def clearance(xy, footprints):
    return min(float(np.linalg.norm(points-xy, axis=1).min()) for points in footprints)


def wrist_m16(obs, expected):
    """Reject merged or oversized silhouettes before requesting the M16 head pose."""
    image = decode(obs["images"]["wrist"]).astype(np.int16)
    camera = wrist_camera(obs["proprio"])
    mask = (image.mean(2) > 106) & (np.ptp(image, axis=2) < 44)
    matches = []
    for pixels in _components(mask, 70):
        if (pixels.min(0) < 3).any() or (pixels.max(0) >= [637,357]).any():
            continue
        points = on_plane(pixels, camera, TABLE_Z + .015)[:, :2]
        center = points.mean(0)
        distance = np.linalg.norm(center - expected)
        if distance > .055:
            continue
        width, length = footprint(points)
        # M16x50 length with its head is 60 mm; the M24 exceeds 80 mm.
        if .044 < length < .078 and .012 < width < .037 and length > 1.65 * width:
            matches.append((distance + abs(length-.060), pixels, length, width))
    if not matches:
        return None
    _, pixels, length, width = min(matches, key=lambda item:item[0])
    pose = _fit(pixels, camera, "bolt", "wrist", obs)
    if pose["pose"] != "lying":
        return None
    return pose, length, width


class IdentityBoltSkill(BoltSkill):
    """Apply the identity check only to a regrasp whose original landing area touches a decoy."""
    def reset(self, obs, commanded_q):
        super().reset(obs, commanded_q)
        self.goal_images = obs["goal"]
        self.identity_log = []
        self.protected = False

    def advance(self, stage, step):
        if stage == "carry_out":
            decoys = visible_decoys(self.goal_images)
            axis = np.array([np.cos(self.heading), np.sin(self.heading)])
            landing = self.target + .105 * axis
            if decoys and clearance(landing, decoys) < .058:
                cross = np.array([-axis[1], axis[0]])
                candidates = [landing + sign * distance * cross
                              for distance in (.055,.085,.11) for sign in (-1,1)]
                # Keep the new staging area in the reachable tabletop region.
                options = [xy for xy in candidates if .45 < xy[0] < .86 and -.53 < xy[1] < -.095
                           and clearance(xy,decoys) >= .067]
                self.protected = True
                if options:
                    landing_new = min(options, key=lambda xy:np.linalg.norm(xy-landing))
                    self.target = self.target + (landing_new - landing)
                    self.identity_log.append({"step":step, "event":"separate_laydown",
                        "old_clearance_mm":round(clearance(landing,decoys)*1000,2),
                        "new_clearance_mm":round(clearance(landing_new,decoys)*1000,2)})
                else:
                    self.identity_log.append({"step":step,"event":"inspect_original_laydown"})
        super().advance(stage, step)

    def observe_part(self, obs):
        if self.protected and (self.stage == "reobserve" or self.regrasped):
            candidate = wrist_m16(obs, self.target)
            if candidate is None:
                return None
            pose, length, width = candidate
            if self.stage == "reobserve":
                self.identity_log.append({"step":obs["step"], "event":"verified_m16",
                    "length_mm":round(length*1000,2),"width_mm":round(width*1000,2)})
            return pose
        return super().observe_part(obs)

    def act(self, obs):
        # Refine again when the fingers are close to the table. Small
        # centre errors matter when only a portion of a head fits the pads.
        if self.protected and self.regrasped and self.stage == "descend":
            candidate = wrist_m16(obs, self.target)
            if candidate is not None:
                pose, _, _ = candidate
                heading = pose["yaw"] + np.pi
                difference = (heading-self.heading+np.pi) % (2*np.pi) - np.pi
                if abs(difference) < .65 and np.linalg.norm(pose["xy"]-self.target) < .012:
                    self.heading += difference
                    self.target = pose["xy"].copy()
        return super().act(obs)
