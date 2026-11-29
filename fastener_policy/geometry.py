"""UR12e kinematics in the API base frame and pinhole cameras in OpenCV convention."""
import numpy as np
from scipy.spatial.transform import Rotation

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, .615173307])
ORIGINS = np.array([[0, 0, .1807], [0, 0, 0], [-.6127, 0, 0],
                    [-.57155, 0, .17415], [0, -.11985, 0], [0, .11655, 0]])
TILTS = Rotation.from_euler("x", np.array([0, 90, 0, 0, 90, -90])[:, None], degrees=True).as_matrix()
BASE = np.diag([-1., -1., 1.])
PALM_YAW = Rotation.from_euler('z', 7*np.pi/8 - np.pi/2).as_matrix()
LIMIT = np.array([2*np.pi, 2*np.pi, np.deg2rad(160), 2*np.pi, 2*np.pi, 2*np.pi])


def chain(q):
    rotation = BASE
    pos = np.zeros(3)
    pivots, axes = [], []
    for offset, tilt, joint in zip(ORIGINS, TILTS, Rotation.from_euler("z", np.asarray(q, dtype=float)[:, None]).as_matrix()):
        pos = pos + rotation @ offset
        rotation = rotation @ tilt
        axes.append(rotation[:, 2])
        pivots.append(pos)
        rotation = rotation @ joint
    return pos + .1314*rotation[:, 2], rotation @ PALM_YAW, np.array(pivots), np.array(axes)


def inverse(position, rotation, seed):
    q = seed.copy()
    for _ in range(65):
        pos, rot, pivots, axes = chain(q)
        error = np.r_[position-pos, Rotation.from_matrix(rotation @ rot.T).as_rotvec()]
        if np.linalg.norm(error) < .00015:
            break
        jac = np.vstack([np.cross(axes, pos-pivots).T, axes.T])
        step = np.linalg.solve(jac.T @ jac + np.eye(6)*.00015, jac.T @ error)
        q = np.clip(q + step/max(1., abs(step).max()/.22), -LIMIT, LIMIT)
    return q


def heading(yaw):
    # Tool x lies along the part, +z points into the table.
    return Rotation.from_euler('z', yaw).as_matrix() @ np.diag([1., -1., -1.])


class Camera:
    def __init__(self, pos, axes, fovy):
        self.pos = np.asarray(pos)
        self.axes = axes  # columns are image right, down, forward
        self.focal = 180 / np.tan(np.deg2rad(fovy)/2)

    def pixels(self, points):
        p = (np.asarray(points) - self.pos) @ self.axes
        return p[..., :2] / np.maximum(p[..., 2:], .005) * self.focal + [319.5, 179.5]

    def on_plane(self, pixels, z):
        uv = (np.atleast_2d(pixels)-[319.5, 179.5])/self.focal
        ray = np.column_stack([uv, np.ones(len(uv))]) @ self.axes.T
        dz = ray[:, 2]
        dz = np.where(abs(dz)<1e-6, 1e-6, dz)
        return self.pos + ray * ((z-self.pos[2])/dz)[:, None]


def wrist_camera(proprio, fovy):
    palm = Rotation.from_quat(np.roll(proprio['ee_quat'], -1)).as_matrix()
    pos = proprio['ee_pos'] + palm @ [-.1103, .014, -.0665]
    axes = np.array([[0., .92388, .38268], [-1., 0., 0.], [0., -.38268, .92388]])
    return Camera(pos, palm @ axes, fovy)


def tripod(config):
    right, up = np.reshape(config['xyaxes'], (2, 3))
    axes = np.column_stack([right, -up, -np.cross(right, up)])
    return Camera(config['pos'], Rotation.from_matrix(axes).as_matrix(), config['fovy'])
