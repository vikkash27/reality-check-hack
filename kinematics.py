"""UR12e arm and wrist-camera geometry from the public pack, in UR base_link."""
import cv2
import numpy as np

TABLE_Z = -0.187
HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
LINKS = [(0, 0, .1807), (0, 0, 0), (-.6127, 0, 0), (-.57155, 0, .17415),
         (0, -.11985, 0), (0, .11655, 0)]
X_TURNS = (0, 1, 0, 0, 1, -1)


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rx(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def arm(q):
    pos, rotation = np.zeros(3), rz(np.pi)
    origins, axes = [], []
    for offset, turn, joint in zip(LINKS, X_TURNS, q):
        pos = pos + rotation @ offset
        rotation = rotation @ rx(turn * np.pi / 2) @ rz(joint)
        origins.append(pos)
        axes.append(rotation[:, 2])
    # Wrist3 -> flange -> tool0 rotations cancel. Bracket, coupling, palm follow.
    pos = pos + rotation[:, 2] * (.0244 + .007 + .100)
    palm = rotation @ rz(7 * np.pi / 8 - np.pi / 2)
    jac = np.vstack([np.cross(axes, pos - origins).T, np.array(axes).T])
    return pos, palm, jac


def servo(q, xyz, heading):
    """Damped differential IK for a downward-facing tool, X along the bolt."""
    pos, rotation, jac = arm(q)
    target = rz(heading) @ rx(np.pi)
    # Log on SO(3); handles a tool heading near a half turn.
    angle, _ = cv2.Rodrigues(target @ rotation.T)
    residual = np.r_[xyz - pos, angle[:, 0]]
    return jac.T @ np.linalg.solve(jac @ jac.T + .001 * np.eye(6), residual)


def wrist_camera(proprio):
    w, x, y, z = proprio['ee_quat']
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    palm = np.eye(3) + 2 * (w * cross + cross @ cross)
    mount = palm @ rz(np.pi / 2)
    centre = proprio['ee_pos'] + mount @ np.array([.014, .1103, .0649 - .1314])
    axes = mount @ np.array([[-1, 0, 0], [0, .92388, -.38268], [0, .38268, .92388]])
    # Columns map pixel right, image up, and optical forward into base_link.
    return centre, axes, 305.0


def right_camera():
    x = np.array([.43279, .90074, -.03695])
    y = np.array([-.59615, .31670, .73777])
    return np.array([1.1212, -.1976, .3731]), np.column_stack([x, y, -np.cross(x, y)]), 180 / np.tan(np.deg2rad(54.9 / 2))


def on_plane(uv, camera, height):
    centre, axes, focal = camera
    uv = np.atleast_2d(uv)
    rays = np.column_stack([(uv[:, 0] - 319.5) / focal, (179.5 - uv[:, 1]) / focal,
                            np.ones(len(uv))]) @ axes.T
    return centre + rays * ((height - centre[2]) / rays[:, 2])[:, None]
