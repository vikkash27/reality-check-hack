"""Phase-qualified learned target offsets with the executor's gripper timing."""

import numpy as np


class PhaseLockedCorrection:
    """Use a learned direction only where public motion and phase evidence agree.

    The executor still integrates its own original joint increments. Carrying the
    actually emitted offset prevents an accumulating discrepancy between those
    targets and the targets integrated by the action interface.
    """

    MOTION_PHASES = frozenset({"approach", "orient", "lift", "transfer", "retreat", "retract"})
    TARGET_LIMIT = 0.015
    MIN_CLEARANCE = 0.12
    TABLE_Z = -0.187

    def __init__(self):
        self.offset = np.zeros(6)
        self.diagnostics = {}

    def __call__(self, base, prediction, mode, opening, phase, proprio):
        base = np.asarray(base, dtype=float)
        prediction = np.asarray(prediction, dtype=float)
        if not np.isfinite(base).all() or not np.isfinite(prediction).all():
            raise ValueError("nonfinite phase-qualified action")
        expanded = prediction[np.minimum(np.arange(len(base)), len(prediction) - 1)]
        base_motion = base[:, :6].sum(0)
        predicted_motion = expanded[:, :6].sum(0)
        product = np.linalg.norm(base_motion) * np.linalg.norm(predicted_motion)
        alignment = float(base_motion @ predicted_motion / product) if product > 1e-12 else 0.0
        grip = float(np.median(expanded[:, 6]))
        commanded_grip = float(np.median(base[:, 6]))
        grip_agrees = (commanded_grip >= 0.8 and grip >= 0.8) or (
            commanded_grip <= 0.2 and grip <= 0.2
        )
        clearance = float(proprio["ee_pos"][2]) - self.TABLE_Z
        phase_name = phase.rsplit("/", 1)[-1]
        enabled = bool(
            mode != "zero"
            and phase_name in self.MOTION_PHASES
            and clearance >= self.MIN_CLEARANCE
            and grip_agrees
            and alignment >= 0.5
        )
        learned_motion = expanded[:, :6] if enabled else np.zeros_like(base[:, :6])
        desired = np.clip(
            0.2 * (learned_motion - base[:, :6]).sum(0),
            -self.TARGET_LIMIT,
            self.TARGET_LIMIT,
        )
        increment = (desired - self.offset) / len(base)
        sent = base.copy()
        sent[:, :6] = np.clip(base[:, :6] + increment, -0.05, 0.05)
        self.offset += (sent[:, :6] - base[:, :6]).sum(0)
        # Observed opening supplies the matched zero control's bounded lag.
        # Learned gripper predictions qualify motion, while executor phases
        # retain authority over the absolute open/close transition.
        sent[:, 6] += np.clip(0.2 * (opening - base[:, 6]), -0.04, 0.04)
        self.diagnostics = dict(
            enabled=enabled,
            phase=phase_name,
            alignment=alignment,
            predicted_grip=grip,
            gripper_agrees=bool(grip_agrees),
            clearance_m=clearance,
            target_offset=self.offset.tolist(),
        )
        return sent
