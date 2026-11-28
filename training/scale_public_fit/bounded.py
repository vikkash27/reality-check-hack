"""Continuous learned target offsets for an executor that integrates its own commands."""

import numpy as np


class BoundedCorrection:
    def __init__(self):
        self.offset = np.zeros(6)

    def __call__(self, base, pred, mode, opening):
        if mode == "zero":
            pred = np.tile([0.0] * 6 + [opening], (6, 1))
        expanded = pred[np.minimum(np.arange(len(base)), 5)]
        diff = 0.2 * (expanded - base)
        target = np.clip(diff[:, :6].sum(0), -0.015, 0.015)
        increment = (target - self.offset) / len(base)
        changed = base.copy()
        changed[:, :6] = np.clip(base[:, :6] + increment, -0.05, 0.05)
        self.offset += (changed[:, :6] - base[:, :6]).sum(0)
        changed[:, 6] = base[:, 6] + np.clip(diff[:, 6], -0.04, 0.04)
        return changed
