"""Training-free mask geometry in a calibrated fixture coordinate frame."""

from itertools import combinations

import numpy as np


from .goal_assignment import _fit_rays as fit_rays


def consensus_rays(rows, tolerance_m=0.005):
    """Require two agreeing views and reject ambiguous equally supported fits.

    Each pair proposes a point, then every available camera votes by its metric
    perpendicular ray distance. No prior scene position supplies a missing vote.
    """
    candidates = []
    for indices in combinations(range(len(rows)), 2):
        fit = fit_rays([rows[index] for index in indices])
        if fit is None or fit[1].max() > tolerance_m:
            continue
        point = fit[0]
        inliers = [index for index, row in enumerate(rows)
                   if np.dot(point - row[0], row[1]) > 0
                   and np.linalg.norm(np.cross(point - row[0], row[1])) <= tolerance_m]
        supported = [rows[index] for index in inliers]
        refit = fit_rays(supported)
        if refit is not None and refit[1].max() <= tolerance_m:
            candidates.append((len(inliers), refit[0], refit[1], supported))
    if not candidates:
        return None
    count = max(candidate[0] for candidate in candidates)
    best = [candidate for candidate in candidates if candidate[0] == count]
    if any(np.linalg.norm(a[1] - b[1]) > tolerance_m for a, b in combinations(best, 2)):
        return None
    chosen = min(best, key=lambda candidate: float(candidate[2].mean()))
    return chosen[1], chosen[2], chosen[3]
