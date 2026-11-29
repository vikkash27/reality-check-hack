"""Conservative mask-size evidence for weak zero-shot identity proposals."""
import cv2
import numpy as np

NOMINAL_OUTER_M = {
    'nut': {'nut_m12': .018, 'nut_m16': .024, 'nut_m20': .030,
            'nut_m24': .036, 'nut_m30': .046, 'nut_m36': .055},
    'washer': {'washer_m12': .024, 'washer_m16': .030,
               'washer_m20': .037, 'washer_m33': .060},
    'bolt': {'bolt_m16x50': .024, 'bolt_m24x70': .036, 'bolt_m30x100': .046},
}


def estimate_metric_size(family, views, xyz, known_name=None, confidence=0.0):
    """Use goal-assignment view tuples, preserving strong existing identities.

    Each view is (eye, ray, confidence, camera_from_fixture, mask). xyz must
    already satisfy the calibrated multi-view geometry gate. Returned area
    is in camera-facing square metres. It is not a physical surface area.
    """
    result = {'identity': None, 'candidates': [], 'extent_range_m': None,
              'views': 0, 'reason': 'insufficient_metric_views'}
    if known_name and confidence >= .5:
        return dict(result, identity=known_name, reason='confident_identity_preserved')
    measurements = []
    for row in views:
        camera, mask = row[3], np.asarray(row[4], dtype=np.uint8)
        depth = float((np.asarray(camera['rotation']) @ xyz + camera['translation'])[2])
        focal = float(camera['focal'])
        if depth <= 0 or focal <= 0 or np.count_nonzero(mask) < 20:
            continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        _, extents, _ = cv2.minAreaRect(contour)
        short, long = sorted(extents)
        if short <= 2 or long <= 2:
            continue
        scale = depth / focal
        # Severe foreshortening and partial silhouettes cannot identify a size.
        if family in ('nut', 'washer') and short / long < .8:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        extent = short * scale if family == 'bolt' else 2 * radius * scale
        uncertainty = 2 * scale + .04 * extent
        if family == 'nut':
            # Hexagon circumdiameter to across-flats. Unknown in-plane yaw
            # is bounded by the circumcircle, with additional perspective slack.
            extent *= np.cos(np.pi / 6)
            uncertainty += .04 * extent
        measurements.append((extent, uncertainty, np.count_nonzero(mask) * scale**2))
    if len(measurements) < 2:
        return result
    values = np.array([m[0] for m in measurements])
    center = float(np.median(values))
    inliers = [m for m in measurements if abs(m[0] - center) <= .002 + .06 * center]
    if len(inliers) < 2:
        return dict(result, reason='views_disagree')
    low = max(0.0, max(m[0] - m[1] for m in inliers))
    high = min(m[0] + m[1] for m in inliers)
    if low > high:
        return dict(result, reason='metric_intervals_disagree')
    # Whole-bolt masks only support a projected transverse extent.
    # A head/shank interpretation needs independent orientation evidence.
    nominals = {} if family == 'bolt' else NOMINAL_OUTER_M.get(family, {})
    candidates = [name for name, extent in nominals.items()
                  if low <= extent <= high]
    precise = (high - low) <= .24 * center
    unique = (len(candidates) == 1 and precise
              and abs(NOMINAL_OUTER_M[family][candidates[0]] - center) <= .05 * center)
    return dict(result, identity=candidates[0] if unique else None,
                candidates=candidates, extent_range_m=[low, high],
                measurement_kind='projected_transverse_extent' if family == 'bolt' else 'outer_diameter' if family == 'washer' else 'across_flats',
                measured_extent_m=center, projected_area_m2=float(np.median([m[2] for m in inliers])),
                views=len(inliers), reason='unique_metric_candidate' if unique else 'ambiguous_or_unknown_metric_size')
