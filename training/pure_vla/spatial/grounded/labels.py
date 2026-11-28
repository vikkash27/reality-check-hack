"""Exact trajectory/frame joins for offline geometric supervision."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..broader.fit import read_document
from ..fit import Data, NAMES


def trajectory_labels(data_row, label_row, archive, frame):
    n = len(frame)
    if label_row is None:
        return np.zeros((n, 3), np.float32), np.zeros(n, bool), np.zeros((n, 3), bool)
    for name in ("scene_group", "seed", "split", "trajectory_sha256"):
        if data_row[name] != label_row[name]:
            raise ValueError(f"Geometric label has wrong {name}")
    if not np.array_equal(frame, archive["frame"]):
        raise ValueError("Offset supervision is not at the same pre-action observation")
    xyz, valid, in_frame = (archive[k] for k in ("offset_xyz", "valid", "in_frame"))
    if (xyz.shape != (n, 3) or xyz.dtype != np.float32 or valid.shape != (n,)
            or valid.dtype != bool or in_frame.shape != (n, 3) or in_frame.dtype != bool):
        raise ValueError("Invalid geometric array or validity mask")
    if (not np.isfinite(xyz[valid]).all() or valid.sum() != label_row["valid_count"]
            or valid.any() and not label_row.get("target_id")):
        raise ValueError("Geometric labels and target receipts disagree")
    return xyz, valid, in_frame


class GroundingData(Data):
    def __init__(self, rows, manifest, manifest_sha):
        from hashlib import sha256
        super().__init__(Path("/"), rows)
        index = read_document(manifest, manifest_sha)["records"]
        labels = {r["trajectory_sha256"]: r for r in index}
        if len(labels) != len(index):
            raise ValueError("Duplicate localization trajectory")
        offsets, validity, projections = [], [], []
        trajectory_coverage = []
        for row in rows:
            with np.load(row["file"], allow_pickle=False) as z:
                frame = z["frame"]
            entry = labels.get(row["trajectory_sha256"])
            if entry is None:
                xyz, valid, inside = trajectory_labels(row, None, None, frame)
            else:
                sidefile = (manifest.parent / entry["file"]).resolve()
                if not sidefile.is_relative_to(manifest.parent.resolve()) or sha256(sidefile.read_bytes()).hexdigest()!=entry["sha256"]:
                    raise ValueError("Changed offset sidecar")
                with np.load(sidefile, allow_pickle=False) as z:
                    xyz, valid, inside = trajectory_labels(row, entry, z, frame)
            offsets.append(xyz)
            validity.append(valid)
            projections.append(inside)
            trajectory_coverage.append(dict(trajectory_sha256=row["trajectory_sha256"], scene_group=row["scene_group"],
                                            family=row["family"], source=row["data_source"], present=entry is not None,
                                            target_id=entry.get("target_id") if entry else None,
                                            rows=len(valid), valid=int(valid.sum())))
        xyz, mask = np.concatenate(offsets), np.concatenate(validity)
        self.in_frame = np.concatenate(projections)
        self.offset = torch.from_numpy(xyz).cuda()
        self.offset_valid = torch.from_numpy(mask).cuda()
        self.valid_np = mask
        self.coverage = trajectory_coverage
        self.row_meta = rows

    def coverage_summary(self):
        result = {}
        for r in self.coverage:
            c = result.setdefault(r["source"] + "/" + r["family"], Counter())
            c.update(tracks=1, rows=r["rows"], valid=r["valid"], tracks_missing=int(not r["present"]),
                     tracks_with_valid=int(r["valid"]>0))
        visible = self.in_frame[self.valid_np]
        return dict(by_family=result, valid=int(self.valid_np.sum()), all=len(self.group),
                    labeled_physical_groups=len({r["scene_group"] for r in self.coverage if r["valid"]}),
                    by_phase={name:int(self.valid_np[ix].sum()) for name,ix in zip(NAMES,self.index)},
                    in_frame_wrist_left_right=visible.sum(0).tolist(),
                    number_of_projecting_views=np.bincount(visible.sum(1).astype(int),minlength=4).tolist(),
                    occlusion="Unknown. Geometric image projection does not establish visual line of sight.")
