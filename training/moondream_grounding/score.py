"""Fit two small logistic heads on train parents, and evaluate frozen arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .constants import CAMERAS, GEOMETRY_SHA
from .features import extract
from .panel import SPLITS

ARMS = ("geometry", "frozen_moondream_geometry", "fit_geometry", "fit_moondream_geometry")
GEO_DIMS = (4, 2)


def read(path):
    return json.loads(path.read_text())


def vision_rows(path):
    rows, run = {}, {}
    for line in path.read_text().splitlines():
        prefix, _, payload = line.partition(" ")
        if prefix == "INFERRED":
            row = json.loads(payload)
            split = rows.setdefault(row["split"], {})
            if row["image_sha256"] != Path(row["image"]).stem or row["image"] in split:
                raise ValueError("Repeated or misidentified inference frame")
            split[row["image"]] = row
        elif prefix in ("LAUNCH", "LOADED", "RESOURCES", "EXIT"):
            run[prefix.lower()] = json.loads(payload)
    if run.get("exit", {}).get("code") != 0:
        raise ValueError("Incomplete GPU run")
    return rows, run


def validate_split(root, split):
    manifest = read(root / "manifest.json")
    for name, digest in manifest["digests"].items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed dataset file: {split}/{name}")
    start, count, rooms = SPLITS[split]
    ids = {row["seed"] for row in manifest["parents"]}
    if ids != set(range(start, start+count)) or set(rooms) != {row["room"] for row in manifest["parents"]}:
        raise ValueError("Parent or room split has changed")
    return ids


def identify(xy, labels):
    choices = sorted((float(np.linalg.norm(np.asarray(xy)-ann["xyz"][:2])), name)
                     for name, ann in labels.items())
    if choices[0][0] <= .050 and choices[1][0] - choices[0][0] >= .009:
        return choices[0][1]
    return "unknown"


def point_result(point, view, labels, target):
    visible = {name: ann["views"][view] for name, ann in labels.items()
               if view in ann["views"] and ann["views"][view]["pixels"] >= 12}
    if target not in visible:
        return "target_not_visible"
    if point is None:
        return "no_point"
    inside = []
    for name, ann in visible.items():
        xmin, ymin, xmax, ymax = ann["box"]
        x, y = point
        if xmin-5 <= x <= xmax+5 and ymin-5 <= y <= ymax+5:
            inside.append((float(np.linalg.norm(point-ann["xy"])), name))
    if not inside:
        return "off_target"
    return "correct" if min(inside)[1] == target else "decoy"


def rows_for(root, split, has_vision, inference):
    observations = read(root / "observations.json")
    labels = {row["id"]: row for row in read(root / "labels.json")}
    visions = {path: row["results"] for path, row in inference.items()}
    if has_vision:
        expected = {row["image"]: {q["id"] for q in row["queries"]} for row in read(root / "packet.json")}
        if expected != {name: set(queries) for name, queries in visions.items()}:
            raise ValueError(f"Missing model prompts or response frames for {split}")
    for inputs in observations:
        req, sources, seats, source_points, seat_points = extract(inputs, root, visions)
        truth = labels[inputs["id"]]
        part = truth["actual_goal"][0]
        expected = truth["expected"]
        for row in sources:
            row["part"] = identify(row["xy"], truth["current_parts"])
        raw = {}
        if has_vision and expected:
            for phase, results, annotations in (("source", source_points, truth["current_parts"]),
                                                 ("seat", seat_points, truth["goal_parts"])):
                raw[phase] = {view: point_result(results.get(view), view, annotations, part) for view in CAMERAS}
        yield dict(id=inputs["id"], split=split, parent=truth["parent"], family=truth["family"],
                   room=truth["room"], expected=expected, requested_seat=req.seat,
                   actual_goal=truth["actual_goal"], sources=sources, seats=seats, raw=raw)


def training_labels(train, features, label_at, row_label, width):
    values, targets, weights = [], [], []
    for row in train:
        candidates = row[features]
        if row["expected"] is None or not candidates:
            continue
        labels = [int(c[row_label] == row["expected"][label_at]) for c in candidates]
        if sum(labels) != 1:
            continue
        values.extend(c["features"][:width] for c in candidates)
        targets.extend(labels)
        weights.extend([1. / len(candidates)] * len(candidates))
    return values, targets, weights


def fit(train, use_vision):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    result = []
    evidence = []
    for items, label, field, width in (("sources", 0, "part", GEO_DIMS[0]), ("seats", 1, "seat", GEO_DIMS[1])):
        width += 2 * use_vision
        xs, ys, ws = training_labels(train, items, label, field, width)
        scaler = StandardScaler().fit(xs, sample_weight=ws)
        estimator = LogisticRegression(C=.5, max_iter=500, random_state=0)
        estimator.fit(scaler.transform(xs), ys, sample_weight=ws)
        result.append((scaler, estimator, width))
        evidence.append(dict(role=items, n=len(ys), positives=sum(ys), variables=width,
                             center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                             coef=estimator.coef_[0].tolist(), intercept=float(estimator.intercept_[0])))
    return result, evidence


def untrained(features, role, use_vision):
    if role == "source":
        geometry = float(np.dot(features[:4], [.63, .10, .21, .06]))
        point = .80*features[4] + .20*features[5]
    else:
        geometry = max(features[0], .80*features[1])
        point = .80*features[2] + .20*features[3]
    return .65*geometry + .35*point if use_vision else geometry


def decide(row, arm, models=None):
    source_rows, seat_rows = row["sources"], row["seats"]
    chosen = []
    accepted = []
    missing = []
    for i, (candidates, role) in enumerate(((source_rows, "source"), (seat_rows, "seat"))):
        if not candidates:
            missing.append(role)
            chosen.append({})
            accepted.append(False)
            continue
        if models:
            scaler, estimator, width = models[i]
            scores = estimator.predict_proba(scaler.transform([c["features"][:width] for c in candidates]))[:, 1]
            minimum, margin = (.36, .08) if i == 0 else (.18, .045)
        else:
            vision = arm == "frozen_moondream_geometry"
            scores = [untrained(c["features"], role, vision) for c in candidates]
            minimum, margin = (.36, .09) if i == 0 else (.125, .035)
        order = np.argsort(-np.asarray(scores), kind="stable")
        best = candidates[order[0]]
        confident = scores[order[0]] >= minimum and (len(order) == 1 or
                    scores[order[0]] - scores[order[1]] >= margin)
        if i == 0:
            changed, _, relation = best["features"][:3]
            confident &= changed >= .32 and relation > 0
        else:
            confident &= best["seat"] == row["requested_seat"] and max(best["features"][:2]) >= .085
        chosen.append(best)
        accepted.append(bool(confident))
    source, seat = chosen
    return dict(source=source["part"] if all(accepted) else None,
                seat=seat["seat"] if all(accepted) else None, raw_source=source.get("part"),
                raw_seat=seat.get("seat"), source_xy=source.get("xy"),
                reason=None if all(accepted) else ("missing " + ", ".join(missing) if missing
                                                   else "confidence or text/goal disagreement"))


def metrics(items):
    counts = Counter()
    for row, out in items:
        subject = row["expected"]
        selected = out["source"]
        counts["cases"] += 1
        counts["abstentions"] += selected is None
        if subject is None:
            counts["contradictions"] += 1
            counts["contradiction_abstentions"] += selected is None
            counts["contradiction_selections"] += selected is not None
        else:
            part, seat = subject
            counts["positives"] += 1
            counts["correct_pair"] += (selected, out["seat"]) == (part, seat)
            counts["positive_abstentions"] += selected is None
            counts["object_decoy"] += selected not in (None, part, "unknown")
            counts["unknown_source"] += selected == "unknown"
            counts["wrong_seat"] += out["seat"] not in (None, seat)
            counts["raw_object_correct"] += out["raw_source"] == part
            counts["raw_seat_correct"] += out["raw_seat"] == seat
            counts["raw_pair_correct"] += (out["raw_source"], out["raw_seat"]) == (part, seat)
            counts["object_in_candidates"] += any(x["part"] == part for x in row["sources"])
            counts["seat_in_candidates"] += any(x["seat"] == seat for x in row["seats"])
    return dict(counts)


def summarize_points(rows):
    report = {}
    for phase in ("source", "seat"):
        report[phase] = {}
        for view in CAMERAS:
            report[phase][view] = dict(Counter(r["raw"][phase][view] for r in rows if r["raw"]))
    return report


def timing(rows, run):
    ordered = [row for split in rows.values() for row in split.values()]
    warmed = ordered[1:]
    queries = [q["ms"] for row in warmed for q in row["results"].values()]
    return dict(**run, number_of_images=len(ordered),
        first_encode_ms=ordered[0]["encode_ms"], first_query_ms=next(iter(ordered[0]["results"].values()))["ms"],
        warmed_encode_ms={str(p): float(np.percentile([r["encode_ms"] for r in warmed], p)) for p in (50, 95)},
        warmed_point_ms={str(p): float(np.percentile(queries, p)) for p in (50, 95)})


def main():
    import cv2

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--inference", type=Path)
    parser.add_argument("--final", action="store_true", help="Open the final holdout after freezing methods")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    splits = ("train", "dev", "final") if args.final else ("train", "dev")
    parents = set()
    for split in splits:
        ids = validate_split(args.dataset / split, split)
        if ids.intersection(parents):
            raise ValueError("A parent has leaked across splits")
        parents |= ids
    inference, run = vision_rows(args.inference) if args.inference else ({}, {})
    rows = {split: list(rows_for(args.dataset / split, split, args.inference, inference.get(split, {})))
            for split in splits}
    arms = ARMS if args.inference else ("geometry", "fit_geometry")
    models, versions = {}, {}
    for arm in (name for name in arms if name.startswith("fit_")):
        models[arm], versions[arm] = fit(rows["train"], arm == "fit_moondream_geometry")
    report = dict(geometry=GEOMETRY_SHA, model_runtime=timing(inference, run) if run else None,
                  heads=versions, splits={}, rows={})
    for split, cases in rows.items():
        report["splits"][split] = dict(raw_points=summarize_points(cases), arms={})
        for arm in arms:
            paired = [(row, decide(row, arm, models.get(arm))) for row in cases]
            stats = metrics(paired)
            stats["by_family"] = {family: metrics([(r, o) for r, o in paired if r["family"] == family])
                                  for family in sorted({r["family"] for r in cases})}
            report["splits"][split]["arms"][arm] = stats
            for row, outcome in paired:
                report["rows"].setdefault(row["id"], dict(case=row, arms={}))["arms"][arm] = outcome
    with args.result.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
