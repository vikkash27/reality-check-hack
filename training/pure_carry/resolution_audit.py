"""Evaluation-only visible target support at input and feature-map resolutions."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.challengers.pure_vla.benchmark import VIEWS, native_cases, reset
from training.fastener_detector.capture import annotations, render_masks, WIDTH, HEIGHT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    target = parser.parse_args().output
    result = []
    for seed, room, task, _, _ in native_cases():
        if seed == 7688101:
            continue
        env = reset(task, seed, room)
        try:
            labels = annotations(env)
            for camera in VIEWS:
                _, visible = render_masks(env, camera, labels)
                for goal in env.task.goals:
                    seen = visible.get(goal.part)
                    row = dict(seed=seed, camera=camera, target=goal.part, visible=bool(seen))
                    if seen:
                        x0, y0, x1, y1 = seen['box']
                        w, h = x1-x0+1, y1-y0+1
                        row.update(source_pixels=seen['pixels'], source_box=seen['box'],
                                   input_box_wh=[96*w/WIDTH,54*h/HEIGHT],
                                   feature_map_box_wh=[12*w/WIDTH,7*h/HEIGHT],
                                   input_area_px_equivalent=seen['pixels']*96*54/(WIDTH*HEIGHT))
                    result.append(row)
        finally:
            env.close()
    target.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
