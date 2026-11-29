"""Convert successful fresh teacher episodes into isolated LeRobot v3 partitions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .records import CAMERAS, STATE_NAMES, audit, image_path, sha256


def convert(paths, output, repo_id, *, fixture=False, videos=False):
    rows, counts = audit(paths)
    if not fixture and any(e.get('test_fixture') is True for _, e, ok in rows if ok):
        raise ValueError('Synthetic test fixtures cannot enter a real training dataset')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Immutable output already exists: {output}')
    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    selected = [(p, e) for p, e, ok in rows if ok]
    if not selected:
        raise ValueError('No accepted successful replay-verified episodes')
    def rgb(path):
        with Image.open(path) as image:
            if image.mode != 'RGB':
                raise ValueError(f'{path}: must already be RGB; no silent conversion')
            return np.asarray(image).copy()
    image = rgb(image_path(selected[0][0].parent, selected[0][1]['frames'][0]['images']['wrist']))
    shape = image.shape
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError('Expected HWC RGB')
    if not fixture and shape != (360, 640, 3):
        raise ValueError(f'Expected event 640x360 RGB, got {shape}')
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (7,), 'names': list(STATE_NAMES)},
        'action': {'dtype': 'float32', 'shape': (7,), 'names': list(STATE_NAMES)},
    }
    for prefix in ('', 'goal_'):
        for camera in CAMERAS:
            features[f'observation.images.{prefix}{camera}'] = {'dtype': 'video' if videos else 'image', 'shape': shape, 'names': ['height', 'width', 'channels']}
    from lerobot.configs.video import RGBEncoderConfig
    encoder = RGBEncoderConfig(vcodec='h264', crf=18, g=20, preset='fast') if videos else None
    output.mkdir(parents=True)
    summary = {'schema_version': 'rc-imitation-v1', 'test_fixture': fixture, 'counts': counts,
               'action_semantics': 'post_action_absolute_commanded_joint_targets_rad_and_absolute_gripper',
               'observation_alignment': 'measured_state_and_current_images_before_action',
               'fps': 20, 'camera_order': list(CAMERAS), 'partitions': {},
               'image_storage': 'h264_crf18_gop20' if videos else 'lossless_parquet_png'}
    for split in ('train', 'val', 'test'):
        episodes = [(p, e) for p, e in selected if e['split'] == split]
        if not episodes:
            continue
        root = output / split
        dataset = LeRobotDataset.create(repo_id=f'{repo_id}-{split}', root=root, fps=20,
                                        robot_type='ur12e_robotiq_2f140', features=features,
                                        use_videos=videos, image_writer_threads=4,
                                        video_backend='pyav' if videos else None, rgb_encoder=encoder,
                                        streaming_encoding=videos, encoder_threads=1 if videos else None)
        provenance = root / 'provenance'
        provenance.mkdir()
        manifest = []
        try:
            for episode_index, (path, episode) in enumerate(episodes):
                goals = {c: rgb(image_path(path.parent, episode['goal_images'][c])) for c in CAMERAS}
                frame_file = provenance / f'{episode_index:06d}.jsonl'
                with frame_file.open('w') as raw:
                    for frame_index, frame in enumerate(episode['frames']):
                        record = {'observation.state': np.asarray(frame['observation_state'], dtype=np.float32),
                                  'action': np.asarray(frame['command_target'], dtype=np.float32),
                                  'task': episode['instruction']}
                        for c in CAMERAS:
                            current = rgb(image_path(path.parent, frame['images'][c]))
                            if current.shape != shape or goals[c].shape != shape:
                                raise ValueError('All current/goal cameras must share identical image dimensions')
                            record[f'observation.images.{c}'] = current
                            record[f'observation.images.goal_{c}'] = goals[c]
                        dataset.add_frame(record)
                        raw.write(json.dumps({'frame_index': frame_index, **frame}, allow_nan=False) + '\n')
                dataset.save_episode()
                manifest.append({'lerobot_episode_index': episode_index,
                                 **{k: v for k, v in episode.items() if k != 'frames'},
                                 'source_episode_path': str(path), 'source_episode_sha256': sha256(path),
                                 'raw_frames_file': str(frame_file.relative_to(root)),
                                 'raw_frames_sha256': sha256(frame_file), 'frames': len(episode['frames'])})
        finally:
            dataset.finalize()
        info = json.loads((root / 'meta/info.json').read_text())
        if info.get('codebase_version') != 'v3.0':
            raise RuntimeError(f'Expected v3.0 output, got {info.get("codebase_version")}')
        (provenance / 'episodes.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        summary['partitions'][split] = {'root': str(root), 'repo_id': f'{repo_id}-{split}',
                                       'episodes': len(episodes), 'frames': sum(x['frames'] for x in manifest),
                                       'manifest_sha256': sha256(provenance / 'episodes.json')}
    (output / 'conversion.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=Path, required=True, help='Root containing all partition episode.json files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--test-fixture', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--videos', action='store_true')
    args = parser.parse_args()
    paths = list(args.episodes.rglob('episode.json'))
    result = audit(paths)[1] if args.audit_only else convert(paths, args.output, args.repo_id, fixture=args.test_fixture, videos=args.videos)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
