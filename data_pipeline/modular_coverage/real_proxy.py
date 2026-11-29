"""Audited real demonstrations with explicit achieved-state labels and terminal goals."""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import time
import numpy as np
from PIL import Image

CAMERAS = ('wrist', 'left', 'right')
REVISION = '39a058fa0a71ab0ae60dbdc14a83bab9e4964551'
SEMANTICS = 'next_achieved_measured_joint_positions_rad_and_current_absolute_gripper'


def rgb(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.mode != 'RGB' or image.size != (640, 360):
            raise ValueError('Expected native RGB640x360')
        return np.asarray(image).copy()


def export(source, intake, output, repo_id):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    started = time.monotonic()
    source = Path(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != intake['source_sha256'] or intake['curation_outcome'] != 'task_success':
        raise ValueError('Require the pinned, curated successful human source')
    raw = json.loads(source.read_text())
    expected_names = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
    if raw['joint_names'] != expected_names or raw['step_s'] != .05:
        raise ValueError('Unexpected source joints or rate')
    rows = raw['steps']
    if len(rows) < 2:
        raise ValueError('Need a terminal next-state observation')
    joints = np.asarray([row['proprio']['joint_pos'] for row in rows], dtype=np.float64)
    if joints.shape != (len(rows), 6) or not np.isfinite(joints).all() or (np.abs(np.diff(joints[:, 5])) > np.pi).any():
        raise ValueError('Unexpected numeric data or a new J6 discontinuity')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Immutable real proxy partition already exists')
    root = output / 'train'
    features = {
        'observation.state': dict(dtype='float32', shape=(7,), names=expected_names + ['gripper_opening']),
        'action': dict(dtype='float32', shape=(7,), names=expected_names + ['gripper_opening']),
    }
    for prefix in ('', 'goal_'):
        for camera in CAMERAS:
            features['observation.images.' + prefix + camera] = dict(dtype='video', shape=(360, 640, 3), names=['height', 'width', 'channels'])
    dataset = LeRobotDataset.create(repo_id=repo_id, root=root, fps=20, robot_type='ur12e_robotiq_2f140', features=features, use_videos=True, video_backend='pyav', rgb_encoder=RGBEncoderConfig(vcodec='h264', crf=18, g=20, preset='fast'), image_writer_threads=4, streaming_encoding=True, encoder_threads=1)
    goals = {camera: rgb(rows[-1]['images'][camera]) for camera in CAMERAS}
    provenance = root / 'provenance'
    provenance.mkdir()
    frames_path = provenance / '000000.jsonl'
    # The task text uses the recorded task identity and does not claim a missing original instruction.
    instruction = {'bolt_to_tray': 'Place the recorded part in the tray.', 'bolt_to_fixture': 'Insert the recorded bolt in its matching hole.', 'nut_to_fixture': 'Place the recorded nut in its matching hex pocket.'}[intake['task_id']]
    try:
        with frames_path.open('w') as trace:
            for index, row in enumerate(rows[:-1]):
                state = [*joints[index], row['proprio']['gripper']]
                action = [*joints[index + 1], row['gripper_command']]
                if not 0 <= action[6] <= 1 or not 0 <= state[6] <= 1:
                    raise ValueError('Unexpected gripper calibration')
                record = {'observation.state': np.asarray(state, dtype=np.float32), 'action': np.asarray(action, dtype=np.float32), 'task': instruction}
                for camera in CAMERAS:
                    record['observation.images.' + camera] = rgb(row['images'][camera])
                    record['observation.images.goal_' + camera] = goals[camera]
                dataset.add_frame(record)
                trace.write(json.dumps(dict(frame_index=index, timestamp=index / 20, raw_timestamp=row['t'], observation_state=state, action=action), allow_nan=False) + '\n')
        dataset.save_episode()
    finally:
        dataset.finalize()
    episode = dict(intake, source='real_human_terminal_goal_proxy', parent_id='real39a058fa-' + raw['episode_id'], episode_id=raw['episode_id'], instruction=instruction, instruction_provenance='task annotation template', frames=len(rows)-1, lerobot_episode_index=0, raw_frames_file='provenance/000000.jsonl', raw_frames_sha256=hashlib.sha256(frames_path.read_bytes()).hexdigest(), goal_provenance=dict(source='last_raw_json_observation', raw_frame_index=len(rows)-1, raw_timestamp=rows[-1]['t'], rgb_sha256={camera: hashlib.sha256(image.tobytes()).hexdigest() for camera, image in goals.items()}))
    manifest = provenance / 'episodes.json'
    manifest.write_text(json.dumps([episode], indent=2) + '\n')
    result = dict(schema_version='rc-real-proxy-v1', test_fixture=False, source_revision=REVISION, action_semantics=SEMANTICS, fps=20, camera_order=list(CAMERAS), image_storage='h264_crf18_gop20', goal_semantics='last_raw_json_observation_proxy', simulation_snapshot_eligible=False, extra_wrap_corrections_applied=0, calibration=dict(joint_order='verified against event names', commanded_targets='unavailable', palm_frame='older source convention unmatched', camera_timing='native source order with hardware jitter'), partitions=dict(train=dict(root=str(root), repo_id=repo_id, episodes=1, frames=len(rows)-1, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())), export_seconds=time.monotonic()-started)
    (output / 'conversion.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, json.loads(args.intake.read_text()), args.output, args.repo_id), indent=2))
