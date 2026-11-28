"""Generate visual pre-label proposals with an authenticated Codex CLI.

Requires OpenCV and Pillow. Model sees sampled public camera frames and goal images.
Outputs remain predictions pending human review. No scoring metadata is loaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

EVENTS = ['initial_pose_flat', 'initial_pose_on_edge', 'contact', 'acquired', 'lifted',
          'released', 'seated', 'rim_rest', 'outside_pocket', 'indeterminate']
FAILURES = ['none_observed', 'premature_close', 'missed_grasp', 'wrong_object', 'slip',
            'orientation', 'rim_landing', 'outside_pocket', 'unresolved']
ASSESSMENTS = ['visible', 'contradicted', 'occluded', 'uncertain']


def response_schema():
    fields = {
        'start_frame': {'type': 'integer', 'minimum': 0},
        'end_frame': {'type': 'integer', 'minimum': 0},
        'event': {'type': 'string', 'enum': EVENTS},
        'first_failure': {'type': 'string', 'enum': FAILURES},
        'assessment': {'type': 'string', 'enum': ASSESSMENTS},
        'camera_roles': {'type': 'array', 'items': {'type': 'string', 'enum': ['wrist', 'left', 'right']}},
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
        'note': {'type': 'string'},
    }
    return {'type': 'object', 'additionalProperties': False, 'required': ['events'],
            'properties': {'events': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': list(fields), 'properties': fields}}}}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_frames(video, target, sample_count):
    import cv2
    from PIL import Image, ImageDraw
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot decode {video}')
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sorted({round(i * (count - 1) / (sample_count - 1)) for i in range(sample_count)})
    images = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f'Cannot read frame {frame_index}')
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # Full original three-view width preserves the small nut and pocket details.
        label = Image.new('RGB', (image.width, image.height + 36), '#e5e5e5')
        label.paste(image, (0, 36))
        ImageDraw.Draw(label).text((15, 8), f'VIDEO FRAME {frame_index} (zero based)', fill='black')
        images.append(label)
    capture.release()
    paths = []
    for start in range(0, len(images), 4):
        batch = images[start:start + 4]
        sheet = Image.new('RGB', (batch[0].width, sum(image.height for image in batch)))
        offset = 0
        for image in batch:
            sheet.paste(image, (0, offset))
            offset += image.height
        path = target / f'samples-{start // 4}.jpg'
        sheet.save(path, quality=94)
        paths.append(path)
    return count, indices, paths


def prelabel(packet, clip, output, model, samples, timeout):
    clip_id = clip['clip_id']
    target = output / clip_id
    target.mkdir(exist_ok=False)
    video = packet / clip['video']
    digest = sha256(video)
    if digest != clip['video_sha256']:
        raise ValueError(f'Video hash mismatch for {clip_id}')
    for key, hash_key in [('goal_reference', 'goal_sha256'), ('frame_map', 'frame_map_sha256')]:
        if sha256(packet / clip[key]) != clip[hash_key]:
            raise ValueError(f'{key} hash mismatch for {clip_id}')
    count, indices, sheets = prepare_frames(video, target, samples)
    schema = target / 'response-schema.json'
    schema.write_text(json.dumps(response_schema()))
    prompt = (
        'You are a visual annotation model. Use ONLY attached images. Do not call tools or inspect files. '
        'The first image is the three-view goal, then temporal contact sheets of a video. '
        'Camera order is wrist, left, right. Each row labels the EXACT ZERO-BASED VIDEO FRAME. '
        f'Instruction: {clip["instruction"]}\n'
        f'Frames sampled: {indices}. Total frames: {count}, 20 fps. '
        'Classify requested nut initial pose, acquisition, lift, release, and final resting placement '
        'where visible. Cite camera roles and concrete pixel evidence in notes. '
        'Compare goal and observed placement. A nut resting on pocket rim differs from inside. '
        'Use uncertain/occluded and low confidence when small details cannot be resolved. '
        'Never infer simulator success or hidden geometry. Do not assume every clip failed. '
        'Only claim first failure if visible evidence supports it. Otherwise use unresolved or none_observed. '
        'Return 1-8 event proposals. Use sample frames for observations. If transition occurred between '
        'samples, bracket its interval using adjacent sampled frame indices and explain uncertainty. '
        'Never invent exact transition frames. Return only the schema JSON.'
    )
    (target / 'prompt.txt').write_text(prompt)
    isolated = Path(tempfile.mkdtemp(prefix='encord-vision-'))
    result_path = target / 'model-response.json'
    command = ['codex', 'exec', '--ignore-user-config', '--ephemeral', '--skip-git-repo-check',
               '--sandbox', 'read-only', '--model', model, '--cd', str(isolated),
               '--output-schema', str(schema), '--output-last-message', str(result_path)]
    for image_path in [packet / clip['goal_reference'], *sheets]:
        command.extend(['--image', str(image_path)])
    command.extend(['--', prompt])
    start = time.monotonic()
    with (target / 'execution.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    events = json.loads(result_path.read_text())['events']
    with (packet / clip['frame_map']).open() as mapping_file:
        mapping = list(csv.DictReader(mapping_file))
    if len(mapping) != count:
        raise ValueError('Video and frame map lengths disagree')
    for event in events:
        a, b = event['start_frame'], event['end_frame']
        if not 0 <= a <= b < count:
            raise ValueError(f'Invalid frame interval {a}-{b}')
        if a not in indices or b not in indices:
            raise ValueError('Model invented an unsampled transition frame')
        event['source_observation_step'] = int(mapping[a]['source_observation_step'])
        event['source_control_step'] = int(mapping[a]['source_control_step'])
        event['review_status'] = 'prediction_pending_human_review'
    return {'clip_id': clip_id, 'sha256': digest, 'frame_count': count,
            'sampled_frames': indices, 'elapsed_seconds': round(time.monotonic() - start, 2),
            'events': events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='gpt-6.2-sol')
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--clip', help='Run one clip ID, otherwise all queue entries')
    args = parser.parse_args()
    if not args.model.startswith('gpt-6.2'):
        parser.error('This project run requires a GPT-6.2 model')
    if args.samples < 2:
        parser.error('At least two sampled frames are required')
    args.packet = args.packet.resolve()
    args.output = args.output.resolve()
    queue = json.loads((args.packet / 'queue.json').read_text())
    clips = [clip for clip in queue['clips'] if not args.clip or clip['clip_id'] == args.clip]
    if not clips:
        parser.error('Requested clip ID is absent')
    if args.output.exists():
        parser.error('Use a new output directory for each prediction batch')
    args.output.mkdir(parents=True)
    report = {'schema_version': 1, 'model_id': args.model, 'clips': []}
    for clip in clips:
        report['clips'].append(prelabel(args.packet, clip, args.output, args.model, args.samples, args.timeout))
        (args.output / 'predictions.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{clip["clip_id"]}: {len(report["clips"][-1]["events"])} proposed events', flush=True)


if __name__ == '__main__':
    main()
