"""CPU-only validation of the observation-before-action rc-teacher-v1 contract."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

CAMERAS = ('wrist', 'left', 'right')
SPLITS = {'train_v1': 'train', 'train': 'train', 'val': 'val', 'validation': 'val', 'test': 'test', 'eval': 'test'}
JOINT_NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')
STATE_NAMES = (*JOINT_NAMES, 'gripper')


def vector(value, size, field):
    if not isinstance(value, (tuple, list)) or len(value) != size:
        raise ValueError(f'{field}: expected {size} values')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError(f'{field}: expected finite numbers')
    return [float(x) for x in value]


def image_path(base, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError('image paths must be relative to episode.json')
    target = (base / value).resolve()
    if not target.is_relative_to(base.resolve()) or not target.is_file():
        raise ValueError(f'image missing or outside episode directory: {value}')
    return target


def validate_episode(path):
    path = Path(path).resolve()
    episode = json.loads(path.read_text())
    if episode.get('schema_version') != 'rc-teacher-v1':
        raise ValueError(f'{path}: expected rc-teacher-v1')
    for key in ('episode_id', 'parent_id', 'task_id', 'room_id'):
        if not isinstance(episode.get(key), str) or not episode[key].strip():
            raise ValueError(f'{path}: missing {key}')
    if episode.get('source') != 'simulator_teacher':
        raise ValueError('Only fresh simulator_teacher records are supported; audit human demonstrations separately')
    if isinstance(episode.get('seed'), bool) or not isinstance(episode.get('seed'), int):
        raise ValueError('seed must be an integer')
    if episode.get('split') not in SPLITS:
        raise ValueError(f'unsupported split: {episode.get("split")}')
    episode['source_split'] = episode.get('source_split', episode['split'])
    episode['split'] = SPLITS[episode['split']]
    for key in ('success', 'accepted', 'replay_verified'):
        if type(episode.get(key)) is not bool:
            raise ValueError(f'{key} must be an explicit boolean')
    stop = episode.get('protective_stop')
    if stop is not None and type(stop) is not bool and not isinstance(stop, dict):
        raise ValueError('protective_stop must be None, boolean or engine stop details')
    eligible = all(episode[k] for k in ('success', 'accepted', 'replay_verified')) and not bool(stop)
    if not eligible:
        return episode, False
    for key in ('instruction', 'phrase_id'):
        if not isinstance(episode.get(key), str) or not episode[key].strip():
            raise ValueError(f'Accepted record requires {key}')
    if episode.get('fps') != 20:
        raise ValueError('20 Hz required; never resample target history silently')
    for key in ('source_manifest_sha256', 'source_pack_sha256'):
        value = episode.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'{key} must identify the immutable source')
    previous = vector(episode.get('initial_command_target'), 6, 'initial_command_target')
    frames = episode.get('frames')
    if not isinstance(frames, list) or not frames:
        raise ValueError('accepted episodes must contain aligned frames')
    goals = episode.get('goal_images', {})
    for camera in CAMERAS:
        image_path(path.parent, goals.get(camera))
    for index, frame in enumerate(frames):
        timestamp = frame.get('timestamp')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or abs(timestamp - index / 20) > 1e-6:
            raise ValueError(f'frame {index}: expected timestamp={index / 20}')
        if frame.get('status') != 'applied':
            raise ValueError(f'frame {index}: accepted frames must have applied status')
        if 'command_target_before' in frame and vector(frame['command_target_before'], 6, 'command_target_before') != previous:
            raise ValueError(f'frame {index}: pre-action target disagrees with history')
        state = vector(frame.get('observation_state'), 7, f'frame {index} observation_state')
        target = vector(frame.get('command_target'), 7, f'frame {index} command_target')
        applied = vector(frame.get('applied_increment'), 7, f'frame {index} applied_increment')
        for key, row in [('state', state), ('target', target), ('applied', applied)]:
            if not 0 <= row[6] <= 1:
                raise ValueError(f'frame {index}: {key} gripper must be absolute [0,1]')
        if abs(target[6] - applied[6]) > 1e-6:
            raise ValueError(f'frame {index}: applied gripper does not equal commanded gripper')
        for joint in range(6):
            delta = target[joint] - previous[joint]
            if abs(delta - applied[joint]) > 1e-6:
                raise ValueError(f'frame {index} joint {joint}: target history disagrees with applied_increment')
            if abs(applied[joint]) > .050001:
                raise ValueError(f'frame {index}: applied increment exceeds event limit; inspect discontinuities, do not unwrap')
            limit = 2.792526803190927 if joint == 2 else 6.28319
            if abs(target[joint]) > limit + 1e-6:
                raise ValueError(f'frame {index}: commanded target outside event limit')
        previous = target[:6]
        for camera in CAMERAS:
            image_path(path.parent, frame.get('images', {}).get(camera))
    return episode, True


def audit(paths):
    """Audit ALL candidate paths together before exporting any partition."""
    rows, seen_ids, partitions = [], set(), {}
    counts = {'attempted': 0, 'successful': 0, 'accepted': 0, 'excluded': 0, 'unsupported': 0}
    for path in sorted(map(Path, paths)):
        episode, eligible = validate_episode(path)
        if episode['episode_id'] in seen_ids:
            raise ValueError(f'duplicate episode_id {episode["episode_id"]}')
        seen_ids.add(episode['episode_id'])
        # Apply to excluded records too, so a failed held-out attempt cannot leak
        # via a later successful retry carrying the same partition identity.
        for key in ('parent_id', 'room_id', 'phrase_id', 'seed'):
            if key not in episode:
                if eligible:
                    raise ValueError(f'Accepted episode missing {key}')
                continue
            identity = (key, episode[key])
            if identity in partitions and partitions[identity] != episode['split']:
                raise ValueError(f'{key} {episode[key]!r} crosses partitions')
            partitions[identity] = episode['split']
        counts['attempted'] += 1
        counts['successful'] += int(episode['success'])
        counts['accepted' if eligible else 'excluded'] += 1
        counts['unsupported'] += int(episode.get('unsupported') is True or episode.get('status') == 'unsupported')
        rows.append((path.resolve(), episode, eligible))
    if not rows:
        raise ValueError('No episode.json inputs')
    return rows, counts


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
