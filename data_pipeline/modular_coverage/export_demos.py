"""Export immutable compact recorder archives and aggregate LeRobot v3 shards."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import time
import uuid


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export(receipts, output, repo_id):
    from data_pipeline.modular_coverage.compact import materialize_episode
    from training.modular_imitation.convert import convert
    started = time.monotonic()
    contract = json.loads((Path(__file__).resolve().parents[2] / 'configs/modular_coverage/manifest.json').read_text())
    train_tasks = {row['task_id'] for row in contract['tasks'] if row['v1_split'] == 'train'}
    reserved = set(contract['reserved_seeds'])
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        paths = []
        for row in receipts:
            archive = Path(row['output'])
            if not row['accepted'] or digest(archive) != row['archive_sha256']:
                raise ValueError('Archive admission/hash failure')
            with tarfile.open(archive) as tar:
                tar.extractall(temporary, filter='data')
            episode = temporary / row['parent_id']
            metadata = json.loads((episode / 'episode.json').read_text())
            if metadata['task_id'] not in train_tasks or metadata['seed'] in reserved or metadata['room_id'] == 'office' or metadata['source_split'] != 'train_v1':
                raise ValueError('Training split admission failure')
            materialize_episode(episode)
            paths.append(episode / 'episode.json')
        result = convert(paths, output, repo_id, videos=True)
    manifest_path = Path(output) / 'train/provenance/episodes.json'
    manifest = json.loads(manifest_path.read_text())
    by_parent = {row['parent_id']: row for row in receipts}
    for entry in manifest:
        source = by_parent[entry['parent_id']]
        entry.update(source_archive=source['output'], source_archive_sha256=source['archive_sha256'])
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    result['partitions']['train']['manifest_sha256'] = digest(manifest_path)
    result['split_certification'] = dict(held_out_combinations=0, reserved_evaluation_seeds=0, office_rooms=0, source_manifest_sha256=digest(Path(__file__).resolve().parents[2] / 'configs/modular_coverage/manifest.json'))
    result['export_seconds'] = time.monotonic() - started
    result['bytes'] = sum(path.stat().st_size for path in Path(output).rglob('*') if path.is_file())
    (Path(output) / 'conversion.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def aggregate(shards, output, repo_id):
    from lerobot.datasets.aggregate import aggregate_datasets
    started = time.monotonic()
    output = Path(output)
    roots = [Path(shard) / 'train' for shard in shards]
    conversions = [json.loads((Path(shard) / 'conversion.json').read_text()) for shard in shards]
    if output.exists():
        raise FileExistsError('Immutable snapshot already exists')
    aggregate_datasets(repo_ids=[row['partitions']['train']['repo_id'] for row in conversions], aggr_repo_id=repo_id + '-train', roots=roots, aggr_root=output / 'train', concatenate_videos=False, concatenate_data=False)
    provenance = output / 'train/provenance'
    provenance.mkdir()
    manifest = []
    parents, seeds = set(), set()
    for root in roots:
        for entry in json.loads((root / 'provenance/episodes.json').read_text()):
            if entry['parent_id'] in parents or (entry.get('seed') is not None and entry['seed'] in seeds):
                raise ValueError('Duplicate parent or seed across shards')
            parents.add(entry['parent_id'])
            if entry.get('seed') is not None:
                seeds.add(entry['seed'])
            source = root / entry['raw_frames_file']
            if digest(source) != entry['raw_frames_sha256']:
                raise ValueError('Frame provenance hash differs')
            destination = provenance / f'{len(manifest):06d}.jsonl'
            shutil.copy2(source, destination)
            entry.update(lerobot_episode_index=len(manifest), raw_frames_file=str(destination.relative_to(output / 'train')))
            manifest.append(entry)
    (provenance / 'episodes.json').write_text(json.dumps(manifest, indent=2) + '\n')
    info = json.loads((output / 'train/meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['total_episodes'] != len(manifest):
        raise ValueError('Aggregated v3 episode count differs')
    result = dict(conversions[0])
    result['counts'] = {'attempted': len(manifest), 'successful': len(manifest), 'accepted': len(manifest), 'excluded': 0, 'unsupported': 0}
    result['partitions'] = dict(train=dict(root=str(output / 'train'), repo_id=repo_id + '-train', episodes=len(manifest), frames=info['total_frames'], manifest_sha256=digest(provenance / 'episodes.json')))
    result['source_shards'] = shards
    result['aggregate_seconds'] = time.monotonic() - started
    (output / 'conversion.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def publish(values, output, repo_id, aggregate_mode=False, real_source=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import numpy as np
    output = Path(output)
    lineage = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    certificate = output / 'READY.json'
    if output.exists():
        if not certificate.is_file():
            raise ValueError('Existing final output has no admission certificate')
        ready = json.loads(certificate.read_text())
        if ready['input_sha256'] != lineage:
            raise ValueError('Existing output has different input lineage')
        for relative, expected in ready['files_sha256'].items():
            if digest(output / relative) != expected:
                raise ValueError('Published snapshot file differs: ' + relative)
        return json.loads((output / 'conversion.json').read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / ('.' + output.name + '.staging-' + uuid.uuid4().hex)
    if real_source is not None:
        from data_pipeline.modular_coverage.real_proxy import export as export_real
        result = export_real(real_source, values, staging, repo_id)
    else:
        result = (aggregate if aggregate_mode else export)(values, staging, repo_id)
    partition = result['partitions']['train']
    root = staging / 'train'
    dataset = LeRobotDataset(partition['repo_id'], root=root, download_videos=False, video_backend='pyav')
    manifest = json.loads((root / 'provenance/episodes.json').read_text())
    offsets = []
    offset = 0
    for entry in manifest:
        offsets.append(offset)
        offset += entry['frames']
    if len(dataset) != offset or len(manifest) != partition['episodes']:
        raise ValueError('Reloaded partition size differs')
    for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
        episode_index = max(i for i, begin in enumerate(offsets) if begin <= index)
        entry = manifest[episode_index]
        frame_index = index - offsets[episode_index]
        raw = json.loads((root / entry['raw_frames_file']).read_text().splitlines()[frame_index])
        row = dataset[index]
        np.testing.assert_allclose(row['action'].numpy(), raw.get('command_target', raw.get('action')), atol=3e-7)
        np.testing.assert_allclose(row['observation.state'].numpy(), raw['observation_state'], atol=3e-7)
        if abs(float(row['timestamp']) - raw['timestamp']) > 1e-5 or row['task'] != entry['instruction']:
            raise ValueError('Reloaded timestamp or instruction differs')
        for camera in ('wrist', 'left', 'right', 'goal_wrist', 'goal_left', 'goal_right'):
            pixels = row['observation.images.' + camera].numpy()
            if pixels.shape != (3, 360, 640) or not np.isfinite(pixels).all():
                raise ValueError('Reloaded camera shape/values differ')
    partition['root'] = str(output / 'train')
    result['reload_verified'] = True
    (staging / 'conversion.json').write_text(json.dumps(result, indent=2) + '\n')
    files = {str(path.relative_to(staging)): digest(path) for path in staging.rglob('*') if path.is_file()}
    (staging / 'READY.json').write_text(json.dumps(dict(status='READY', input_sha256=lineage, files_sha256=files, created_unix=time.time()), indent=2) + '\n')
    staging.rename(output)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--real-source', type=Path)
    args = parser.parse_args()
    values = json.loads(args.input.read_text())
    print(json.dumps(publish(values, args.output, args.repo_id, args.aggregate, args.real_source), indent=2))
