"""Strict, run-scoped admission of corrected label shards; no old-output globbing."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def validate_run_id(run_id):
    if not re.fullmatch(r'labels-corrected-[A-Za-z0-9_-]+', run_id):
        raise ValueError('Use a fresh labels-corrected-* run; old pilots are excluded')


def audit_shard(root):
    from training.modular_perception.dataset import verify_shard
    root = Path(root)
    manifest, records = verify_shard(root)
    if manifest['participant_revision'] != manifest['expected_participant_revision']:
        raise ValueError('Missing or incorrect organiser pack revision')
    if len(records) != len(manifest['seeds']) or manifest['images'] != len(records) * 6:
        raise ValueError('Expected exactly six images per seed')
    parents, counts, rooms = set(), Counter(), Counter()
    for record in records:
        if record['parent_id'] in parents:
            raise ValueError('Duplicate parent within shard')
        parents.add(record['parent_id'])
        room, split = record['episode']['room'], record['split']
        if room == 'office' and split != 'val':
            raise ValueError('Office must be validation only')
        if room != 'office' and manifest['split_override'] == 'train' and split != 'train':
            raise ValueError('Non-office train task assigned to incorrect split')
        if len(record['frames']) != 6:
            raise ValueError('Expected exactly six unique role/view frames')
        counts[split] += 6
        rooms[room] += 1
    return dict(images=manifest['images'], parents=manifest['parents'], counts=dict(counts),
                rooms=dict(rooms), parent_ids=sorted(parents),
                manifest_sha256=sha256((root / 'manifest.json').read_bytes()).hexdigest(),
                hashes_verified=len(manifest['files']))


def make_allowlist(results, run_id):
    validate_run_id(run_id)
    prefix = '/data/frames/' + run_id + '/'
    counts, rooms, parents = Counter(), Counter(), set()
    sources = []
    for result in results:
        if not result['output'].startswith(prefix):
            raise ValueError('Shard is outside the sole allowed fresh run')
        overlap = parents.intersection(result['parent_ids'])
        if overlap:
            raise ValueError('Duplicate parents across shards')
        parents.update(result['parent_ids'])
        counts.update(result['counts'])
        rooms.update(result['rooms'])
        sources.append(dict(path=result['output'], manifest_sha256=result['manifest_sha256'],
                            images=result['images'], counts=result['counts']))
    images = sum(counts.values())
    return dict(schema='corrected-label-allowlist-v1', run_id=run_id,
                eligible=images >= 10000 and counts['train'] > 0 and counts['val'] > 0,
                images=images, counts=dict(counts), rooms=dict(rooms), parents=len(parents),
                shards=sources, shard_paths=[s['path'] for s in sources],
                hashes_verified=sum(r['hashes_verified'] for r in results),
                exclusion='Every output outside this run, including label-pilot-20261129b')
