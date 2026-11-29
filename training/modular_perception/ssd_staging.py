"""Verify and stage one perception head onto per-node ephemeral SSD.

Normal CLI inputs are pinned to the certified456 cutoff and shared parent map.
The source Volume is read only. Reserve parents are omitted. Every copied PNG
and label is checked against the approved source manifest before publication.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

from data_pipeline.modular_perception.capture import CLASSES, PACK_REVISION
from .parent_split import assign_parent

APPROVAL_SHA256 = '9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd'
PARENT_SPLIT_SHA256 = '562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_pinned(path, expected):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Immutable metadata hash mismatch: {path}')
    return json.loads(raw)


def build_plan(approval_path, split_path, kind, train_parent_ids=None, *, workers=16,
               expected_approval_sha=APPROVAL_SHA256, expected_split_sha=PARENT_SPLIT_SHA256,
               label_overlay_path=None, expected_overlay_sha=None):
    if kind not in ('segment', 'pose'):
        raise ValueError('Use segment or pose')
    approval = load_pinned(approval_path, expected_approval_sha)
    split = load_pinned(split_path, expected_split_sha)
    if (approval.get('status') != 'APPROVED' or approval.get('schema') != 'modular-production-approval-v1'
            or approval['participant_revision'] != PACK_REVISION
            or split['source_approval_sha256'] != expected_approval_sha):
        raise ValueError('Production approval and parent map must describe the same certified source')
    overlay_files = {}
    if label_overlay_path is not None:
        if not expected_overlay_sha:
            raise ValueError('Derived label overlay requires an explicitly pinned approval hash')
        overlay = load_pinned(label_overlay_path, expected_overlay_sha)
        if (overlay.get('schema') != 'modular-approved-label-overlay-v1'
                or overlay.get('status') != 'APPROVED'
                or overlay.get('source_approval_sha256') != expected_approval_sha
                or overlay.get('parent_split_sha256') != expected_split_sha):
            raise ValueError('Derived label overlay approval does not match this dataset')
        overlay_files = overlay['files']
        if any('/labels/' not in name or not name.endswith('.txt') for name in overlay_files):
            raise ValueError('Derived overlays may replace label text files only')
    elif expected_overlay_sha is not None:
        raise ValueError('Pinned overlay hash has no manifest path')
    run_root = Path(approval['run_root']).resolve()

    def read_manifest(row):
        path = Path(row['path'])
        if not path.resolve().is_relative_to(run_root) or path.resolve() == run_root:
            raise ValueError('Shard escapes approved run')
        manifest = load_pinned(path / 'manifest.json', row['manifest_sha256'])
        if (manifest['label_writer_sha256'] != approval['label_writer_sha256']
                or manifest['participant_revision'] != PACK_REVISION
                or manifest['classes'] != list(CLASSES)):
            raise ValueError('Certified shard interface changed')
        return str(path), manifest

    with ThreadPoolExecutor(max_workers=workers) as pool:
        manifests = dict(pool.map(read_manifest, approval['shards']))
    if len(manifests) != len(approval['shards']):
        raise ValueError('Duplicate source shard')
    if split['sources'] != {row['path']: row['manifest_sha256'] for row in approval['shards']}:
        raise ValueError('Parent map source inventory differs from approval')
    eligible = {parent for parent, value in split['parents'].items() if value == 'train'}
    selected_train = eligible if train_parent_ids is None else set(train_parent_ids)
    if not selected_train or not selected_train.issubset(eligible):
        raise ValueError('Fast training selection contains an ineligible parent')
    if train_parent_ids is not None and len(selected_train) != len(train_parent_ids):
        raise ValueError('Fast training selection duplicates parents')
    selected = sorted(selected_train | {parent for parent, value in split['parents'].items() if value == 'val'})
    groups, seen_paths, counts = [], set(), Counter()
    selected_parents = {}
    for parent in selected:
        metadata = split['parent_metadata'][parent]
        source_split = metadata['source_split']
        frames = [dict(parent_id=parent, split=source_split, role=role, view=view)
                  for role in ('current', 'goal') for view in ('wrist', 'left', 'right')]
        record = dict(parent_id=parent, task_id=metadata['task_id'], episode=dict(room=metadata['room']),
                      seed=metadata['seed'], profile=metadata['profile'], split=source_split, frames=frames)
        destination_split = assign_parent(record, split)
        if destination_split == 'reserve':
            raise ValueError('Reserve parent entered active staging selection')
        shard = Path(metadata['source'])
        manifest = manifests[str(shard)]
        entries = []
        for frame in frames:
            stem = f"{parent}-{metadata['profile']}-{frame['role']}-{frame['view']}"
            for folder, suffix in (('images', '.png'), ('labels', '.txt')):
                source_relative = Path(kind) / folder / source_split / (stem + suffix)
                local_relative = Path(kind) / folder / destination_split / (stem + suffix)
                expected = manifest['files'][str(source_relative)]
                if str(local_relative) in seen_paths:
                    raise ValueError('Repeated local image or label path')
                seen_paths.add(str(local_relative))
                source = str(shard / source_relative)
                entry = dict(source=source, relative=str(local_relative), sha256=expected,
                             parent_id=parent, original_source=source, original_sha256=expected)
                if folder == 'labels' and source in overlay_files:
                    derived = overlay_files[source]
                    if derived['source_sha256'] != expected:
                        raise ValueError('Derived label original hash differs from certified source')
                    entry.update(source=derived['derived_path'], sha256=derived['derived_sha256'],
                                 label_overlay_sha256=expected_overlay_sha)
                entries.append(entry)
        groups.append(entries)
        counts[destination_split] += 6
        selected_parents[parent] = destination_split
    if counts['val'] != split['image_counts']['val']:
        raise ValueError('Exact active validation set was not preserved')
    plan = dict(schema='modular-ssd-staging-plan-v1', kind=kind, approval_sha256=expected_approval_sha,
                parent_split_sha256=expected_split_sha, label_overlay_sha256=expected_overlay_sha, counts=dict(counts, test=0),
                source_counts=dict(train=approval['counts']['train'], val=approval['counts']['val'], test=0),
                parents=selected_parents, sources=approval['shards'],
                protected_reserve_images=split['image_counts']['reserve'],
                train_parent_selection_sha256=sha256(canonical(sorted(selected_train))).hexdigest(),
                validation_parent_sha256=sha256(canonical(sorted(p for p in selected_parents if selected_parents[p] == 'val'))).hexdigest(),
                files=sum(map(len, groups)))
    return plan, groups


class StagingFileError(RuntimeError):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(json.dumps(detail, sort_keys=True))


def copy_verified(entry, root):
    """Keep a complete prior local file or atomically replace it from certified bytes."""
    destination = root / entry['relative']
    temporary = destination.with_suffix(destination.suffix + '.copying')
    observed = None
    try:
        if not destination.resolve().is_relative_to(root.resolve()):
            raise ValueError('Local staging path escapes destination')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if entry.get('label_overlay_sha256') and file_sha(entry['original_source']) != entry['original_sha256']:
            raise ValueError('Original certified label changed before applying approved derived overlay')
        if destination.is_file() and file_sha(destination) == entry['sha256']:
            return dict(bytes=destination.stat().st_size, reused=True)
        digest, size = sha256(), 0
        with Path(entry['source']).open('rb') as source, temporary.open('wb') as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
                target.write(chunk)
                size += len(chunk)
        observed = digest.hexdigest()
        if observed != entry['sha256']:
            raise ValueError('Copied payload differs from expected content hash')
        temporary.replace(destination)
        return dict(bytes=size, reused=False)
    except Exception as error:
        raise StagingFileError(dict(parent_id=entry.get('parent_id'), source=entry['source'],
            original_source=entry.get('original_source', entry['source']),
            original_sha256=entry.get('original_sha256', entry['sha256']),
            local_path=str(destination), relative=entry['relative'],
            expected_sha256=entry['sha256'], observed_sha256=observed,
            error_type=type(error).__name__, error=str(error))) from error
    finally:
        temporary.unlink(missing_ok=True)


def stage_dataset(approval_path, split_path, destination, kind, *, train_parent_ids=None,
                  workers=16, progress=None, ephemeral_root=Path('/tmp'),
                  expected_approval_sha=APPROVAL_SHA256, expected_split_sha=PARENT_SPLIT_SHA256,
                  label_overlay_path=None, expected_overlay_sha=None):
    started = time.monotonic()
    destination = Path(destination).absolute()
    if not destination.resolve().is_relative_to(Path(ephemeral_root).resolve()):
        raise ValueError('Destination must be inside the explicitly assigned ephemeral root')
    plan, groups = build_plan(approval_path, split_path, kind, train_parent_ids, workers=workers,
                             expected_approval_sha=expected_approval_sha, expected_split_sha=expected_split_sha,
                             label_overlay_path=label_overlay_path, expected_overlay_sha=expected_overlay_sha)
    plan_sha = sha256(canonical(plan)).hexdigest()
    lock = Path(str(destination) + '.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.mkdir()
    partial = destination if destination.exists() else Path(str(destination) + '.partial')
    try:
        partial.mkdir(parents=True, exist_ok=True)
        marker = partial / 'staging_plan.json'
        if marker.exists() and file_sha(marker) != sha256(canonical(plan)).hexdigest():
            raise ValueError('Existing local staging directory has a different immutable plan')
        marker.write_bytes(canonical(plan))
        planning_seconds = time.monotonic() - started
        copy_started = time.monotonic()
        completed, total_bytes, reused = 0, 0, 0
        last_report = copy_started

        def copy_parent(entries):
            results = [copy_verified(entry, partial) for entry in entries]
            return len(results), sum(row['bytes'] for row in results), sum(row['reused'] for row in results)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(copy_parent, group) for group in groups]
            for future in as_completed(futures):
                count, size, kept = future.result()
                completed += count; total_bytes += size; reused += kept
                elapsed = time.monotonic() - copy_started
                if progress and (time.monotonic() - last_report >= 2 or completed == plan['files']):
                    progress(dict(phase='ssd_copy', files=completed, total_files=plan['files'], bytes=total_bytes,
                                  seconds=elapsed, mib_per_second=total_bytes / 2**20 / max(elapsed, .000001),
                                  eta_seconds=elapsed * (plan['files'] - completed) / completed))
                    last_report = time.monotonic()
        inventory = {entry['relative']: entry['sha256'] for group in groups for entry in group}
        with (partial / 'lineage.jsonl').open('wb') as lineage:
            for group in groups:
                for entry in group:
                    lineage.write(canonical(entry))
        inventory['lineage.jsonl'] = file_sha(partial / 'lineage.jsonl')
        directory = partial / kind
        config_directory = destination / kind
        for split in ('train', 'val'):
            paths = sorted(str(destination / entry['relative']) for group in groups for entry in group
                           if str(Path(kind) / 'images' / split) + '/' in entry['relative'])
            relative = Path(kind) / (split + '.txt')
            (partial / relative).write_text('\n'.join(paths) + '\n')
            inventory[str(relative)] = file_sha(partial / relative)
        config = dict(path=str(config_directory), train=str(config_directory / 'train.txt'),
                      val=str(config_directory / 'val.txt'), names=list(CLASSES) if kind == 'segment' else ['fixture'])
        if kind == 'pose':
            config.update(kpt_shape=[14, 3], flip_idx=list(range(14)))
        (directory / 'data.yaml').write_bytes(canonical(config))
        inventory[str(Path(kind) / 'data.yaml')] = file_sha(directory / 'data.yaml')
        index = dict(schema='modular-certified-image-index-v1', approval_sha256=expected_approval_sha,
                     parent_split_sha256=expected_split_sha, label_overlay_sha256=expected_overlay_sha, counts=plan['counts'], source_counts=plan['source_counts'],
                     parents=plan['parents'], sources=plan['sources'], files=inventory,
                     protected_reserve_images=plan['protected_reserve_images'],
                     validation_parent_sha256=plan['validation_parent_sha256'],
                     storage_mode='verified-node-local-ssd', staging_plan_sha256=plan_sha)
        (partial / 'index.json').write_bytes(canonical(index))
        (partial / 'index.sha256').write_text(file_sha(partial / 'index.json') + '\n')
        receipt = dict(status='PASS', kind=kind, dataset=str(destination), files=completed, bytes=total_bytes,
                       reused_files=reused, workers=workers, planning_seconds=planning_seconds,
                       copy_seconds=time.monotonic() - copy_started, elapsed_seconds=time.monotonic() - started,
                       counts=plan['counts'], parent_split_sha256=expected_split_sha,
                       staging_plan_sha256=plan_sha, index_sha256=file_sha(partial / 'index.json'),
                       available_ephemeral_bytes=shutil.disk_usage(partial).free)
        (partial / 'staging_receipt.json').write_bytes(canonical(receipt))
        if partial != destination:
            partial.rename(destination)
        return receipt
    except Exception as error:
        detail = error.detail if isinstance(error, StagingFileError) else dict(error_type=type(error).__name__, error=str(error))
        (partial / 'staging_failure.json').write_bytes(canonical(detail))
        raise
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--parent-map', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--kind', choices=('segment', 'pose'), required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--train-parent-ids', type=Path)
    parser.add_argument('--label-overlay', type=Path)
    parser.add_argument('--label-overlay-sha256')
    args = parser.parse_args()
    train_ids = json.loads(args.train_parent_ids.read_text()) if args.train_parent_ids else None
    receipt = stage_dataset(args.approval, args.parent_map, args.destination, args.kind,
                            train_parent_ids=train_ids, workers=args.workers,
                            label_overlay_path=args.label_overlay, expected_overlay_sha=args.label_overlay_sha256,
                            progress=lambda row: print(json.dumps(row), flush=True))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
