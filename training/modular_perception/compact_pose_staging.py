"""Stage original certified RGB and compact physical-support labels for B.

Mount rc-data read only at /data and rc-pose-support-v1 read only at /pose-data.
A caller must pin the producer's release SHA256. No generation or training runs.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import tarfile
import time

from .ssd_staging import (APPROVAL_SHA256, PARENT_SPLIT_SHA256, canonical,
                          copy_verified, file_sha, load_pinned)

CLASSES = ['fixture', 'bolt_post', 'nut_support', 'washer_support']
KEYPOINTS = ([f'block_top_{i}' for i in range(4)]
             + ['bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36']
             + [f'tray_inner_{i}' for i in range(4)]
             + ['bolt_tip', 'bolt_under_head', 'nut_top_center', 'washer_top_center'])
VISIBLE_SLOTS = {0: set(range(14)), 1: {14, 15}, 2: {16}, 3: {17}}


def mounted_path(path, volume, mounts):
    aliases = {'rc-data': '/data', 'rc-pose-support-v1': '/pose-data'}
    if volume not in aliases:
        raise ValueError('Unexpected compact release backing Volume')
    logical = PurePosixPath(path)
    prefix = PurePosixPath(aliases[volume])
    if not logical.is_relative_to(prefix) or '..' in logical.parts:
        raise ValueError('Release path escapes declared Volume')
    root = Path(mounts[volume])
    local = root / str(logical.relative_to(prefix))
    if not local.resolve().is_relative_to(root.resolve()):
        raise ValueError('Mounted release path escapes through a symlink')
    return local


def validate_label(raw):
    """Validate the declared4-class18-point wire format before YOLO sees it."""
    hosts = Counter()
    lines = raw.decode().splitlines()
    if len(lines) != len(set(lines)):
        raise ValueError('Duplicate host label row')
    for line in lines:
        if not line.strip():
            continue
        values = [float(value) for value in line.split()]
        if len(values) != 59 or not all(math.isfinite(value) for value in values):
            raise ValueError('Expanded pose row must contain 59 finite values')
        class_id = int(values[0])
        if values[0] != class_id or class_id not in VISIBLE_SLOTS:
            raise ValueError('Unknown physical host class')
        if any(value < -.01 or value > 1.01 for value in values[1:5]) or min(values[3:5]) <= 0:
            raise ValueError('Invalid normalized physical host box')
        for slot in range(18):
            x, y, visible = values[5 + 3 * slot:8 + 3 * slot]
            if not -.01 <= x <= 1.01 or not -.01 <= y <= 1.01 or visible not in (0, 1, 2):
                raise ValueError('Invalid normalized physical support point')
            if visible and slot not in VISIBLE_SLOTS[class_id]:
                raise ValueError('Host class uses another physical host keypoint slot')
        hosts[CLASSES[class_id]] += 1
    return hosts


def stage_compact(release_path, destination, parent_map_path, *, expected_release_sha256,
                  image_mount=Path('/data'), label_mount=Path('/pose-data'), workers=16,
                  train_parent_ids=None, progress=None):
    started = time.monotonic()
    release = load_pinned(release_path, expected_release_sha256)
    parent_map = load_pinned(parent_map_path, PARENT_SPLIT_SHA256)
    if (release.get('schema') != 'physical-support-pose-compact-v1'
            or release.get('status') not in ('VALIDATED', 'APPROVED')
            or release['source_approval_sha256'] != APPROVAL_SHA256
            or release['parent_split_sha256'] != PARENT_SPLIT_SHA256
            or release['classes'] != CLASSES or release['keypoint_names'] != KEYPOINTS
            or release['kpt_shape'] != [18, 3]):
        raise ValueError('Compact release schema, approval, split or model vocabulary mismatch')
    mounts = {'rc-data': image_mount, 'rc-pose-support-v1': label_mount}
    artifacts = {}
    for name in ('frames', 'labels_archive', 'host_metadata'):
        artifact = release[name]
        path = mounted_path(artifact['path'], 'rc-pose-support-v1', mounts)
        if file_sha(path) != artifact['sha256']:
            raise ValueError(f'Pinned compact artifact changed: {name}')
        artifacts[name] = path
    frames = [json.loads(line) for line in artifacts['frames'].read_text().splitlines() if line]
    host_rows = [json.loads(line) for line in artifacts['host_metadata'].read_text().splitlines()]
    grouped, expected_labels, seen_images = defaultdict(list), {}, set()
    for row in frames:
        parent, split = row['parent_id'], row['split']
        metadata = parent_map['parent_metadata'][parent]
        if split not in ('train', 'val') or parent_map['parents'][parent] != split:
            raise ValueError('Compact parent violates active/protected assignment')
        if row['task_id'] != metadata['task_id'] or row['room'] != metadata['room']:
            raise ValueError('Compact parent identity differs from fixed source metadata')
        if row['role'] not in ('current', 'goal') or row['view'] not in ('wrist', 'left', 'right'):
            raise ValueError('Unknown frame role or camera')
        stem = f"{parent}-{metadata['profile']}-{row['role']}-{row['view']}"
        source_image = row['source_image']
        expected_source = str(Path(metadata['source']) / 'segment' / 'images' / metadata['source_split'] / (stem + '.png'))
        if source_image['volume'] != 'rc-data' or source_image['path'] != expected_source:
            raise ValueError('Compact RGB points to a different source parent/view')
        if expected_source in seen_images:
            raise ValueError('Repeated compact RGB frame')
        seen_images.add(expected_source)
        label = row['label']
        member = f'labels/{split}/{stem}.txt'
        if label['volume'] != 'rc-pose-support-v1' or not label['path'].endswith('/' + member):
            raise ValueError('Compact label path differs from its RGB stem/split')
        mounted_path(label['path'], label['volume'], mounts)
        if member in expected_labels:
            raise ValueError('Repeated expanded label member')
        expected_labels[member] = label['sha256']
        reference = row['host_metadata_ref']
        if type(reference) is not int or not 0 <= reference < len(host_rows):
            raise ValueError('Host metadata reference is outside pinned artifact')
        grouped[parent].append(row)
    role_views = {(role, view) for role in ('current', 'goal') for view in ('wrist', 'left', 'right')}
    for rows in grouped.values():
        if len(rows) != 6 or {(row['role'], row['view']) for row in rows} != role_views:
            raise ValueError('Compact panel split or omitted a six-view parent')
    source_counts = Counter(row['split'] for row in frames)
    source_parents = Counter(rows[0]['split'] for rows in grouped.values())
    if dict(source_counts) != release['images'] or dict(source_parents) != release['parents']:
        raise ValueError('Compact payload counts differ from pinned release')
    available_train = {parent for parent, rows in grouped.items() if rows[0]['split'] == 'train'}
    selected_train = available_train if train_parent_ids is None else set(train_parent_ids)
    if not selected_train or not selected_train.issubset(available_train):
        raise ValueError('Training selection contains a parent outside compact release')
    if train_parent_ids is not None and len(selected_train) != len(train_parent_ids):
        raise ValueError('Training selection repeats a parent')
    selected = sorted((row for row in frames if row['split'] == 'val' or row['parent_id'] in selected_train),
                      key=lambda row: (row['parent_id'], row['role'], row['view']))
    destination = Path(destination).absolute()
    if not destination.resolve().is_relative_to(Path('/tmp').resolve()):
        raise ValueError('Compact stage must use per-node ephemeral storage under /tmp')
    lock = Path(str(destination) + '.lock')
    lock.parent.mkdir(parents=True, exist_ok=True); lock.mkdir()
    partial = destination if destination.exists() else Path(str(destination) + '.partial')
    try:
        partial.mkdir(parents=True, exist_ok=True)
        plan = dict(release_sha256=expected_release_sha256, parent_split_sha256=PARENT_SPLIT_SHA256,
                    selected_train_parents=sorted(selected_train))
        marker = partial / 'staging_plan.json'
        if marker.exists() and marker.read_bytes() != canonical(plan):
            raise ValueError('Existing compact stage has another immutable panel identity')
        marker.write_bytes(canonical(plan))
        chosen_labels = {f"labels/{row['split']}/{Path(row['label']['path']).name}" for row in selected}
        inventory, observed_members, host_counts = {}, set(), Counter()
        label_bytes = 0
        with tarfile.open(artifacts['labels_archive'], 'r:gz') as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or '..' in name.parts or member.issym() or member.islnk():
                    raise ValueError('Unsafe compact archive member')
                if member.isdir():
                    continue
                if not member.isfile() or str(name) not in expected_labels or str(name) in observed_members:
                    raise ValueError('Undeclared or repeated compact archive member')
                observed_members.add(str(name))
                raw = archive.extractfile(member).read()
                if sha256(raw).hexdigest() != expected_labels[str(name)]:
                    raise ValueError(f'Expanded label hash mismatch: {name}')
                counts = validate_label(raw)
                if str(name) in chosen_labels:
                    local = partial / 'pose' / str(name)
                    local.parent.mkdir(parents=True, exist_ok=True)
                    temporary = local.with_suffix('.txt.extracting'); temporary.write_bytes(raw); temporary.replace(local)
                    inventory[str(Path('pose') / str(name))] = expected_labels[str(name)]
                    host_counts.update(counts)
                    label_bytes += len(raw)
        if observed_members != set(expected_labels):
            raise ValueError('Compact archive omitted declared labels')
        entries = [dict(source=str(mounted_path(row['source_image']['path'], 'rc-data', mounts)),
                        original_source=row['source_image']['path'], original_sha256=row['source_image']['sha256'],
                        relative=str(Path('pose') / 'images' / row['split'] / Path(row['source_image']['path']).name),
                        sha256=row['source_image']['sha256'], parent_id=row['parent_id']) for row in selected]
        results = []
        last_report = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(copy_verified, entry, partial) for entry in entries]
            for future in as_completed(futures):
                results.append(future.result())
                if progress and (time.monotonic() - last_report >= 2 or len(results) == len(entries)):
                    progress(dict(phase='compact_rgb_copy', verified_images=len(results), total_images=len(entries),
                                  elapsed_seconds=time.monotonic() - started))
                    last_report = time.monotonic()
        inventory.update({entry['relative']: entry['sha256'] for entry in entries})
        active_counts = dict(Counter(row['split'] for row in selected))
        validation_ids = sorted(parent for parent, rows in grouped.items() if rows[0]['split'] == 'val')
        metadata_files = {'release.json': Path(release_path).read_bytes(),
                          'source_frames.jsonl': artifacts['frames'].read_bytes(),
                          'frames.jsonl': b''.join(canonical(row) for row in selected),
                          'host_metadata.jsonl': artifacts['host_metadata'].read_bytes(),
                          'validation_parents.json': canonical(validation_ids)}
        config = dict(path=str(destination / 'pose'), train='images/train', val='images/val', names=CLASSES,
                      kpt_shape=[18, 3], flip_idx=list(range(18)))
        metadata_files['pose/data.yaml'] = canonical(config)
        for split in ('train', 'val'):
            paths = sorted(str(destination / entry['relative']) for entry, row in zip(entries, selected) if row['split'] == split)
            metadata_files[f'pose/{split}.txt'] = ('\n'.join(paths) + '\n').encode()
        contract = dict(schema='compact-physical-pose-model-data-v1', task='pose', class_names=CLASSES,
                        keypoint_names=KEYPOINTS, kpt_shape=[18, 3], expected_raw_prediction_channels=62,
                        visible_slots_by_class={CLASSES[key]: sorted(value) for key, value in VISIBLE_SLOTS.items()},
                        image_size=640, flip_augmentation=False, release_sha256=expected_release_sha256,
                        source_approval_sha256=APPROVAL_SHA256, parent_split_sha256=PARENT_SPLIT_SHA256,
                        panel_plan_sha256=release['panel_plan_sha256'],
                        active_validation_parent_sha256=sha256(canonical(validation_ids)).hexdigest())
        metadata_files['model_data_contract.json'] = canonical(contract)
        for name, raw in metadata_files.items():
            target = partial / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(raw)
            inventory[name] = sha256(raw).hexdigest()
        rgb_sources = sorted({parent_map['parent_metadata'][row['parent_id']]['source'] for row in selected})
        sources = [dict(path=path, manifest_sha256=parent_map['sources'][path]) for path in rgb_sources]
        index = dict(schema='modular-certified-image-index-v1', data_schema=release['schema'],
                     approval_sha256=APPROVAL_SHA256, release_sha256=expected_release_sha256,
                     parent_split_sha256=PARENT_SPLIT_SHA256, counts=dict(active_counts, test=0),
                     parents={parent: rows[0]['split'] for parent, rows in grouped.items()
                              if rows[0]['split'] == 'val' or parent in selected_train}, files=inventory,
                     source_counts=dict(source_counts, test=0), class_names=CLASSES, keypoint_names=KEYPOINTS,
                     validation_parent_sha256=contract['active_validation_parent_sha256'],
                     sources=sources, protected_reserve_images=parent_map['image_counts']['reserve'],
                     storage_mode='original-rgb-and-compact-labels-node-local')
        (partial / 'index.json').write_bytes(canonical(index)); (partial / 'index.sha256').write_text(file_sha(partial / 'index.json') + '\n')
        receipt = dict(status='PASS', dataset=str(destination), yaml=str(destination / 'pose/data.yaml'),
                       counts=active_counts, parents=dict(Counter(index['parents'].values())),
                       verified_images=len(entries), verified_labels=len(chosen_labels), host_rows=dict(host_counts),
                       rgb_bytes=sum(row['bytes'] for row in results), label_bytes=label_bytes,
                       payload_bytes=sum(row['bytes'] for row in results) + label_bytes, elapsed_seconds=time.monotonic() - started,
                       release_sha256=expected_release_sha256, index_sha256=file_sha(partial / 'index.json'),
                       active_validation_parent_sha256=contract['active_validation_parent_sha256'])
        (partial / 'staging_receipt.json').write_bytes(canonical(receipt))
        if partial != destination:
            partial.rename(destination)
        if progress:
            progress(receipt)
        return receipt
    except Exception as error:
        (partial / 'staging_failure.json').write_bytes(canonical(dict(error_type=type(error).__name__, error=str(error))))
        raise
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--release-sha256', required=True)
    parser.add_argument('--parent-map', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--image-mount', type=Path, default=Path('/data'))
    parser.add_argument('--label-mount', type=Path, default=Path('/pose-data'))
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    receipt = stage_compact(args.release, args.destination, args.parent_map,
                            expected_release_sha256=args.release_sha256, image_mount=args.image_mount,
                            label_mount=args.label_mount, workers=args.workers)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
