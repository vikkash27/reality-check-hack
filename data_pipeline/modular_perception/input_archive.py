"""Immutable fixed-parent, shared-RGB legacy segmentation/pose archive."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time
import threading

APPROVAL_SHA = '9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd'
SPLIT_SHA = '562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f'
CLASSES = ['bolt_m16x50','bolt_m24x70','bolt_m30x100','nut_m12','nut_m16','nut_m20','nut_m24','nut_m30','nut_m36','washer_m12','washer_m16','washer_m20','washer_m33','fixture']


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(path.suffix + '.partial').write_bytes(encoded(value))
    path.with_suffix(path.suffix + '.partial').replace(path)


def digest_file(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def pinned(path, checksum):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f'Pinned metadata changed: {path}')
    return json.loads(raw)


def prepare(approval_path, map_path, cache_root):
    approval = pinned(approval_path, APPROVAL_SHA)
    split = pinned(map_path, SPLIT_SHA)
    if (approval['status'] != 'APPROVED' or split['source_approval_sha256'] != APPROVAL_SHA
            or split['sources'] != {r['path']: r['manifest_sha256'] for r in approval['shards']}):
        raise ValueError('Approval and source map differ')
    manifests = {}
    for source, checksum in split['sources'].items():
        relative = PurePosixPath(source).relative_to('/data')
        manifests[source] = pinned(Path(cache_root) / str(relative) / 'manifest.json', checksum)
        m = manifests[source]
        if m['classes'] != CLASSES or m['label_writer_sha256'] != approval['label_writer_sha256']:
            raise ValueError('Legacy schema or writer differs')
    shards = []
    for dest_split, count in [('train', 6010), ('val', 420)]:
        parents = sorted((p for p, s in split['parents'].items() if s == dest_split),
                         key=lambda p: (split['parent_metadata'][p]['source'], p))
        if len(parents) != count:
            raise ValueError('Frozen parent count mismatch')
        for offset in range(0, len(parents), 128):
            sid = f'{dest_split}-{offset // 128:04d}'
            prefix = f'shards/{sid}/'
            files, aliases, selected = [], [], parents[offset:offset+128]
            for parent in selected:
                meta = split['parent_metadata'][parent]
                source = meta['source']
                m = manifests[source]
                for role in ('current', 'goal'):
                    for view in ('wrist', 'left', 'right'):
                        stem = f"{parent}-{meta['profile']}-{role}-{view}"
                        common = dict(parent_id=parent, split=dest_split, role=role, view=view,
                                      source_manifest_sha256=split['sources'][source])
                        rgb = prefix + f'rgb/{stem}.png'
                        image = f"segment/images/{meta['source_split']}/{stem}.png"
                        pose_image = f"pose/images/{meta['source_split']}/{stem}.png"
                        if m['files'][image] != m['files'][pose_image]:
                            raise ValueError('Two source heads have different RGB')
                        files.append(dict(common, path=rgb, source=source+'/'+image,
                                          sha256=m['files'][image], source_sha256=m['files'][image],
                                          equivalent_pose_source=source+'/'+pose_image))
                        for head in ('segment', 'pose'):
                            label = f"{head}/labels/{meta['source_split']}/{stem}.txt"
                            files.append(dict(common, path=prefix+f'{head}/labels/{dest_split}/{stem}.txt',
                                              source=source+'/'+label, sha256=m['files'][label],
                                              source_sha256=m['files'][label]))
                            aliases.append(dict(path=prefix+f'{head}/images/{dest_split}/{stem}.png', target=rgb))
            shards.append(dict(id=sid, prefix=prefix, split=dest_split, parents=selected, files=files, aliases=aliases))
    return dict(schema='legacy-input-archive-plan-v1', approval_sha256=APPROVAL_SHA,
                parent_map_sha256=SPLIT_SHA, shards=shards, parent_map=split,
                heads=dict(segment=dict(names=CLASSES), pose=dict(names=['fixture'], kpt_shape=[14,3], flip_idx=list(range(14)))))


def verify_completed(root, shard):
    """Reuse a complete pair only after source-pinned index and every TAR payload pass."""
    root = Path(root)
    sid = shard['id']
    target, index_path = root/'shards'/f'{sid}.tar', root/'indexes'/f'{sid}.json'
    if not target.exists() or not index_path.exists():
        return None
    raw_index = index_path.read_bytes()
    index = json.loads(raw_index)
    if ({k:v for k,v in index.items() if k not in ('files','schema')} !=
            {k:v for k,v in shard.items() if k != 'files'}
            or index.get('schema') != 'legacy-input-archive-index-v1'
            or [{k:v for k,v in r.items() if k != 'bytes'} for r in index['files']] != shard['files']):
        raise ValueError('Completed index does not match frozen plan; preserve and investigate')
    expected = {r['path']:r for r in index['files']}
    seen = set()
    with target.open('rb') as raw:
        stream = HashReader(raw)
        with tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as tar:
            iterator = iter(tar)
            first = next(iterator,None)
            if (first is None or not first.isfile() or first.name != shard['prefix']+'manifest.json'
                    or tar.extractfile(first).read() != raw_index):
                raise ValueError('Completed TAR/index pair differs')
            for member in iterator:
                name = safe_path(member.name,shard['prefix'])
                if not member.isfile() or name not in expected or name in seen:
                    raise ValueError('Invalid completed TAR payload')
                data = tar.extractfile(member).read()
                if len(data) != expected[name]['bytes'] or sha256(data).hexdigest() != expected[name]['sha256']:
                    raise ValueError('Completed source payload differs')
                seen.add(name)
        while stream.read(4*1024*1024):
            pass
    if seen != set(expected):
        raise ValueError('Completed TAR payload missing')
    return dict(id=sid,path=str(target.relative_to(root)),sha256=stream.hash.hexdigest(),bytes=stream.bytes,
                index_path=str(index_path.relative_to(root)),index_sha256=sha256(raw_index).hexdigest(),
                parents=len(shard['parents']),images=6*len(shard['parents']),split=shard['split'])


def build(plan_path, source_root, output, *, shard_workers=1, read_workers=16, checkpoint=None):
    plan = json.loads(Path(plan_path).read_text())
    if plan['approval_sha256'] != APPROVAL_SHA or plan['parent_map_sha256'] != SPLIT_SHA:
        raise ValueError('Wrong plan identity')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'manifest.json').exists():
        raise FileExistsError('Immutable revision is already published')
    started = time.monotonic()
    source_root = Path(source_root).resolve()
    counters, counter_lock = dict(files=0,bytes=0), threading.Lock()
    def build_one(shard):
        reused = verify_completed(output,shard)
        if reused is not None:
            print(json.dumps(dict(event='shard_verified_reuse',**reused)),flush=True)
            return reused
        sid = shard['id']
        def read(row):
            relative = PurePosixPath(row['source']).relative_to('/data')
            src = source_root / str(relative)
            if '..' in relative.parts or not src.is_relative_to(source_root):
                raise ValueError('Source escapes read-only mount')
            raw = src.read_bytes()
            if sha256(raw).hexdigest() != row['sha256']:
                raise ValueError(f'Source hash mismatch: {row["source"]}')
            with counter_lock:
                counters['files'] += 1
                counters['bytes'] += len(raw)
                if counters['files'] % 512 == 0:
                    print(json.dumps(dict(event='source_progress',**counters,seconds=time.monotonic()-started)),flush=True)
            return dict(row, bytes=len(raw)), raw
        with ThreadPoolExecutor(max_workers=read_workers) as pool:
            payloads = list(pool.map(read, shard['files']))
        index = dict(shard, schema='legacy-input-archive-index-v1', files=[r for r, _ in payloads])
        raw_index = encoded(index)
        target = output/'shards'/f'{sid}.tar'
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix('.partial')
        with tarfile.open(partial, 'w', format=tarfile.USTAR_FORMAT) as tar:
            for name, data in [(shard['prefix']+'manifest.json', raw_index)] + [(r['path'], b) for r,b in payloads]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                tar.addfile(info, BytesIO(data))
        tar_sha = digest_file(partial)
        partial.replace(target)
        index_path = output/'indexes'/f'{sid}.json'
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_bytes(raw_index)
        row = dict(id=sid, path=str(target.relative_to(output)), sha256=tar_sha, bytes=target.stat().st_size,
                   index_path=str(index_path.relative_to(output)), index_sha256=sha256(raw_index).hexdigest(),
                   parents=len(shard['parents']), images=6*len(shard['parents']), split=shard['split'])
        print(json.dumps(dict(event='shard_complete', **row)), flush=True)
        return row
    rows = []
    # Commit only between bounded waves, with all TAR descriptors closed.
    for offset in range(0,len(plan['shards']),shard_workers):
        with ThreadPoolExecutor(max_workers=shard_workers) as pool:
            rows.extend(pool.map(build_one,plan['shards'][offset:offset+shard_workers]))
        save(output/'build_progress.json',dict(completed_shards=rows,source_reads=counters,
                                             seconds=time.monotonic()-started))
        if checkpoint is not None:
            checkpoint()
        print(json.dumps(dict(event='checkpoint',shards=len(rows),seconds=time.monotonic()-started)),flush=True)
    map_raw = encoded(plan['parent_map'])
    # Preserve the original canonical map bytes, including its exact digest.
    if sha256(map_raw).hexdigest() != SPLIT_SHA:
        raise ValueError('Canonical parent-map bytes differ')
    (output/'parent_map.json').write_bytes(map_raw)
    manifest = dict(schema='legacy-input-archive-v1', status='READY', approval_sha256=APPROVAL_SHA,
                    parent_map_sha256=SPLIT_SHA, parent_map_path='parent_map.json', shards=rows,
                    heads=plan['heads'], counts=dict(train=36060, val=2520),
                    parent_counts=dict(train=6010,val=420), unique_rgb=38580,
                    build_seconds=time.monotonic()-started, tar_bytes=sum(r['bytes'] for r in rows),
                    source_reads=counters,shard_workers=shard_workers,read_workers=read_workers)
    save(output/'manifest.json', manifest)
    (output/'manifest.sha256').write_text(digest_file(output/'manifest.json')+'\n')
    return manifest


class HashReader:
    def __init__(self, stream):
        self.stream, self.hash, self.bytes = stream, sha256(), 0
    def read(self, size=-1):
        data = self.stream.read(size)
        self.hash.update(data)
        self.bytes += len(data)
        return data


def safe_path(name, prefix):
    path = PurePosixPath(name)
    if not name.startswith(prefix) or path.is_absolute() or '..' in path.parts or str(path) != name:
        raise ValueError(f'Unsafe member: {name}')
    return name


def extract_one(root, row, destination):
    started = time.monotonic()
    prefix = f"shards/{row['id']}/"
    parents = {}
    with (root/row['path']).open('rb') as raw:
        stream = HashReader(raw)
        with tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as tar:
            iterator = iter(tar)
            first = next(iterator, None)
            if first is None or not first.isfile() or first.name != prefix+'manifest.json':
                raise ValueError('Index must be first regular member')
            index_raw = tar.extractfile(first).read()
            if sha256(index_raw).hexdigest() != row['index_sha256']:
                raise ValueError('Index checksum mismatch')
            index = json.loads(index_raw)
            if index['id'] != row['id'] or index['prefix'] != prefix:
                raise ValueError('Wrong index')
            expected = {r['path']:r for r in index['files']}
            if len(expected) != len(index['files']):
                raise ValueError('Duplicate index payload')
            seen = set()
            for member in iterator:
                name = safe_path(member.name, prefix)
                if not member.isfile() or name not in expected or name in seen:
                    raise ValueError('Undeclared, duplicate or non-regular payload')
                record = expected[name]
                if member.size != record['bytes']:
                    raise ValueError('Payload size differs')
                data = tar.extractfile(member).read()
                if sha256(data).hexdigest() != record['sha256'] or record['source_sha256'] != record['sha256']:
                    raise ValueError('Payload digest differs')
                path = destination/name
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as out:
                    out.write(data)
                seen.add(name)
                parents[record['parent_id']] = record['split']
            if seen != set(expected):
                raise ValueError('Missing payload')
        # Hash all padding/trailing bytes as part of the exact TAR object.
        while stream.read(4*1024*1024):
            pass
        if stream.hash.hexdigest() != row['sha256'] or stream.bytes != row['bytes']:
            raise ValueError('TAR object hash/length differs')
    seen_aliases, counts, images = set(), Counter(), []
    for alias in index['aliases']:
        name, target = safe_path(alias['path'],prefix), safe_path(alias['target'],prefix)
        if name in seen_aliases or name in expected or target not in expected or '/rgb/' not in target:
            raise ValueError('Invalid RGB alias')
        if not any(f'/{head}/images/{index["split"]}/' in name for head in ('segment','pose')):
            raise ValueError('Alias outside native head layout')
        path = destination/name
        path.parent.mkdir(parents=True,exist_ok=True)
        os.link(destination/target,path)
        if path.stat().st_ino != (destination/target).stat().st_ino:
            raise ValueError('RGB aliases must share physical inode')
        seen_aliases.add(name)
        head = name[len(prefix):].split('/')[0]
        counts[head] += 1
        images.append((head,index['split'],str(path)))
    if counts != {'segment': row['images'], 'pose': row['images']} or set(parents) != set(index['parents']):
        raise ValueError('Shard coverage differs')
    if any(r['split'] != index['split'] for r in expected.values()):
        raise ValueError('Payload split differs from shard')
    frames = Counter((r['parent_id'],r['role'],r['view']) for r in expected.values())
    if len(frames) != row['images'] or any(n != 3 for n in frames.values()):
        raise ValueError('Each parent needs six RGB/two-label frames')
    pairs = {(role,view) for role in ('current','goal') for view in ('wrist','left','right')}
    if any({(role,view) for p,role,view in frames if p == parent} != pairs for parent in parents):
        raise ValueError('Missing current/goal camera role')
    return dict(id=row['id'], seconds=time.monotonic()-started, bytes=stream.bytes, parents=parents,
                images=images, payloads=len(seen), aliases=len(seen_aliases))


def accept(root, destination, *, workers=8, expected_manifest_sha):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Acceptance destination must be new and empty')
    destination.mkdir(parents=True)
    started = time.monotonic()  # Before the first archive storage read.
    root = Path(root)
    manifest = pinned(root/'manifest.json', expected_manifest_sha)
    split = pinned(root/manifest['parent_map_path'],SPLIT_SHA)
    if (manifest['approval_sha256'] != APPROVAL_SHA or manifest['parent_map_sha256'] != SPLIT_SHA
            or len(manifest['shards']) != 51):
        raise ValueError('Archive identity or shard coverage differs')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda row: extract_one(root,row,destination),manifest['shards']))
    parents, lists = {}, {(h,s):[] for h in ('segment','pose') for s in ('train','val')}
    for row in rows:
        if parents.keys() & row['parents'].keys():
            raise ValueError('Parent duplicated across shards')
        parents.update(row['parents'])
        for h,s,image in row['images']:
            lists[h,s].append(image)
    wanted = {p:s for p,s in split['parents'].items() if s in ('train','val')}
    if parents != wanted:
        raise ValueError('Exact active parent map differs')
    for (head, group), paths in lists.items():
        if len(paths) != {'train':36060,'val':2520}[group]:
            raise ValueError('Full head counts differ')
        path = destination/head/f'{group}.txt'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('\n'.join(sorted(paths))+'\n')
    for head,schema in manifest['heads'].items():
        save(destination/head/'data.yaml',dict(schema,path=str(destination/head),train='train.txt',val='val.txt'))
    elapsed = time.monotonic()-started
    result = dict(schema='legacy-input-archive-acceptance-v1',status='PASS',target_pass=elapsed<180,
                  target_seconds=180,elapsed_seconds=elapsed,workers=workers,
                  fresh_ephemeral_destination=True,source_tree_traversed=False,
                  server_storage_cache='unknown',manifest_sha256=expected_manifest_sha,parent_map_sha256=SPLIT_SHA,
                  counts_per_head=dict(train=36060,val=2520),parent_counts=dict(Counter(parents.values())),
                  tar_bytes=sum(r['bytes'] for r in rows),payloads=sum(r['payloads'] for r in rows),
                  aliases=sum(r['aliases'] for r in rows),shards=[{k:v for k,v in r.items() if k not in ('parents','images')} for r in rows])
    save(destination/'acceptance.json',result)
    return result
