from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from .input_archive import encoded, extract_one, safe_path, verify_completed, build, APPROVAL_SHA


class ArchiveTests(unittest.TestCase):
    def fixture(self, root, corruption=None):
        prefix='shards/train-0000/'
        files,aliases,payloads=[],[],[]
        for role in ('current','goal'):
            for view in ('wrist','left','right'):
                stem=f'p-eval-{role}-{view}'
                rgb=prefix+'rgb/'+stem+'.png'
                for path,data in [(rgb,b'RGB'),(prefix+'segment/labels/train/'+stem+'.txt',b'13 0 0'),(prefix+'pose/labels/train/'+stem+'.txt',b'0 1 1')]:
                    files.append(dict(path=path,bytes=len(data),sha256=sha256(data).hexdigest(),source_sha256=sha256(data).hexdigest(),parent_id='p',split='train',role=role,view=view))
                    payloads.append((path,data))
                for head in ('segment','pose'):
                    aliases.append(dict(path=prefix+head+'/images/train/'+stem+'.png',target=rgb))
        index=dict(schema='legacy-input-archive-index-v1',id='train-0000',prefix=prefix,parents=['p'],split='train',files=files,aliases=aliases)
        data=encoded(index)
        path=root/'sample.tar'
        with tarfile.open(path,'w') as tar:
            for name,raw in [(prefix+'manifest.json',data)]+payloads:
                info=tarfile.TarInfo(name)
                info.size=len(raw)
                tar.addfile(info,BytesIO(b'BAD' if corruption=='payload' and raw==b'RGB' else raw))
            if corruption=='link':
                info=tarfile.TarInfo(prefix+'bad-link');info.type=tarfile.SYMTYPE;info.linkname='/tmp/bad';tar.addfile(info)
        row=dict(id='train-0000',path='sample.tar',index_sha256=sha256(data).hexdigest(),sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,images=6)
        if corruption=='tar':row['sha256']='0'*64
        return row

    def test_shared_rgb_and_native_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row=self.fixture(root);out=root/'out'
            result=extract_one(root,row,out)
            self.assertEqual((result['payloads'],result['aliases']),(18,12))
            a=out/'shards/train-0000/pose/images/train/p-eval-goal-left.png'
            b=out/'shards/train-0000/segment/images/train/p-eval-goal-left.png'
            self.assertEqual(a.stat().st_ino,b.stat().st_ino)
            self.assertTrue(Path(str(a).replace('/images/','/labels/')).with_suffix('.txt').exists())

    def test_payload_mutation_rejected(self):
        self.reject('payload')
    def test_tar_mutation_rejected(self):
        self.reject('tar')
    def test_tar_links_rejected(self):
        self.reject('link')
    def reject(self,corruption):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row=self.fixture(root,corruption)
            with self.assertRaises(ValueError):extract_one(root,row,root/'out')
    def completed_pair(self,root,corruption=None):
        row=self.fixture(root,corruption)
        with tarfile.open(root/'sample.tar') as tar:
            raw=tar.extractfile(tar.getmembers()[0]).read()
        index=json.loads(raw)
        (root/'shards').mkdir();(root/'indexes').mkdir()
        (root/'sample.tar').rename(root/'shards/train-0000.tar')
        (root/'indexes/train-0000.json').write_bytes(raw)
        shard={k:v for k,v in index.items() if k!='schema'}
        shard['files']=[{k:v for k,v in r.items() if k!='bytes'} for r in index['files']]
        return row,shard

    def test_reuse_rehashes_complete_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row,shard=self.completed_pair(root)
            reused=verify_completed(root,shard)
            self.assertEqual(reused['sha256'],row['sha256'])
            self.assertEqual(reused['images'],6)

    def test_reuse_rejects_bad_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row,shard=self.completed_pair(root,'payload')
            with self.assertRaises(ValueError):verify_completed(root,shard)

    def test_reuse_rejects_changed_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row,shard=self.completed_pair(root)
            shard['parents']=['other']
            with self.assertRaises(ValueError):verify_completed(root,shard)

    def test_incomplete_pair_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(verify_completed(Path(tmp),dict(id='train-0000')))

    def test_checkpoint_resume_does_not_reread_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row,shard=self.completed_pair(root)
            source=root/'source';source.mkdir()
            with tarfile.open(root/'shards/train-0000.tar') as tar:
                for i,r in enumerate(shard['files']):
                    data=tar.extractfile(r['path']).read()
                    (source/str(i)).write_bytes(data)
                    r['source']='/data/'+str(i)
            frozen={'parents':{'p':'train'}}
            map_sha=sha256(encoded(frozen)).hexdigest()
            plan=dict(approval_sha256=APPROVAL_SHA,parent_map_sha256=map_sha,
                      parent_map=frozen,shards=[shard],heads={})
            plan_path=root/'plan.json';plan_path.write_bytes(encoded(plan))
            checkpoints=[];output=root/'archive'
            with patch('data_pipeline.modular_perception.input_archive.SPLIT_SHA',map_sha):
                first=build(plan_path,source,output,checkpoint=lambda:checkpoints.append(1))
                self.assertEqual(first['source_reads']['files'],18)
                self.assertEqual(len(checkpoints),1)
                (output/'manifest.json').unlink()
                for f in source.iterdir():f.unlink()
                resumed=build(plan_path,source,output)
                self.assertEqual(resumed['source_reads']['files'],0)
                self.assertEqual(first['shards'],resumed['shards'])

    def test_unsafe_paths(self):
        for name in ('/tmp/x','shards/x/../escape','shards/x//double','shards/other/a'):
            with self.assertRaises(ValueError):safe_path(name,'shards/x/')

if __name__=='__main__':unittest.main()
