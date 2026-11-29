"""Audited-source reuse must still detect mutated bytes during snapshot copying."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from training.modular_perception.dataset import build_snapshot


class AuditedCopy(unittest.TestCase):
    def test_source_mutated_after_audit_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);shard=root/'shard';shard.mkdir()
            files={};frames=[]
            for index in range(6):
                stem=f'image{index}'
                frames.append(dict(image=f'segment/images/train/{stem}.png'))
                for kind in ('segment','pose'):
                    for folder,suffix in (('images','.png'),('labels','.txt')):
                        path=Path(kind)/folder/'train'/(stem+suffix)
                        target=shard/path;target.parent.mkdir(parents=True,exist_ok=True)
                        target.write_bytes(b'audited bytes')
                        files[str(path)]=sha256(target.read_bytes()).hexdigest()
            records=[dict(parent_id='parent',split='train',frames=frames)]
            manifest=dict(files=files)
            raw=json.dumps(manifest).encode();(shard/'manifest.json').write_bytes(raw)
            audited={str(shard.resolve()):(manifest,records,sha256(raw).hexdigest())}
            (shard/'pose/images/train/image0.png').write_bytes(b'changed after audit')
            with self.assertRaisesRegex(ValueError,'Copied bytes differ'):
                build_snapshot([shard],root/'snapshot',require_validation=False,audited=audited)
            self.assertFalse((root/'snapshot').exists())
            self.assertFalse((root/'snapshot.lock').exists())


if __name__=='__main__':unittest.main()
