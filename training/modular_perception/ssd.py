"""Bounded verified SSD staging, official local label scan, versioned durable caches."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import json,os,shutil,time,uuid
from pathlib import Path
from data_pipeline.modular_perception.capture import CLASSES,write_json
from .image_index import choose_parents


def refresh(root):
    data=json.loads((root/'index.json').read_text())
    data['files']={name:sha256((root/name).read_bytes()).hexdigest() for name in data['files']}
    write_json(root/'index.json',data)
    (root/'index.sha256').write_text(sha256((root/'index.json').read_bytes()).hexdigest()+'\n')


def stage(root,workers=32):
    root=Path(root);refs=json.loads((root/'references.json').read_text())
    for folder in ['rgb']+[f'{kind}/{item}/{split}' for kind in ('segment','pose') for item in ('images','labels') for split in ('train','val')]:
        (root/folder).mkdir(parents=True,exist_ok=True)
    started=time.monotonic();total_bytes=0
    def one(ref):
        size=0
        target=root/'rgb'/ref['name']
        raw=Path(ref['rgb']['path']).read_bytes()
        if sha256(raw).hexdigest()!=ref['rgb']['sha256']:raise ValueError('Source RGB changed: '+ref['rgb']['path'])
        target.write_bytes(raw);size+=len(raw)
        for kind in ('segment','pose'):
            image=root/kind/'images'/ref['split']/ref['name']
            os.link(target,image)
            raw=Path(ref[kind]['path']).read_bytes()
            if sha256(raw).hexdigest()!=ref[kind]['sha256']:raise ValueError('Source label changed: '+ref[kind]['path'])
            (root/kind/'labels'/ref['split']/(Path(ref['name']).stem+'.txt')).write_bytes(raw);size+=len(raw)
        return size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,ref) for ref in refs]
        for done,future in enumerate(as_completed(futures),1):
            total_bytes+=future.result()
            if done%500==0 or done==len(refs):
                elapsed=time.monotonic()-started
                print(json.dumps(dict(event='ssd_staging',copied_images=done,total_images=len(refs),bytes=total_bytes,
                    elapsed_seconds=elapsed,mb_per_second=total_bytes/max(elapsed,1)/1e6,
                    projected_remaining_seconds=elapsed/done*(len(refs)-done))),flush=True)
    for kind in ('segment','pose'):
        for split in ('train','val'):
            paths=[str(root/kind/'images'/split/ref['name']) for ref in refs if ref['split']==split]
            (root/kind/(split+'.txt')).write_text('\n'.join(paths)+'\n')
    data=json.loads((root/'index.json').read_text());data['staging']=dict(images=len(refs),bytes=total_bytes,seconds=time.monotonic()-started,root=str(root),cache='SSD PNG, no RAM image cache')
    write_json(root/'index.json',data);refresh(root)
    return data['staging']


def make_fast(main,fast):
    refs=json.loads((main/'references.json').read_text());excluded=set(json.loads((main/'index.json').read_text()).get('excluded_parent_ids',[]));refs=[r for r in refs if r['parent_id'] not in excluded];by_parent={r['parent_id']:r for r in refs if r['split']=='train'}
    chosen={r['parent_id'] for r in choose_parents(list(by_parent.values()),1000)}
    fast.mkdir(parents=True,exist_ok=False)
    data=json.loads((main/'index.json').read_text());data['counts']=dict(train=6000,val=2520,test=0);data['fast_training_subset']=True
    selected=[r for r in refs if r['split']=='val' or r['parent_id'] in chosen]
    write_json(fast/'references.json',selected);shutil.copyfile(main/'validation_parents.json',fast/'validation_parents.json')
    for kind in ('segment','pose'):
        directory=fast/kind;directory.mkdir()
        for split in ('train','val'):
            (directory/(split+'.txt')).write_text('\n'.join(str(main/kind/'images'/split/r['name']) for r in selected if r['split']==split)+'\n')
        config=json.loads((main/kind/'data.yaml').read_text());config.update(path=str(directory),train=str(directory/'train.txt'),val=str(directory/'val.txt'))
        write_json(directory/'data.yaml',config)
    data['files']={str(p.relative_to(fast)):sha256(p.read_bytes()).hexdigest() for p in fast.rglob('*') if p.is_file()}
    write_json(fast/'index.json',data);refresh(fast)


def scan_and_cache(root,heads,cache_root,report_path):
    import numpy as np
    import ultralytics
    from ultralytics.data.dataset import YOLODataset,DATASET_CACHE_VERSION
    from ultralytics.data.utils import save_dataset_cache_file,load_dataset_cache_file
    root=Path(root);reports=[];scans={};bad_parents=set();scan_results={}
    refs=json.loads((root/'references.json').read_text());lookup={r['name']:r for r in refs}
    for kind in heads:
        for split in ('train','val'):
            paths=sorted((root/kind/(split+'.txt')).read_text().splitlines())
            ds=object.__new__(YOLODataset);ds.im_files=paths;ds.prefix=f'{kind}/{split}: ';ds.use_keypoints=kind=='pose';ds.single_cls=False;ds.augment=split=='train'
            ds.data={'names':list(CLASSES) if kind=='segment' else ['fixture']}
            if kind=='pose':ds.data['kpt_shape']=[14,3]
            ds.get_label_files()
            content=[(p,lookup[Path(p).name][kind]['sha256'],lookup[Path(p).name]['rgb']['sha256']) for p in paths]
            key=sha256(json.dumps(dict(version=DATASET_CACHE_VERSION,ultralytics=ultralytics.__version__,kind=kind,split=split,content=content),sort_keys=True).encode()).hexdigest()
            durable=Path(cache_root)/ultralytics.__version__/DATASET_CACHE_VERSION/kind/split/key
            local_cache=Path(ds.label_files[0]).parent.with_suffix('.cache')
            restored=False
            if durable.exists():
                for blob in sorted(durable.glob('*/labels.cache')):
                    raw=blob.read_bytes()
                    if sha256(raw).hexdigest()==blob.parent.name:
                        local_cache.write_bytes(raw)
                        try:
                            c=load_dataset_cache_file(local_cache)
                            if c['hash']==ds.get_cache_hash() and c['version']==DATASET_CACHE_VERSION:
                                scans[kind,split]=(ds,c,durable,local_cache);restored=True;break
                        except Exception:pass
            if restored:
                print(json.dumps(dict(event='label_cache_restored',head=kind,split=split,key=key,images=len(paths))),flush=True);continue
            verify,args=ds.verify_args();labels=[];sums=[0,0,0,0];msgs=[]
            with ThreadPoolExecutor(max_workers=16) as pool:
                for path,result in zip(paths,pool.map(verify,args)):
                    label,nm,nf,ne,nc,msg=ds.result_to_label(result)
                    for i,value in enumerate((nm,nf,ne,nc)):sums[i]+=value
                    if msg or nc:
                        ref=lookup[Path(path).name]
                        reports.append(dict(image=path,source=ref['rgb']['path'],parent_id=ref['parent_id'],head=kind,split=split,reason=msg or 'Official verifier rejected image',rejected=label is None or bool(nc)))
                    if label is None or nc:bad_parents.add(lookup[Path(path).name]['parent_id'])
                    if label is not None:labels.append(label)
                    if msg:msgs.append(msg)
            c=dict(labels=labels,results=(sums[1],sums[0],sums[2],sums[3],len(paths)),msgs=msgs,version=DATASET_CACHE_VERSION)
            scans[kind,split]=(ds,c,durable,local_cache)
            scan_results[kind+'/'+split]=dict(results=list(c['results']),msgs=list(c['msgs']))
            print(json.dumps(dict(event='official_local_scan',head=kind,split=split,images=len(paths),missing=sums[0],found=sums[1],empty=sums[2],corrupt=sums[3],warnings=msgs)),flush=True)
    for kind in ('segment','pose'):
        for split in ('train','val'):
            path=root/kind/(split+'.txt');paths=path.read_text().splitlines()
            path.write_text('\n'.join(p for p in paths if lookup[Path(p).name]['parent_id'] not in bad_parents)+'\n')
    for (kind,split),(ds,c,durable,local_cache) in scans.items():
        ds.im_files=sorted((root/kind/(split+'.txt')).read_text().splitlines());ds.get_label_files()
        keep=set(ds.im_files);c['labels']=[label for label in c['labels'] if label['im_file'] in keep]
        c['hash']=ds.get_cache_hash()
        if bad_parents:c['results']=(len(c['labels']),0,sum(len(label['cls'])==0 for label in c['labels']),0,len(ds.im_files))
        save_dataset_cache_file(ds.prefix,local_cache,c,DATASET_CACHE_VERSION)
        raw=local_cache.read_bytes();blob=durable/sha256(raw).hexdigest();blob.mkdir(parents=True,exist_ok=True)
        target=blob/'labels.cache'
        if not target.exists():
            temporary=blob/('.labels-'+uuid.uuid4().hex+'.tmp');temporary.write_bytes(raw);temporary.replace(target)
        write_json(blob/'metadata.json',dict(head=kind,split=split,local_path=str(local_cache),version=DATASET_CACHE_VERSION,ultralytics=ultralytics.__version__,cache_hash=c['hash'],images=len(ds.im_files)))
    data=json.loads((root/'index.json').read_text());data['counts']={split:len((root/'segment'/(split+'.txt')).read_text().splitlines()) for split in ('train','val')};data['counts']['test']=0
    data['excluded_parent_ids']=sorted(bad_parents)
    data['effective_validation_parent_sha256']=sha256(json.dumps(sorted({r['parent_id'] for r in refs if r['split']=='val' and r['parent_id'] not in bad_parents})).encode()).hexdigest()
    write_json(root/'index.json',data);refresh(root)
    result=dict(scan_results=scan_results,official_ultralytics=ultralytics.__version__,cache_version=DATASET_CACHE_VERSION,affected_files=reports,excluded_parent_ids=sorted(bad_parents),counts=data['counts'],rule='Only official verifier rejects; legitimate (0,0,0) anchors retained. A rejected parent is explicitly excluded as a six-view group.')
    write_json(report_path,result)
    return result
