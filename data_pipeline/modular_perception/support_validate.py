"""Validate physical face visibility, projection, host ownership and YOLO shape."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .capture import write_json


def validate_support(root,output):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=json.loads((root/'records.json').read_bytes())
    counts=Counter();visible=Counter();hidden=Counter();parents=Counter();views=[];max_error=0.
    for record in records:
        parents[record['split']]+=1
        for frame in record['frames']:
            mask=np.array(Image.open(root/frame['instance_mask']))
            camera=frame['camera']; R=np.array(camera['world_to_camera_R']);t=np.array(camera['world_to_camera_t']);K=np.array(camera['K'])
            for ann in frame['support_instances']:
                assert np.any(mask==ann['host_instance_id'])
                counts[(record['split'],ann['class_name'])]+=1
                for face in ann['faces']:
                    xyz=R@np.array(face['world_m'])+t
                    if xyz[2]>0:
                        xy=(K@xyz)[:2]/xyz[2]
                        error=np.max(np.abs(xy-np.array(ann['keypoints']['xy'][face['slot']])))
                        max_error=max(max_error,float(error));assert error<1e-6
                    proof=face['visibility_proof']
                    if face['visibility']==2:
                        assert proof['front_facing'] and proof['probes_visible']>=2
                        if face['keypoint']=='bolt_tip':
                            assert proof['center_on_host_surface']
                        visible[(record['split'],face['keypoint'])]+=1
                    else:hidden[(record['split'],face['keypoint'])]+=1
            file=root/'pose_support/labels'/record['split']/(Path(frame['image']).stem+'.txt')
            rows=[list(map(float,x.split())) for x in file.read_text().splitlines()]
            assert len(rows)==len(frame['support_instances'])
            for row in rows:
                assert len(row)==59 and np.isfinite(row).all()
                assert row[0] in (0,1,2,3)
                assert all(v in (0,1,2) for v in row[7::3])
                assert all(0<=v<=1 for i,v in enumerate(row[5:]) if i%3!=2)
            if len(views)<12 and any(f['visibility']==2 for a in frame['support_instances'] for f in a['faces']):
                tile=Image.open(root/frame['image']).convert('RGB');d=ImageDraw.Draw(tile)
                for ann in frame['support_instances']:
                    for face in ann['faces']:
                        x,y=ann['keypoints']['xy'][face['slot']]
                        if face['visibility']:
                            color='lime' if face['visibility']==2 else 'red'
                            d.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
                            d.text((x+4,y+3),ann['host_name']+':'+face['keypoint'],fill=color)
                views.append(tile)
    if views:
        sheet=Image.new('RGB',(1280,360*((len(views)+1)//2)))
        for i,tile in enumerate(views):sheet.paste(tile,((i%2)*640,(i//2)*360))
        sheet.save(output/'visible-cases.png')
    def flat(c):return {f'{s}/{k}':v for (s,k),v in sorted(c.items())}
    result=dict(status='PASS',parents=dict(parents),images=6*len(records),
        host_instances=flat(counts),visible_anchors=flat(visible),hidden_anchors=flat(hidden),
        maximum_reprojection_error_pixels=max_error,overlay=str(output/'visible-cases.png'))
    write_json(output/'validation.json',result)
    return result
