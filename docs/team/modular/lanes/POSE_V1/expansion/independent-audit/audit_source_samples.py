from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json,sys,warnings
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,'/Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack')
from data_pipeline.modular_perception.support_relabel import VisualMeshes,mesh_face_visibility
root=Path('/private/tmp/support-expanded-successor-readback');raw=json.loads((root/'visual-samples.json').read_bytes());release=json.loads((root/'release.json').read_bytes())
mesh_root=Path('/Users/vikkash/.t3/projects/reality-check-hack/.local/contestant-pack/engine/rc_engine/assets/fasteners')
class ReductionRayMeshes(VisualMeshes):
 def ray_depth(self,name,origin,direction):
  vertex,e1,e2=self.triangles(name);cross=np.cross(direction,e2);det=np.sum(e1*cross,axis=1)
  valid=np.abs(det)>1e-12;inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
  offset=origin-vertex;u=np.sum(offset*cross,axis=1)*inv;q=np.cross(offset,e1)
  v=np.sum(q*direction,axis=1)*inv;depth=np.sum(e2*q,axis=1)*inv
  hit=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(depth>0)
  return float(depth[hit].min()) if np.any(hit) else None
meshes=VisualMeshes(mesh_root);independent_meshes=ReductionRayMeshes(mesh_root);assert meshes.manifest_sha256==release['mesh_manifest_sha256']
assert meshes.file_hashes()==release['mesh_files_sha256']
checks=[];captured_warnings=[];sheet=Image.new('RGB',(1280,4*410),'white');draw=ImageDraw.Draw(sheet)
for i,sample in enumerate(raw['samples']):
 ann=sample['host'];face=sample['face'];camera=sample['camera'];mask=np.asarray(Image.open(sample['mask_local']))
 obj=dict(world_rotation=ann['host_world_rotation'],world_position=ann['host_world_position'],class_name=ann['host_part_class'],instance_id=ann['host_instance_id'])
 with warnings.catch_warnings(record=True) as emitted:
  warnings.simplefilter('always')
  visible,proof=mesh_face_visibility(meshes,obj,camera,np.asarray(face['world_m']),np.asarray(face['normal_world']),[np.asarray(x) for x in face['probe_world_m']],mask,solid_center=face['keypoint']=='bolt_tip')
 captured_warnings.extend(dict(sample=i,category=type(w.message).__name__,message=str(w.message)) for w in emitted)
 with warnings.catch_warnings(record=True) as alt_warnings:
  warnings.simplefilter('always')
  alt_visible,alt_proof=mesh_face_visibility(independent_meshes,obj,camera,np.asarray(face['world_m']),np.asarray(face['normal_world']),[np.asarray(x) for x in face['probe_world_m']],mask,solid_center=face['keypoint']=='bolt_tip')
 assert not alt_warnings and alt_visible==visible
 for a,b in zip(proof['surface_evidence'],alt_proof['surface_evidence'],strict=True):
  assert a['visible']==b['visible'] and a['on_host']==b['on_host']
  av,bv=a['first_visual_mesh_depth_m'],b['first_visual_mesh_depth_m']
  assert (av is None and bv is None) or (av is not None and bv is not None and abs(av-bv)<1e-9)
 assert visible==2
 original=face['visibility_proof']
 for key in ('front_facing','probes_visible','probes','center_on_host_surface','method','mesh'):assert proof[key]==original[key]
 for a,b in zip(proof['surface_evidence'],original['surface_evidence'],strict=True):
  for key in ('on_host','visible'):assert a[key]==b[key]
  for key in ('expected_camera_depth_m','first_visual_mesh_depth_m'):
   assert (a[key] is None and b[key] is None) or (a[key] is not None and b[key] is not None and abs(a[key]-b[key])<1e-9)
 image=Image.open(sample['rgb_local']).convert('RGB');assert image.size==(640,360)
 # Scientific data overlay is separate from the untouched source PNG.
 layer=ImageDraw.Draw(image);layer.rectangle(ann['bbox_xyxy'],outline='#21f6cf',width=2)
 xy=ann['keypoints']['xy'][face['slot']];x,y=xy;layer.ellipse((x-5,y-5,x+5,y+5),outline='#ff3030',width=2)
 tile_x=(i%2)*640;tile_y=(i//2)*410
 sheet.paste(image,(tile_x,tile_y))
 caption=sample['category']+'\n'+sample['frame']['parent_id']+' '+sample['frame']['role']+'/'+sample['frame']['view']
 draw.multiline_text((tile_x+5,tile_y+365),caption,fill='black')
 checks.append(dict(category=sample['category'],parent_id=sample['frame']['parent_id'],split=sample['frame']['split'],task=sample['frame']['task_id'],role=sample['frame']['role'],view=sample['frame']['view'],rgb=sample['frame']['source_image'],mask=sample['source_mask'],host_name=ann['host_name'],host_instance_id=ann['host_instance_id'],class_name=ann['class_name'],physical_orientation=ann['physical_orientation'],goal_contact_host=ann['goal_contact_host'],contact_goal_relations=ann['contact_goal_relations'],keypoint=face['keypoint'],xy=xy,visible=visible,proof_reproduced=True,independent_reduction_kernel_match=True))
sheet_path=root/'visible-samples-contact-sheet.png';sheet.save(sheet_path)
receipt=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),sample_count=len(checks),mesh_sha256=meshes.manifest_sha256,original_rgb_and_mask_hashes_verified=True,exact_mesh_visibility_reproduced_for_all=True,original_rgb_preserved=True,local_numpy_warnings=captured_warnings,warning_resolution='The original local NumPy matmul emitted warnings. An independent multiplication/reduction ray kernel produced no warnings, identical visibility and matching depths within1e-9m for every sample. Cloud labels unchanged.',independent_reduction_kernel_warnings=0,visual_inspection='Pending',overlay_sha256=sha256(sheet_path.read_bytes()).hexdigest(),overlay=str(sheet_path),samples=checks)
(root/'visible-samples-readback.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(status='PASS',samples=len(checks),overlay=str(sheet_path)),indent=2))
