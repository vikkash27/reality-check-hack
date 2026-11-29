"""Derive exact physical support labels from immutable rendered masks and poses.

Host instance pixels establish scene occlusion. First-hit rays against the pinned
visual mesh establish self-occlusion and depth, using each saved camera matrix.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .capture import WIDTH, HEIGHT
from .support_labels import SUPPORT_CLASSES, EXTRA_KEYPOINT_NAMES, part_faces


class VisualMeshes:
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / 'manifest.json').read_bytes()
        self.manifest_sha256 = sha256(raw).hexdigest()
        self.entries = {Path(row['file']).stem: row for row in json.loads(raw)['parts']}

    @lru_cache(maxsize=14)
    def part(self, name):
        row = self.entries[name]
        dims = dict(row, shape=row['kind'], hole=row.get('hole', row.get('inner_diameter', 0.)))
        if row['kind'] == 'bolt':
            dims.update(tip_x=-.5*(row['length']+row['head_height']),
                        under_head_x=.5*(row['length']-row['head_height']))
        return SimpleNamespace(**dims)

    @lru_cache(maxsize=14)
    def triangles(self, name):
        path = self.root / self.entries[name]['file']
        vertices, faces = [], []
        for line in path.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == 'v':
                vertices.append(list(map(float, fields[1:4])))
            elif fields and fields[0] == 'f':
                indices = [int(value.split('/')[0])-1 for value in fields[1:]]
                faces.extend([indices[0], indices[i], indices[i+1]] for i in range(1,len(indices)-1))
        triangles = np.asarray(vertices, dtype=float)[np.asarray(faces)]
        return triangles[:,0], triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]

    def ray_depth(self, name, origin, direction):
        """Ray parameter in camera-Z metres because its camera direction has Z=1."""
        vertex, edge1, edge2 = self.triangles(name)
        cross = np.cross(direction, edge2)
        det = np.einsum('ij,ij->i',edge1,cross)
        valid = np.abs(det)>1e-12
        inverse = np.divide(1.,det,out=np.zeros_like(det),where=valid)
        offset = origin-vertex
        u = np.einsum('ij,ij->i',offset,cross)*inverse
        q = np.cross(offset,edge1)
        v = q@direction*inverse
        depth = np.einsum('ij,ij->i',edge2,q)*inverse
        hit = valid & (u>=-1e-8) & (v>=-1e-8) & (u+v<=1+1e-8) & (depth>0)
        return float(depth[hit].min()) if np.any(hit) else None

    def file_hashes(self):
        return {row['file']:sha256((self.root/row['file']).read_bytes()).hexdigest()
                for row in self.entries.values()}


def project(camera, points):
    rotation = np.asarray(camera['world_to_camera_R'])
    translation = np.asarray(camera['world_to_camera_t'])
    xyz = np.asarray(points)@rotation.T+translation
    pixel = xyz@np.asarray(camera['K']).T
    xy = np.divide(pixel[:,:2],pixel[:,2,None],out=np.zeros_like(pixel[:,:2]),where=pixel[:,2,None]!=0)
    return xy,xyz[:,2]


def mesh_face_visibility(meshes, obj, camera, center, normal, probes, mask, *, solid_center):
    points = np.asarray([center,*probes])
    xy,z = project(camera,points)
    if z[0]<=0 or not (0<=xy[0,0]<=WIDTH-1 and 0<=xy[0,1]<=HEIGHT-1):
        return 0,dict(front_facing=False,probes_visible=0,probes=4,method='host mask + visual mesh first-hit depth')
    camera_position = np.asarray(camera['camera_position_world'])
    front = bool(np.dot(normal,camera_position-center)>0)
    rotation = np.asarray(obj['world_rotation'])
    position = np.asarray(obj['world_position'])
    origin = rotation.T@(camera_position-position)
    camera_rotation = np.asarray(camera['world_to_camera_R'])
    intrinsic_inverse = np.linalg.inv(np.asarray(camera['K']))
    evidence=[]
    for pixel, expected in zip(xy,z):
        x,y=np.rint(pixel).astype(int)
        on_host = bool(expected>0 and 0<=x<WIDTH and 0<=y<HEIGHT and mask[y,x]==obj['instance_id'])
        first = None
        if on_host:
            direction_world = camera_rotation.T@intrinsic_inverse@np.array([x,y,1.])
            first = meshes.ray_depth(obj['class_name'],origin,rotation.T@direction_world)
        good = bool(first is not None and abs(first-expected)<=.003)
        evidence.append(dict(on_host=on_host,expected_camera_depth_m=float(expected),
            first_visual_mesh_depth_m=first,visible=good))
    visible = front and sum(row['visible'] for row in evidence[1:])>=2
    if solid_center:
        visible = visible and evidence[0]['visible']
    return (2 if visible else 1),dict(front_facing=front,
        probes_visible=sum(row['visible'] for row in evidence[1:]),probes=4,
        center_on_host_surface=evidence[0]['visible'],method='host mask + visual mesh first-hit depth',
        mesh=obj['class_name']+'.obj',surface_evidence=evidence)


def relabel_frame(frame, mask, meshes):
    names = [*frame['keypoints']['names'],*EXTRA_KEYPOINT_NAMES]
    annotations=[]
    for obj in frame['objects']:
        if not obj['visible_pixels']:
            continue
        rotation=np.asarray(obj['world_rotation']);position=np.asarray(obj['world_position'])
        xy=np.zeros((18,2));world=np.zeros((18,3));visibility=np.zeros(18,dtype=int);faces=[]
        if obj['role']=='fixture':
            xy[:14]=frame['keypoints']['xy'];world[:14]=frame['keypoints']['world_m']
            visibility[:14]=frame['keypoints']['visibility'];class_id=0
        else:
            part=meshes.part(obj['class_name'])
            class_id=SUPPORT_CLASSES.index({'bolt':'bolt_post','nut':'nut_support','washer':'washer_support'}[part.shape])
            for slot,local,normal,radius in part_faces(part,rotation):
                u=np.array([0.,1.,0.]) if part.shape=='bolt' else np.array([1.,0.,0.])
                v=np.cross(normal,u)
                ring=[rotation@(local+radius*d)+position for d in (u,-u,v,-v)]
                center=rotation@local+position;outward=rotation@normal
                visible,proof=mesh_face_visibility(meshes,obj,frame['camera'],center,outward,ring,mask,solid_center=slot==14)
                xy[slot]=project(frame['camera'],[center])[0][0];world[slot]=center;visibility[slot]=visible
                faces.append(dict(keypoint=names[slot],slot=slot,local_m=local.tolist(),world_m=center.tolist(),
                    normal_world=outward.tolist(),probe_world_m=np.asarray(ring).tolist(),visibility=visible,visibility_proof=proof))
        annotations.append(dict(class_id=class_id,class_name=SUPPORT_CLASSES[class_id],
            host_instance_id=obj['instance_id'],host_name=obj['name'],host_part_class=obj['class_name'],
            host_role=obj['role'],host_world_position=position.tolist(),host_world_rotation=rotation.tolist(),
            bbox_xyxy=obj['bbox_xyxy'],keypoints=dict(names=names,xy=xy.tolist(),world_m=world.tolist(),visibility=visibility.tolist()),faces=faces))
    return annotations
