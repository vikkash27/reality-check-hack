"""Pose v1 anchors on actual fixture and part support faces, in world metres."""
import numpy as np

from .capture import WIDTH, HEIGHT, camera_projection

SUPPORT_CLASSES = ('fixture', 'bolt_post', 'nut_support', 'washer_support')
EXTRA_KEYPOINT_NAMES = ('bolt_tip', 'bolt_under_head', 'nut_top_center', 'washer_top_center')


def face_visibility(point, normal, ring, *, camera_position, model, data, view, depth, instance, host):
    """A front-facing physical face with at least two visible host surface probes."""
    points = np.asarray([point, *ring])
    xy, distance, _ = camera_projection(model, data, view, points)
    if distance[0] <= 0 or not (0 <= xy[0, 0] < WIDTH and 0 <= xy[0, 1] < HEIGHT):
        return 0, dict(front_facing=False, probes_visible=0, probes=len(ring))
    front = bool(np.dot(normal, np.asarray(camera_position)-point) > 0)
    count = 0
    for pixel, z in zip(xy[1:], distance[1:]):
        x,y = np.rint(pixel).astype(int)
        if z > 0 and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            count += int(abs(float(depth[y,x])-z) <= .003 and int(instance[y,x]) == host)
    visible = front and count >= min(2, len(ring))
    return (2 if visible else 1), dict(front_facing=front, probes_visible=count, probes=len(ring))


def part_faces(part, rotation):
    """Local centres, outward normals and annulus probes of physical faces."""
    if part.shape == 'bolt':
        # Body +X points toward the head. The opposite shank end is the entry tip.
        head_radius = part.across_flats / 2
        shank_radius = part.diameter / 2
        return [(14, np.array([part.tip_x,0.,0.]), np.array([-1.,0.,0.]), shank_radius*.55),
                (15, np.array([part.under_head_x,0.,0.]), np.array([-1.,0.,0.]),
                 (shank_radius+head_radius)/2)]
    sign = 1. if rotation[2,2] >= 0 else -1.
    index = 16 if part.shape == 'nut' else 17
    outer = part.across_flats / 2 if part.shape == 'nut' else part.outer_diameter / 2
    return [(index, np.array([0.,0.,sign*part.thickness/2]), np.array([0.,0.,sign]),
             (part.hole/2+outer)/2)]


def support_annotations(env, data, view, registry, instance, depth, fixture_keypoints):
    camera = data.cam_xpos[env.model.camera(view).id]
    names = [*fixture_keypoints['names'], *EXTRA_KEYPOINT_NAMES]
    annotations=[]
    for obj in registry:
        selected=instance == obj['instance_id']
        yy,xx=np.where(selected)
        if not len(xx):
            continue
        rotation=data.xmat[obj['body_id']].reshape(3,3)
        position=data.xpos[obj['body_id']]
        xy=np.zeros((18,2));world=np.zeros((18,3));visibility=np.zeros(18,dtype=int)
        faces=[]
        if obj['role']=='fixture':
            xy[:14]=fixture_keypoints['xy'];world[:14]=fixture_keypoints['world_m']
            visibility[:14]=fixture_keypoints['visibility'];class_id=0
        else:
            part=env._parts[obj['name']].part
            class_id=SUPPORT_CLASSES.index({'bolt':'bolt_post','nut':'nut_support','washer':'washer_support'}[part.shape])
            for slot,local,normal,radius in part_faces(part,rotation):
                # Probe the solid face around its centre, preserving the actual hole.
                u=np.array([0.,1.,0.]) if part.shape=='bolt' else np.array([1.,0.,0.])
                v=np.cross(normal,u)
                ring=[local+radius*direction for direction in (u,-u,v,-v)]
                centre=rotation@local+position
                rim=[rotation@p+position for p in ring]
                outward=rotation@normal
                pixels,_,_=camera_projection(env.model,data,view,[centre])
                visible,proof=face_visibility(centre,outward,rim,camera_position=camera,
                    model=env.model,data=data,view=view,depth=depth,instance=instance,host=obj['instance_id'])
                if slot == 14 and visible == 2:
                    x,y = np.rint(pixels[0]).astype(int)
                    _,z,_ = camera_projection(env.model,data,view,[centre])
                    center_visible = (int(instance[y,x]) == obj['instance_id']
                                      and abs(float(depth[y,x])-float(z[0])) <= .003)
                    proof['center_on_host_surface'] = bool(center_visible)
                    if not center_visible:
                        visible = 1
                xy[slot]=pixels[0];world[slot]=centre;visibility[slot]=visible
                faces.append(dict(keypoint=names[slot],slot=slot,local_m=local.tolist(),
                    world_m=centre.tolist(),normal_world=outward.tolist(),probe_world_m=np.asarray(rim).tolist(),
                    visibility=visible,visibility_proof=proof,
                    purpose={'bolt_tip':'post entry for washer or nut', 'bolt_under_head':'washer bearing on standing bolt',
                             'nut_top_center':'support centre at upper nut annulus',
                             'washer_top_center':'support centre at upper washer annulus'}[names[slot]]))
        annotations.append(dict(class_id=class_id,class_name=SUPPORT_CLASSES[class_id],
            host_instance_id=obj['instance_id'],host_name=obj['name'],host_part_class=obj['class_name'],
            host_role=obj['role'],host_world_position=position.tolist(),host_world_rotation=rotation.tolist(),
            bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1],
            keypoints=dict(names=names,xy=xy.tolist(),world_m=world.tolist(),visibility=visibility.tolist()),faces=faces))
    return annotations


def yolo_support_rows(annotations):
    rows=[]
    for ann in annotations:
        x0,y0,x1,y1=ann['bbox_xyxy']
        row=[ann['class_id'],(x0+x1)/(2*WIDTH),(y0+y1)/(2*HEIGHT),(x1-x0)/WIDTH,(y1-y0)/HEIGHT]
        for xy,vis in zip(ann['keypoints']['xy'],ann['keypoints']['visibility']):
            row.extend([xy[0]/WIDTH if vis else 0.,xy[1]/HEIGHT if vis else 0.,vis])
        rows.append(str(int(row[0])) + ' ' + ' '.join(str(float(x)) for x in row[1:]))
    return rows
