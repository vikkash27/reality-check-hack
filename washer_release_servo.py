"""Locate a held neutral washer in the wrist image and release above the tray wall."""
import cv2
import numpy as np

# The frozen gripper grasps a flat washer 128 mm below the reported palm.
PALM_TO_WASHER = .128
# Leave room for the opening pads alongside the fixture's raised block.
RELEASE_PALM_HEIGHT = .232


def held_ring(image, proprio):
    from kinematics import wrist_camera
    palm=np.asarray(proprio["ee_pos"])
    centre,axes,focal=wrist_camera(proprio)
    # Work around the palm rather than searching across the cyan fixture and its holes.
    offsets=np.arange(-.012,.0121,.002)
    xy=np.stack(np.meshgrid(offsets,offsets),axis=-1).reshape(-1,2)+palm[:2]
    theta=np.linspace(0,2*np.pi,48,endpoint=False)
    circle=np.stack((np.cos(theta),np.sin(theta)),axis=1)
    # The observed 56–60 mm M30/M33 washers also vary in apparent size with tilt.
    radii=np.array([.026,.028,.030,.032])
    wavelengths=np.array([1.,.56])
    sample=xy[:,None,None,None,:]+radii[None,:,None,None,None]*wavelengths[None,None,:,None,None]*circle
    z=palm[2]-PALM_TO_WASHER
    camera=(sample-centre[:2])@axes[:2,:]+(z-centre[2])*axes[2,:]
    uv=camera[...,:2]/camera[...,2:3]*[focal,-focal]+[319.5,179.5]
    if np.any(camera[...,2]<=0) or not np.isfinite(uv).all():
        return None
    ix,iy=np.rint(uv).astype(int).transpose(4,0,1,2,3)
    h,w=image.shape[:2]
    if ix.min()<0 or ix.max()>=w or iy.min()<0 or iy.max()>=h:
        return None
    edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),35,105)
    distances=cv2.distanceTransform((edges==0).astype("uint8"),cv2.DIST_L2,3)
    supports=np.mean(distances[iy,ix]<2.5,axis=-1)
    # Both the outer perimeter and bore need independent support despite the finger pads.
    scores=np.min(supports,axis=-1)+.15*supports.mean(axis=-1)-3*np.linalg.norm(xy-palm[:2],axis=1)[:,None]
    i,j=np.unravel_index(np.argmax(scores),scores.shape)
    if supports[i,j].min()<.46:
        return None
    return xy[i],float(2*radii[j])


def update_release(controller,obs,pose):
    """Latch the observed object-to-palm offset before the fingers descend beside the block."""
    from vision import decode
    if controller.stage=="approach":
        controller.release_delta=None
    if (controller.stage!="release" or getattr(controller,"release_delta",None) is not None
            or controller.use_chromatic_rim or pose["gripper"]<.19):
        return
    # Capture at transfer height, before the rim can be lost in the fingers or fixture.
    from kinematics import TABLE_Z
    if pose["ee_pos"][2]-TABLE_Z<.28:
        return
    ring=held_ring(decode(obs["images"]["wrist"]),pose)
    if ring is None:
        return
    centre,_=ring
    controller.release_delta=np.asarray(pose["ee_pos"][:2])-centre


def release_waypoint(controller,xy,height):
    delta=getattr(controller,"release_delta",None)
    if delta is not None and controller.stage in ("release","open","retreat"):
        return np.asarray(xy)+delta,max(height,RELEASE_PALM_HEIGHT)
    return xy,height

def release_grip(controller,pose,opening):
    # The closing stroke keeps compressing a lightweight printed ring. Unload the pads
    # while it is centred above the tray, before driving them fully apart.
    if getattr(controller,"release_delta",None) is not None and controller.stage=="release":
        return float(np.clip(pose["gripper"]+.07, 0., 1.))
    return opening
