"""Generic image-difference patch features and supervised image-space attention."""
import cv2
import numpy as np

Y, X = np.mgrid[:54, :96].astype('float32')
GRID = np.stack((X, Y), -1)
COORD = (GRID - [48.,27.]).astype('float32') / 40.


def patches(images):
    results = []
    for i in (0,1,2):
        a = images[i].astype(np.float32) / 255.
        b = images[i+3].astype(np.float32) / 255.
        difference = a-b
        channels = np.concatenate((a,b,difference,np.abs(difference)),2)
        one = np.full((*a.shape[:2],1), i-1.,'float32')
        results.append(np.concatenate((channels, cv2.blur(channels,(3,3)),
                        cv2.blur(channels,(7,7)),COORD,COORD**2,one,one**2),axis=-1))
    return np.array(results)


def points(features, arrays):
    x = features
    for i in range(3):
        x = x @ arrays[f'vision_w{i}'].T + arrays[f'vision_b{i}']
        if i < 2:
            x = np.maximum(0.,x)
    # Restrict the expectation to support around its maximum to avoid mixing distinct image peaks.
    flat = x.reshape(3,-1,2)
    peak = np.argmax(flat,axis=1)
    coords = GRID.reshape(-1,2)
    offset = coords[None,:,None,:]-coords[peak][:,None,:,:]
    logits = flat - flat.max(axis=1,keepdims=True) - np.sum(offset**2,axis=-1)/24.
    mass = np.exp(logits*1.8)
    return np.einsum('vnj,nk->vjk',mass,coords)/mass.sum(axis=1)[:,:,None] if False else (
        mass[:,:,:,None] * coords[None,:,None,:]).sum(axis=1)/mass.sum(axis=1)[:,:,None]


def coords_features(uv):
    # Cross-view polynomial regression trained on projected object/seat positions.
    p=(uv[1:].transpose(1,0,2).reshape(2,4)-[48,27,48,27])/30.
    return np.column_stack((np.ones(2), p, p*p, p[:,0]*p[:,1], p[:,2]*p[:,3],
                            p[:,0]*p[:,2],p[:,1]*p[:,3]))


def estimate(images, arrays):
    uv = points(patches(images), arrays)
    xy = np.einsum('jf,jfk->jk', coords_features(uv), arrays['to_world'])
    return xy, uv
