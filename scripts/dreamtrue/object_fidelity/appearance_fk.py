"""Recover the current view from images and commanded gripper coordinates. No object models."""
import numpy as np
from rgb_io import FK,manifest,sha,D,key
from common import K,E
def arm_frames(row,idx):
    # Existing controller targets only. The origins are the two finger pads' midpoints.
    keyname=key(row)
    assert sha(D/row['action'])==manifest['actions'][keyname+'.npy']
    with np.load(FK.parent/'fk'/(keyname+'.npz'))as record:
        tr=record['xf'][idx];opening=record['opening'][idx]
    pad=tr[:,:,7:9,:,3]+tr[:,:,7:9,:,0]*.055
    origin=pad.mean(2)@E[:,:3].T+E[:,3]
    orient=E[:,:3]@tr[:,:,6,:,:3]
    return np.concatenate((origin,orient.reshape(*origin.shape[:2],9),opening[...,None]),-1).astype('f')

