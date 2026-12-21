"""Fit-set only. Store pose labels independently from object shape crops and robot inputs."""
from common import *
from appearance_fk import arm_frames
from prepare_surface_labels import train_examples,root
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
import sys,time

def align(image,small):
    # Recover the offsets used when the visual reader selected the training patch.
    corr=cv2.matchTemplate(image,small,cv2.TM_SQDIFF)
    x,y=cv2.minMaxLoc(corr)[2]
    assert np.array_equal(image[y:y+128,x:x+128,:3],small)
    return (x,y)

def process(row,out):
    k=key(row)
    path=out/(k+'.npz')
    if path.exists():return
    inds=np.arange(0,nframes(row),4)
    arms=arm_frames(row,inds)
    with np.load(root/'fit'/(k+'.npz'))as full,np.load(root/'patch_fit'/(k+'.npz'))as crop:
        img=full['images'][...,:3].copy()
        crops=crop['crops'][...,:3].copy()
        first=align(full['ref'],crop['ref'][0,:,:,:3].copy())
    origin=np.array([align(f,c)for f,c in zip(img,crops)],'i')
    with np.load(S/'gt'/(k+'.npz'))as fit:
        pose=fit['pose'].astype('f')
    # Camera pose and first-frame-relative orientation, supervised only in train.
    center=pose[:,:3]@E[:,:3].T+E[:,3]
    rotation=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    change=rotation@rotation[0].T
    labels=np.column_stack((center,change.reshape(len(center),9))).astype('f')
    assert len(arms)==len(origin)==len(labels)==len(inds)
    assert np.allclose(change[0],np.eye(3),atol=1e-5)
    with path.open('xb')as file:np.savez(file,arm=arms,origin=origin,first=first,labels=labels)
    return len(inds)

def prepare(probe):
    d=root/'observation_fit'
    d.mkdir(exist_ok=True)
    todo=sorted(train_examples(),key=nframes,reverse=True)
    t=time.monotonic()
    if probe:todo=todo[:3]
    with ThreadPoolExecutor(3) as tp:
        for i,n in enumerate(tp.map(lambda row:process(row,d),todo)):
            if n and (i%50==0 or probe):print('traces',i,n,round(time.monotonic()-t,2))
    print('done',len(list(d.glob('*.npz'))),round(time.monotonic()-t,2))
if __name__=='__main__':prepare('--probe'in sys.argv)

