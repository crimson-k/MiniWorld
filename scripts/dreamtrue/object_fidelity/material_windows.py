"""Manually identified development windows, based only on generated C frames.
No object IDs, simulation state, task tokens or future footage are provided to the ranking model.
All indices below are frame numbers, not normalized positions.
"""
from rgb_io import *
from collections import namedtuple
import json,time,sys
p=Path(os.environ['mem'])
cache=Path(os.environ['mc'])
cases={
'beat_block_hammer__920180':[68,108,136],
'dump_bin_bigbin__920225':[124,336,376],
'move_can_pot__920033':[68,140,204],
'move_playingcard_away__920125':[60,124,184],
'place_empty_cup__920083':[76,124,172],
'place_shoe__920280':[68,112,180],
'dump_bin_bigbin__920234':[156,184,232],
'place_shoe__33':[92,116,184],
}
def videos(spec=None):
    # The filenames map clip identities. Their contents never enter any text prompt.
    if spec is None:spec=cases
    for row in rows('dev'):
        name=row['task']+'__'+str(row['source_episode_index'])
        if name in spec:
            assert row['split']=='train'
            with np.load(cache/'subject_parts_v1'/('dev4000_'+key(row)+'.npz'))as data:
                signal=data['signal'].transpose(0,2,3,1)
                rect=data['rect']
            initial=read_video(D/row['video'],[0])[0]
            x0,y0=rect[0]
            raw=signal[:,:,:,:3].copy()
            raw[0]=initial[y0:y0+128,x0:x0+128]
            for frame in spec[name]:
                k=frame//4
                assert k*4==frame and 0<k<len(raw)
                yield row,frame,raw[:k+1],signal[:k+1],rect[:k+1]

def choose_frames(images):
    # One anchor and three previously emitted frames. No future.
    q=len(images)-1
    idx=[0,round(.42*q),round(.74*q),q-2]
    assert min(idx)>=0 and max(idx)<q and len(set(idx))==len(idx)
    return idx

def mark(im,m,label,n=252):
    image=cv2.resize(im,(n,n),interpolation=cv2.INTER_CUBIC)
    vis=cv2.resize(m,(n,n),interpolation=cv2.INTER_LINEAR)
    halo=cv2.GaussianBlur(cv2.dilate(vis,np.ones((15,15),np.uint8)),(13,13),4).astype('f')/255.
    a=np.clip(.26+.84*halo,0.,1.)
    image=np.clip(image*a[:,:,None]+(1.-a[:,:,None])*151,0,255).astype('uint8')
    cv2.rectangle(image,(1,1),(n-2,n-2),(242,242,242),2)
    tw,th=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.68,2)[0]
    cv2.rectangle(image,(3,3),(tw+13,th+14),(33,39,42),-1)
    cv2.putText(image,label,(8,th+8),0,.68,(240,240,240),2,cv2.LINE_AA)
    return image

def compose(images,masks,indices,names):
    v=[mark(images[i],masks[i],name) for i,name in zip(indices,names)]
    if len(v)==6:return np.vstack((np.hstack(v[:3]),np.hstack(v[3:])))
    return np.hstack(v)
