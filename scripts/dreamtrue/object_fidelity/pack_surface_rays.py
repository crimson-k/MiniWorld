"""Prepare projected loss rays and photo targets for a single shared object vocabulary.
The RGB, silhouette, and pose annotations below are supervision from the fixed fitting split.
"""
from canonical_fusion_targets import *
from fit_view_dictionary import partition
def picture(names):
    rgb,P,R,eye=observe(names)
    rng=np.random.default_rng(128583+int(rgb.sum(dtype=np.uint64))%17641)
    n=len(rgb)
    rays=np.zeros((n,768,7),'u1')
    for j,frame in enumerate(rgb):
        visible,full=frame[...,3],frame[...,4]
        edge=(cv2.dilate(full,np.ones((7,7),'u1'))>0)
        v,u=np.where(edge)
        if len(u)<15:continue
        ids=rng.integers(0,len(u),size=768)
        vv,uu=v[ids],u[ids]
        # Pack (u+320*v) into 3 unsigned bytes along with BGR and state.
        z=vv*320+uu
        st=1+(full[vv,uu]>0).astype('u1')+(visible[vv,uu]>0).astype('u1')
        rays[j]=np.column_stack([z%256,(z//256)%256,z//65536,frame[vv,uu,:3],st])
    keep=rays[:,0,-1]>0
    return rays[keep],P[keep],R[keep]
def pack(probe):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    labels,k,_,box,_,_=partition()
    pairs=fit_pairs()
    assert np.array_equal(k,np.asarray(pairs))
    ids=sorted(range(len(pairs)),key=lambda i:-sum((S/'gt'/(k+'.npz')).stat().st_size for k in pairs[i]))
    if probe:ids=ids[:4]
    t=time.monotonic()
    data=[];keys=[]
    with ThreadPoolExecutor(3)as pool:
        todo=[pool.submit(picture,pairs[i])for i in ids[:4]]
        for j,i in enumerate(ids):
            x=todo.pop(0).result()
            if j+4<len(ids):todo.append(pool.submit(picture,pairs[ids[j+4]]))
            data.append(x)
            keys.extend([i]*len(x[0]))
            if j%30==0:print('targets',j,len(keys),round(time.monotonic()-t,2))
    outfile=root/('ray_labels_trial.npz'if probe else 'ray_labels.npz')
    total=sum((S/'gt'/(k+'.npz')).stat().st_size for p in pairs for k in p)
    with outfile.open("xb")as f:np.savez(f,keys=k,group=np.asarray(keys,'i'),**{name:np.concatenate(a)for name,a in zip(['rays','P','R'],zip(*data))})
    print('rays completed',len(keys),'input bytes',total,'output bytes',outfile.stat().st_size)
if __name__=='__main__':pack('--probe'in sys.argv)

