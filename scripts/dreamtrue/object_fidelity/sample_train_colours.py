"""Offline targets for fitting moving neural point radiance. No reference geometry in rollout."""
from canonical_fusion_targets import S,root,train_examples,fit_pairs,key,E,Rotation,np,torch
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import sys
def build(k):
    with np.load(S/'gt'/(k+'.npz'))as f:
        p=f['pose']
        u=f['x'][...,[0,1,2,7,8]]
    assert len(p)==len(u) and u.dtype==np.uint8
    pos=p[:,:3]@E[:,:3].T+E[:,3]
    r=E[:,:3]@Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()
    cen=pos[:,:2]/np.maximum(pos[:,2:],.1)*358.64218+np.array([159.5,119.5])
    org=np.clip(np.rint(cen-63.5),[0,0],[192,112]).astype('i')
    side=np.arange(128)
    z=u[np.arange(len(u))[:,None,None],org[:,1,None,None]+side[None,:,None],org[:,0,None,None]+side]
    return z,np.c_[pos,r.reshape(-1,9),org].astype('f')
def run(probe):
    t=monotonic()
    with np.load(root/'matter_grid_80.npz')as a:
        train=list(a['keys'].flatten());group=np.repeat(a['membership'],2)
    assert set(train)==set(map(key,train_examples())) and len(train)==432
    order=np.argsort([-int((S/'gt'/(k+'.npz')).stat().st_size)for k in train])
    if probe:order=order[:4]
    scene=np.empty((len(order)*100,128,128,5),dtype='u1') if probe else np.empty((23200,128,128,5),dtype='u1')
    labels=[];book=[];n=0
    with ThreadPoolExecutor(4)as pool:
        jobs=[pool.submit(build,train[j])for j in order[:6]]
        for i,j in enumerate(order):
            z,p=jobs.pop(0).result()
            if i+6<len(order):jobs.append(pool.submit(build,train[order[i+6]]))
            if len(z)+n>len(scene):scene=np.concatenate([scene,np.empty((2048,*scene.shape[1:]),'u1')])
            scene[n:n+len(p)]=z;labels.append(p)
            n+=len(p);book.extend([group[j]]*len(p))
            if i%80==0:print(i,n,round(monotonic()-t,2))
    name='observed_lights'+('_trial' if probe else '')+'.npz'
    with (root/name).open('xb')as f:np.savez(f,image=scene[:n],pose=np.concatenate(labels),family=np.asarray(book),keys=np.asarray(train)[order])
    print('examples',n,'elapsed',monotonic()-t)
if __name__=='__main__':run('--probe'in sys.argv)
