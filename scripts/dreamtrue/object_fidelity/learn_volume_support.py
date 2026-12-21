"""Train-only starting field for photograph-supervised appearance learning.
Fit shared blobs of matter by agreeing with colour and silhouette from many camera poses.
No object ID, path string or task id is used to form the vocabulary or select a view.
"""
from canonical_fusion_targets import *
from fit_shape_vocabulary import partition
def membership():
    g,keys,_,_,dist,_=partition(27)
    # Do not allocate an independent prototype to any single scene.
    for i in np.unique(g):
        if (g==i).sum()<2:
            other=np.flatnonzero(np.bincount(g)>=2)
            g[g==i]=min(other,key=lambda j:float(dist[g==i][:,g==j].mean()))
    g=np.unique(g,return_inverse=True)[1]
    assert np.bincount(g).min()>=2
    return g,keys
def priors(indices,keys,n):
    pool=[];orient=[]
    for j in indices:
        rgb,P,R,c=observe(keys[j])
        good=(rgb[...,4]>0).sum((1,2))>120
        candidates=np.flatnonzero(good)
        if not len(candidates):continue
        q=candidates[farthest(c[good],rgb[good],10)]
        orient.append(E[:,:3].T@R[0])
        for idx in q:pool.append((rgb[idx].copy(),P[idx],R[idx],c[idx]))
    rgb,p,r,cam=map(np.stack,zip(*pool))
    use=farthest(cam,rgb,72)
    # Normalise the support of the learned grid to the predominant vertical object axis.
    ground=int(np.argmax(abs(np.mean(orient,0)[2,:])))
    up=np.mean(orient,0)[2,ground]
    direction=np.zeros(3,np.float32);direction[ground]=np.sign(up)
    work=np.asarray([.108,.122,.134],np.float32)
    origin=.06*direction if abs(up)>.94 else np.zeros(3,'f')
    lower=origin-work;upper=origin+work
    # Floor height is learned from the visible training measurements, not loaded for prediction.
    height=((p[0]-E[:,3])@E[:,:3])[2]
    if height<.752 and abs(up)>.965:
        if up>0:lower[ground]=-.008;upper[ground]=.153
        else:upper[ground]=.008;lower[ground]=-.153
    def lattice(a,b,side):
        z=[torch.linspace(float(a[k]),float(b[k]),side,device='cuda')for k in [2,1,0]]
        return torch.stack(torch.meshgrid(*z,indexing='ij'),-1).flip(3).reshape(-1,3).contiguous()
    def field(x):
        d=smooth_hull(x,rgb[use,...,4],convert(r[use]),convert(p[use]))
        return d
    rough=lattice(lower,upper,52)
    support=rough[field(rough)>-.99].cpu().numpy()
    if len(support)>2:
        lower=np.maximum(support.min(0)-.008,lower)
        upper=np.minimum(support.max(0)+.008,upper)
    xyz=lattice(lower,upper,n)
    distance=field(xyz).reshape(n,n,n).clamp(-10.,10.)
    return np.stack([lower,upper]),distance.cpu().numpy().astype('f2'),len(use),rgb
def build(probe,n):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    cv2.setNumThreads(1)
    lbl,keys=membership();atoms=lbl.max()+1
    print('atom population',np.bincount(lbl).tolist())
    data=np.zeros((atoms,n,n,n),'f2');bbox=np.zeros((atoms,2,3),'f')
    colors=np.zeros((atoms,3),'f')
    t=time.monotonic()
    choose=sorted(range(atoms),key=lambda i:-(lbl==i).sum())
    for i in choose[:2 if probe else atoms]:
        ids=np.flatnonzero(lbl==i)
        b,a,count,rgb=priors(ids,keys,n)
        data[i]=a;bbox[i]=b
        colors[i]=np.median(rgb[...,:3][rgb[...,3]>0],axis=0)/255.
        print('atom',i,'views',count,'bbox',np.rint(b.flatten()*1000).astype(int),'capacity',int((a>-.5).sum()),round(time.monotonic()-t,3))
    path=root/('matter_grid_'+str(n)+('_trial'if probe else '')+'.npz')
    with path.open('xb')as f:np.savez(f,keys=keys,membership=lbl,box=bbox,colour=colors,occupancy=data)
    print('peak VRAM',torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':build('--probe'in sys.argv,int(sys.argv[1]))

