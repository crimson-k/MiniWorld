"""Derive compact, view-tolerant colour/shape descriptors from the fitting pairs.
Only the smaller independent representation used during training is loaded.
"""
from canonical_fusion_targets import *
from patch_feature_teacher import make_teacher
def exemplars(pair):
    rgb,P,R,c=observe(pair)
    visible,full=[rgb[...,k]for k in (3,4)]
    seen=(visible>0).sum((1,2))/(full>0).sum((1,2)).clip(1)
    ids=np.flatnonzero((seen>.75)&((visible>0).sum((1,2))>120))
    choices=[0]
    if len(ids)>1:
        extra=farthest(c[ids],rgb[ids],4)
        choices+=list(ids[extra])
    while len(choices)<5: choices.append(0)
    out=[]
    for i in choices[:5]:
        image=rgb[i,:,:,:3].copy()
        y,x=np.where(full[i]>0)
        if not len(x):out.extend([np.full((196,196,3),205,np.uint8)]*2);continue
        mid=np.array([x.min()+x.max(),y.min()+y.max()],dtype=np.float32)*.5
        side=max(x.max()-x.min(),y.max()-y.min())*1.25
        scale=196./max(side,8.)
        image[visible[i]==0]=205
        M=np.c_[np.eye(2)*scale,97.5-scale*mid].astype(np.float32)
        a=cv2.warpAffine(image,M,(196,196),flags=1,borderValue=(205,205,205))
        base=(R[i]@np.array([1.,0.,0.])).astype('f')
        if base[0]**2+base[1]**2>.03:
            K=cv2.getRotationMatrix2D((97.5,97.5),np.rad2deg(np.arctan2(base[1],base[0])),1.)
            out.append(cv2.warpAffine(a,K,(196,196),flags=1,borderValue=(205,205,205)))
        else:out.append(a.copy())
        out.append(a)
    return np.stack(out[:10])
@torch.inference_mode()
def fit(probe):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    pairs=fit_pairs()
    if probe:pairs=sorted(pairs,key=lambda kv:-sum((S/'gt'/(k+'.npz')).stat().st_size for k in kv))[:6]
    teacher=make_teacher();stats=[];patch=[];t=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        todo=[pool.submit(exemplars,k)for k in pairs[:3]]
        for i in range(len(pairs)):
            x=todo.pop(0).result();assert len(x)==10
            if i+3<len(pairs):todo.append(pool.submit(exemplars,pairs[i+3]))
            y=torch.from_numpy(x).cuda().permute(0,3,1,2)[:,[2,1,0]].float()/255.
            y=(y-y.new_tensor([.485,.456,.406])[None,:,None,None])/.225
            with torch.autocast('cuda',torch.bfloat16):feat=teacher.forward_features(y)
            desc=feat['x_norm_patchtokens'].float()
            tok=F.normalize(desc,dim=-1).mean(1)
            middle=F.normalize(desc.reshape(10,14,14,-1)[:,3:11,3:11],dim=-1).mean((1,2))
            stats.append(torch.cat([tok,middle],1).cpu().numpy())
            patch.append(cv2.resize(x[0],(76,76),interpolation=cv2.INTER_AREA))
            if i%40==0:print('encoded',i,round(time.monotonic()-t,2))
    dest=root/('colour_descriptor_probe.npz'if probe else 'colour_descriptor.npz')
    with dest.open('xb')as f:np.savez(f,features=np.stack(stats),keys=np.asarray(pairs),tile=np.stack(patch))
    print(len(pairs),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':fit('--probe'in sys.argv)

