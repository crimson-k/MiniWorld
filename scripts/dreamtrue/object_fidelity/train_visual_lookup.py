"""Train a pairwise visual memory by supervising within-surface matches, not object motion.
Annotated training rotations and visibility are used only in make_labels(). No asset lookup.
At deployment surface coordinates are read from an emitted image and an earlier RGB image alone.
"""
import os,time,math,json,sys
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import torch,numpy as np
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from train_memory_prior import home,source,target,key,rows,sha,length,randomize
from surface_lookup import SurfaceLookup,look,grid,pool

def load(part):
    assert part in ('fit','dev')
    seq=sorted(rows(part),key=length,reverse=True)
    files={r['episode_index']:r['reward']for r in map(json.loads,(P(os.environ['data'])/'metadata_train.jsonl').read_text().splitlines())}
    stride=4 if part=='fit'else 1
    def read(row):
        name=key(row)+'.npz'
        assert row['split']=='train'
        with np.load(source/(part+'_C4000_s'+str(stride))/name)as f:
            center=f['rect'][1::4//stride].astype(np.int64)
            raw=f['crop'][1::4//stride,:,:,:3]
        with np.load(target/'gt'/name)as f:gt=f['x'];pose=f['pose']
        assert len(gt)==len(raw)
        with np.load(P(os.environ['data'])/files[row['episode_index']])as z:
            k=z['K'];e=z['E']
        # Map homogeneous object coordinates to homogeneous image coordinates.
        r=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
        t=pose[:,:3]@e[:,:3].T+e[:,3]
        mat=np.concatenate((k@e[:,:3]@r,(k@t[...,None])),axis=2)
        trans=np.broadcast_to(np.eye(4),(len(t),4,4)).copy()
        trans[:,:3]=mat
        trans[:,:2]-=center[:,:,None]*mat[:,2:3]
        inv=np.linalg.inv(trans)
        yy,xx=np.mgrid[0:128,0:128]
        clean=gt[np.arange(len(gt))[:,None,None],center[:,1,None,None]+yy,center[:,0,None,None]+xx]
        images=np.concatenate((clean[...,:3],raw,clean[...,7:9]),-1)
        labels=np.stack([trans,inv],1).astype(np.float32)
        return torch.from_numpy(images),torch.from_numpy(labels)
    starts=np.cumsum([0]+[(length(r)+3)//4 for r in seq])
    clips=torch.empty((int(starts[-1]),128,128,8),dtype=torch.uint8,device='cuda')
    meta=torch.empty((len(clips),2,4,4),device='cuda')
    top=torch.empty(len(clips),dtype=torch.long,device='cuda')
    now=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        todo={j:pool.submit(read,c)for j,c in enumerate(seq[:3])}
        for j in range(len(seq)):
            source0,pose=todo.pop(j).result()
            if j+3<len(seq):todo[j+3]=pool.submit(read,seq[j+3])
            i,h=starts[j:j+2];clips[i:h].copy_(source0)
            meta[i:h].copy_(pose);top[i:h]=int(i)
    print('loaded',part,len(seq),len(clips),round(time.monotonic()-now,2))
    return clips.permute(0,3,1,2),meta,top,[key(r)for r in seq]

def jitter(n,device,augment):
    m=torch.eye(4,device=device)[None].expand(n,-1,-1).clone()
    inv=m.clone()
    if augment:
        rnd=lambda *a:torch.rand(n,*a,device=device)*2-1
        angle=rnd()*.33
        c,s=torch.cos(angle),torch.sin(angle)
        r=torch.stack((c,-s,s,c),1).view(n,2,2)
        scale=1.+rnd(1,1)*.08
        m[:,:2,:2]=r*scale
        inv[:,:2,:2]=r.transpose(1,2)/scale
        bias=63.5*(1-m[:,:2,:2].sum(2))+rnd(2)*6.
        m[:,:2,2]=bias
        inv[:,:2,2]=-(inv[:,:2,:2]@bias[:,:,None])[:,:,0]
    return m,inv

def sample(ds,i,augment=True):
    bank,poses,st,_=ds
    b=len(i)
    pick=torch.rand(b,device=i.device)
    j=torch.where(pick>.57,torch.maximum(st[i],i-torch.randint(1,14,(b,),device=i.device)),st[i])
    assert torch.all(j<i)
    v=bank[torch.cat([i,j])].float()/255.
    tr,inv=jitter(b*2,i.device,augment)
    pix=grid(128).to(i.device).flatten(2)*64+63.5
    coords=(tr[:,:2,:2]@pix+tr[:,:2,2:3]-63.5)/64
    gt0,gt1=look(v,coords.reshape(b*2,2,128,128)).chunk(2)
    # Clean, artificially degraded training views keep texture and projected labels in correspondence.
    # Generated frames are used only for an independent domain check, never as measured pose labels.
    cur=randomize(gt0[:,:3],1.12)
    ref=randomize(gt1[:,:3],.9)
    ref=torch.where((j==st[i])[:,None,None,None],gt1[:,:3],ref)
    if augment:
        bias=(torch.rand(b,1,1,1,device=i.device)-.5)*.085
        cur=(cur+bias).clamp(0,1)
    transform=inv[b:]@poses[j,0]@poses[i,1]@tr[:b]
    return cur,ref,(gt0,gt1,transform,poses[i,0,2,3])

@torch.no_grad()
def make_labels(y,x,trans,zc):
    # A pixel ray identifies a short epipolar segment on an earlier visible surface.
    # Resolve ambiguous depths by the color and silhouette in the two labelled training images.
    # No mesh, texture file, instance ID or renderer is used here.
    b=len(y);v=grid(32).to(y.device).expand(b,-1,-1,-1)
    index=v.reshape(b,2,-1)*64+63.5
    ray=torch.cat((index,torch.ones_like(index[:,:1])),1)
    a=(trans[:,:3,:3]@ray).transpose(1,2)
    z=torch.linspace(-.14,.14,37,device=y.device)
    depth=zc[:,None,None,None]+z[None,None,:,None]
    q=a[:,:,None,:]*depth+trans[:,None,None,:3,3]
    positions=(q[...,:2]/q[...,2:3].clamp_min(.05)-63.5)/64.
    current=look(y,v).flatten(2)
    past=F.grid_sample(x,positions,align_corners=False)
    gap=(current[:,:3,:,None]-past[:,:3]).abs().mean(1)
    confidence=past[:,6]
    score=gap+.035*(z/.14).square()[None,None]+.30*(1-confidence)
    best=score.argmin(2,True)
    pick=lambda a:a.gather(2,best).squeeze(2)
    target=positions.gather(2,best[:,:,:,None].expand(-1,-1,-1,2)).squeeze(2)
    discrepancy=pick(gap)
    strength=current[:,6]*pick(confidence)*torch.exp(-5*discrepancy)
    a=target.permute(0,2,1).reshape(b,2,32,32)
    return a,strength.reshape(b,1,32,32),current[:,6].reshape(b,1,32,32),discrepancy

def loss(out,labels,teacher,ref,metrics=False):
    flow,trust,logits,offsets=out
    coords,w,visible,err=teacher
    y=labels[0][:,:3]
    def avg(t,weight):
        return (weight*t).sum()/weight.sum().clamp_min(1.)
    g=grid(32).to(coords.device)
    target=((coords+1)*16).floor().long().clamp(0,31)
    category=(target[:,1]*32+target[:,0]).flatten(1)
    ce=F.cross_entropy(logits.float().flatten(0,1),category.flatten(),reduction='none').view_as(w)
    coarse=avg(ce,w)
    dev=(offsets+g-coords).norm(dim=1,keepdim=True)*64
    back=look(flow,g.expand(len(w),-1,-1,-1))
    dis=(back-coords).norm(dim=1,keepdim=True)*64
    match=avg((dis.square()+.5).sqrt().log1p(),w)
    smooth=avg((dev.square()+.5).sqrt().log1p(),w)
    photo=look(ref,flow)
    gray=lambda z:z.mean(1,True)
    texture=lambda z:gray(z)-pool(gray(z),5)
    a,b=map(texture,(photo,y))
    gap=(photo-y).abs().mean(1,True)
    wt=F.interpolate(w,(128,128),mode='bilinear',align_corners=False)*labels[0][:,6:7]
    color=avg(gap,wt)
    high=avg((a-b).abs(),wt)
    accept=(torch.exp(-7*gap-9*(a-b).abs())*labels[0][:,6:7]).detach()
    score=F.binary_cross_entropy_with_logits(trust[:,:1],accept,reduction='none')
    quality=avg(score,.035+labels[0][:,6:7])
    area=F.binary_cross_entropy_with_logits(trust[:,1:2],labels[0][:,6:7])
    value=1.4*coarse+1.5*smooth+2.8*match+8*color+4*high+quality+area
    if metrics:
        hit=avg((dis<3.).float(),w)
        return torch.stack([value,hit,avg(dis,w),color,high,quality,area,w.mean()])
    return value

@torch.no_grad()
def test(net,dev,probe):
    source=dev[2]
    indices=torch.arange(0,len(source),8,device='cuda')
    indices=indices[indices>source[indices]]
    report=[]
    for i in indices.split(12):
        x,ref,labels=sample(dev,i,False)
        teacher=make_labels(*labels)
        with torch.autocast('cuda',torch.bfloat16):p=net(x,ref)
        report.append(loss(p,labels,teacher,ref,True))
        if probe:break
    return torch.stack(report).mean(0).cpu().numpy()

def train():
    mode=sys.argv[1]
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(664)
    fit,dev=map(load,['fit','dev'])
    assert not(set(fit[3])&set(dev[3]))
    net=SurfaceLookup().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    tensors=lambda m:list(m.parameters())+[t for t in m.buffers()if t.dtype==torch.float32]
    a,b=map(tensors,(net,ema))
    optimizer=torch.optim.AdamW(net.parameters(),.00018,weight_decay=.0012,fused=True)
    log=dict(train=fit[3],dev=dev[3],code=sha(P(__file__)),net=sha(P('surface_lookup.py')),history=[])
    path=home/('visual_lookup'+('_probe' if probe else ''))
    total=4700
    best=1.e10;t=time.monotonic()
    for count in range(1,(18 if probe else total)+1):
        i=torch.randint(len(fit[2]),(12,),device='cuda')
        i=torch.maximum(i,fit[2][i]+1)
        current,ref,labels=sample(fit,i)
        teacher=make_labels(*labels)
        if count==1:
            # Identity calibration validates camera coordinates and correspondence depth conventions.
            unit=make_labels(labels[0],labels[0],torch.eye(4,device=i.device)[None].expand(len(i),-1,-1),labels[-1])
            assert (grid(32).to(i.device)-unit[0]).abs().max()<.00001
            print('identity geometry',float(unit[1].mean()),float(teacher[1].mean()))
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.0003*min(1.,count/125)*(.12+.88*(.5+.5*math.cos(math.pi*count/total)))
        with torch.autocast('cuda',torch.bfloat16):p=net(current,ref)
        objective=loss(p,labels,teacher,ref)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.012,2/(count+2)))
        if count in (140,total)or count%500==0 or probe and count==18:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(587)
                r=test(ema,dev,probe)
            print('step',count,round(time.monotonic()-t,2),'loss',round(float(objective.detach()),4),'dev',r.round(5),flush=True)
            log['history'].append(dict(step=count,score=r.tolist()))
            if r[0]<best:
                best=float(r[0]);log['selected']=count
                name=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=count),name)
                name.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(log))
    print('peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':train()
