"""Freeze only first-frame localisation and command FK predictions. Training labels live separately."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rgb_io import D,read_video,robot,key,sha,FK,manifest
from appearance_fk import arm_frames
from infer_command_motion import load_cmd,command_infer
from surface_patches import batchval,anchor,reader,root
from common import S,E
from scipy.spatial.transform import Rotation
cache=Path(os.environ['MW_BANK_INPUTS'])

@torch.no_grad()
def project_labels(row,corner):
    # Training-only multi-view visual hull, restricted to this one trajectory.
    assert row['split']=='train'
    with np.load(S/'gt'/(key(row)+'.npz')) as z:
        a=z['x'];pose=z['pose']
    assert len(a)==1+(row['raw_length']-1)//4 and np.array_equal(a[0,:,:,:3],read_video(D/row['video'],[0])[0])
    v=np.count_nonzero(a[...,7],axis=(1,2))
    f=np.count_nonzero(a[...,8],axis=(1,2))
    ok=np.flatnonzero(f>50)
    assert len(ok)>0 and v[0]>0
    # Sample a trajectory at 24 instants; reserve a separate supervision view for each update.
    ids=np.unique(np.r_[0,ok[np.linspace(0,len(ok)-1,24).round().astype(int)]])
    R=E[:,:3]@Rotation.from_quat(pose[ids][:,[4,5,6,3]]).as_matrix()
    T=pose[ids,:3]@E[:,:3].T+E[:,3]
    asfloat=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
    rot=asfloat(R);p=asfloat(T)
    full=asfloat(a[ids,:,:,8])[:,None]/255
    dil=F.max_pool2d(full,3,1,1)
    u=torch.linspace(-.176,.176,97,device='cuda')
    xyz=torch.cartesian_prod(u,u,u)
    def project(x,j):
        y=x@rot[j].T+p[j]
        uv=torch.round(y[:,:2]*(358.64218/y[:,2:].clamp_min(.05))+y.new_tensor([159.5,119.5])).long()
        i=uv[:,0];k=uv[:,1]
        return k.clamp(0,239)*320+i.clamp(0,319),(k>=0)&(k<240)&(i>=0)&(i<320),y[:,2]
    for j in [0,*range(len(ids)-1,0,-1)]:
        idx,on,z=project(xyz,j)
        xyz=xyz[(dil[j].flatten()[idx]>.5)|(~on if j else False)]
    assert len(xyz)>0,(key(row),'empty hull')
    colors=asfloat(a[ids,:,:,:3])/255.
    vis=asfloat(a[ids,:,:,7])>0
    xy=torch.arange(76800,device='cuda')
    rays=torch.stack([(xy%320-159.5)/358.64218,(xy//320-119.5)/358.64218,torch.ones_like(xy)],-1)
    depth=[]
    for j in range(len(ids)):
        idx,on,z=project(xyz,j)
        buf=z.new_full((76800,),4.)
        buf.scatter_reduce_(0,idx,z.masked_fill(~on,4.),'amin')
        depth.append(buf.view(240,320))
    depth=-F.max_pool2d(-torch.stack(depth)[:,None],3,1,1)[:,0]
    good=vis&(depth<3.)
    loc=(rays[None]*depth.flatten(1)[:,:,None]-p[:,None])@rot
    # Shared physical units, local x/y/z normalized by 17.6 cm. No asset model.
    loc=loc/.176
    loc=loc.reshape(len(ids),240,320,3).clamp(-1.,1.)
    x,y=corner
    mask=good[0,y:y+128,x:x+128].float()[None,None]
    w=F.avg_pool2d(mask,4)
    nocs=F.avg_pool2d(loc[0,y:y+128,x:x+128].permute(2,0,1)[None]*mask,4)/w.clamp_min(.001)
    # Compact surface point supervision, XYZ, BGR, visibility-weight and camera direction.
    count=good.sum((1,2)).float()
    pdf=good.flatten(1).float()
    pdf[:,0]+=(count<1).float()
    ix=torch.multinomial(pdf,512,replacement=True)
    j=torch.arange(len(ids),device='cuda')[:,None]
    cloud=torch.cat([loc.flatten(1,2)[j,ix],colors.flatten(1,2)[j,ix]],-1)
    norm=torch.as_tensor(f[ids],device='cuda',dtype=torch.float32)
    view=F.normalize((-p[:,None]@rot)[:,0],dim=-1)
    conf=(count/norm.clamp_min(1)).clamp(0,1)*torch.clamp(count/120,max=1)
    return dict(frame=(4*ids).astype('i'),points=cloud.half().cpu().numpy(),direction=view.cpu().numpy(),
      quality=conf.cpu().numpy(),nocs=torch.cat((nocs,w),1)[0].half().cpu().numpy(),
      origin=p[0].cpu().numpy(),basis=rot[0].cpu().numpy())

@torch.no_grad()
def predict(row,loc,net,verify):
    # The prediction cache is deliberately unaware of object labels and future pixels.
    ref=batchval(read_video(D/row['video'],[0]))
    first,c=anchor(loc,ref,batchval(robot(row,[0])))
    a=torch.from_numpy(arm_frames(row,range(row['raw_length']))).cuda()[None]
    def call(cmd):
        t,r,p0,_=command_infer(net,(F.avg_pool2d(first,2),c.float(),cmd))
        return torch.cat([t,r.flatten(1)],1),p0
    motion,p0=call(a)
    if verify:
        fake=a.clone(); fake[:,64:]=a[:,64:].flip(1)
        alt,b=call(fake)
        torch.testing.assert_close(motion[:64],alt[:64],atol=.00001,rtol=0)
        torch.testing.assert_close(p0,b)
    return dict(anchor=first[0].float().mul(255).round().byte().cpu().numpy(),corner=c[0].cpu().numpy(),
                pose=motion.cpu().numpy(),center=p0.cpu().numpy())

def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    probe='--probe' in sys.argv
    rows=[list(map(json.loads,(D/('metadata_'+split+'.jsonl')).read_text().splitlines())) for split in ('train','test')]
    assert list(map(len,rows))==[480,120] and not {r['pair']for r in rows[0]}&{r['pair']for r in rows[1]}
    pairs=sorted({r['pair']for r in rows[0]});assert len(pairs)==240
    loc=reader();net=load_cmd('motion_first_5100')
    for sub in ('train','test','labels'):(cache/sub).mkdir(parents=True,exist_ok=True)
    ts=time.monotonic()
    reverse="--reverse" in sys.argv
    for rr in (rows[::-1] if reverse else rows):
        rr.sort(key=lambda r:-r['raw_length'])
        if reverse and rr[0]['split']=='train':rr=rr[80:][::-1]
        if probe:rr=rr[:1]
        for i,r in enumerate(rr):
            tag=key(r);src=cache/r['split']/(tag+'.npz')
            dest=cache/'labels'/(tag+'.npz')
            if reverse and r['split']=='train':
                rank=479-i
                if (cache/'train'/(key(rows[0][rank-10])+'.npz')).exists(): break
            if not src.exists():
                pack=predict(r,loc,net,probe)
                with src.open('xb')as f:np.savez(f,**pack)
            if r['split']=='train' and not dest.exists():
                torch.manual_seed(641+int(hashlib.sha256(tag.encode()).hexdigest()[:7],16))
                with np.load(src)as f:corner=f['corner']
                target=project_labels(r,corner)
                with dest.open('xb')as f:np.savez(f,scene=pairs.index(r['pair']),**target)
            if i%40==0:print('prepared',r['split'],i+1,tag,'elapsed',round(time.monotonic()-ts,2),'peak MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
    if not probe and not reverse:
        stamp=dict(stats=sha(D/'stat.json'),parents={k:sha(root/(k+'.pt'))for k in ('surface_4800','motion_first_5100')})
        for rr in rows:
            split=rr[0]['split']
            stamp[split]={key(r):[r['raw_length'],sha(D/r['action']),sha(cache/split/(key(r)+'.npz'))] for r in rr}
        (cache/'manifest.json').write_text(json.dumps(stamp,indent=2))
    print('done',probe,time.monotonic()-ts)
if __name__=='__main__':main()
