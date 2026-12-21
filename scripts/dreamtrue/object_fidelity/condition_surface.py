"""D. Frozen predictors, fitted on train trajectories. Only first RGB and command FK enter the renderer."""
from pathlib import Path
import os,sys,json,time
import torch,numpy as np
import torch.nn.functional as F
from rgb_io import rows,key,read_video,D,robot,manifest,sha,FK
from surface_patches import anchor,reader,batchval,root,addr
from appearance_fk import arm_frames
from infer_command_motion import command_infer,load_cmd
from detect_photo_shape import VisualPrior
from pose_correspondences import center
from render_moving_radiance import load
from moving_prior_inputs import surface
from particle_observations import logical_crop

@torch.inference_mode()
def render(r,loc,net,field,splat,probe):
    first,corner=anchor(loc,batchval(read_video(D/r['video'],[0])),batchval(robot(r,[0])))
    a=torch.from_numpy(arm_frames(r,range(r['raw_length']))).cuda()[None]
    def forecast(cmd):
        pos,R,p0,_=command_infer(net,(F.avg_pool2d(first,2),corner.float(),cmd))
        return torch.cat([pos,p0[None].expand_as(pos),R.flatten(1)],1)
    pose=forecast(a)
    if probe:
        # Suffix counterfactual cannot alter predictions up to the cut.
        b=a.clone()
        b[:,64:]=a[:,64:].flip(1)
        torch.testing.assert_close(pose[:64],forecast(b)[:64],atol=.00001,rtol=0)
    idx,q,B,_,error=field.match(first,corner,pose[0,3:6])
    tau=(.53-error).clamp(0.,.23)/.23
    pose=center(pose,pose[:,3:6]*(1-tau)+q[None]*tau)
    origin=logical_crop(pose)
    state=pose,idx.view(1),B[None],error.view(1)
    values=[]
    for i in torch.arange(len(pose),device=a.device).split(12):
        g=torch.zeros_like(i)
        m=surface(splat,state,i,g,origin[i].float(),first[g],corner[g].float())
        cov=m[:,3:4]
        # Corrected RGB, occupancy, relative depth and reliable first-view support.
        v=torch.cat((cov*m[:,[16,15,14]],cov,cov*(.5+.5*m[:,4:5]),m[:,13:14]),1)
        frame=v.new_zeros((len(i),240,320,6))
        frame[addr(origin[i])]=v.permute(0,2,3,1)
        x=F.avg_pool2d(frame.permute(0,3,1,2),2).permute(0,2,3,1)
        assert torch.isfinite(x).all()
        values.append(x.clamp(0,1).mul(255).round().byte().cpu().numpy())
    return np.concatenate(values)

def main():
    torch.set_num_threads(1)
    out=Path(os.environ['objdir'])
    part=sys.argv[1]
    assert part in ('train','test')
    table=[{a:r[a] for a in ('video','task','action','raw_length','episode_index','split')}
       for r in map(json.loads,(D/f'metadata_{part}.jsonl').read_text().splitlines())]
    table.sort(key=lambda r:-r['raw_length'])
    parents=['surface_4800','motion_first_5100','softPhotos_prior','pointFine_14600']
    train=set(map(key,rows('fit')))
    assert len(train)==432 and not train.intersection(map(key,rows('test')))
    if part=='train':assert train<=set(map(key,table))
    models=reader(),load_cmd(parents[1]),VisualPrior('softPhotos'),load(parents[3])
    start=time.monotonic()
    probe='--probe' in sys.argv
    record={'version':'fk14_surface_rgb6_v1','stats':manifest['stats'],'parents':{k:sha(root/(k+'.pt')) for k in parents},'rows':{}}
    for j,r in enumerate(table[:1] if probe else table):
        dst=out/(key(r)+'.npy')
        assert r['split']==part and sha(D/r['action'])==manifest['actions'][dst.name]
        if not dst.exists():
            v=render(r,*models,probe)
            temp=dst.with_suffix('.building')
            with temp.open('xb')as f:np.save(f,v,allow_pickle=False)
            temp.rename(dst)
        q=np.load(dst,mmap_mode='r')
        assert q.shape==(r['raw_length'],120,160,6) and q.dtype==np.uint8
        record['rows'][dst.name]=[len(q),sha(D/r['action']),r['video']]
        if j%30==0 or j+1==len(table):print(j+1,len(table),dst.name,q.shape,'area',q[0,:,:,3].sum()/255,'seconds',round(time.monotonic()-start,1),flush=True)
    if not probe:
        assert len(record['rows'])==(480 if part=='train' else 120)
        with (out/(part+'.json')).open('x') as f:json.dump(record,f)
if __name__=='__main__':main()

