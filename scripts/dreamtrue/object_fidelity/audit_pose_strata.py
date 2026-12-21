"""Diagnose the already scored 8 development clips. No generator imports this file."""
from score_closed_dev import *
import tempfile
from common import D,S,bgr,video_write
import torch.nn.functional as F

def phases(r):
    n=nframes(r)
    with np.load(D/r['reward']) as raw:pose=raw['object_pose'][:n,0].astype('f')
    center=np.linalg.norm(pose[:,:3]-pose[:1,:3],axis=1)
    angle=2*np.arccos(np.clip(abs(pose[:,3:]@pose[0,3:]),0,1.))
    ref=(center+.04*angle)<.002
    delta=np.r_[0,np.linalg.norm(np.diff(pose[:,:3],axis=0),axis=1)+.08*np.arccos(np.clip(abs((pose[1:,3:]*pose[:-1,3:]).sum(1)),0.,1.))]
    moved=np.convolve(delta,np.ones(5)/5,mode='same')>.0005
    with np.load(S/'gt'/(key(r)+'.npz')) as raw:
        areas=(raw['x'][...,7:9]>0).sum((1,2))
    seen=np.interp(np.arange(n),np.arange(0,n,4),areas[:,0]/areas[:,1].clip(1))
    return {'at_ref_clear':ref&(seen>.88),'at_ref_obscured':ref&(seen<=.88),'moved_clear':~ref&(seen>.88),'moved_obscured':~ref&(seen<=.88),'moving':moved,'still_at_new_pose':(~ref)&(~moved)}

def audit(dry):
    from common import read_rows
    data=json.loads((area/'development_inputs.json').read_text())
    table={(x['task'],x['episode'],x['tag']):x for x in data}
    chosen=sys.argv[1:]
    candidates={name:json.loads((root/name/'summary.json').read_text())for name in chosen if name!='--probe'}
    work=[r for r in read_rows('dev')if(r['task'],r['source_episode_index'],'B')in table]
    assert len(work)==8
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    start=time.monotonic()
    result={}
    for r in sorted(work,key=nframes,reverse=True)[:1 if dry else 8]:
        n=nframes(r)
        def pick(tag):return table[(r['task'],r['source_episode_index'],tag)]
        with np.load(area/'dev'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==pick('GT')['sha256']
            c,v,g=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        info=phases(r)
        with np.load(root/'motion_first_5100_view_errors.npz')as f:uv,angle,dist,dz,confidence,motion,visible=f[key(r)].T
        moved=motion>.5
        assert len(motion)==len(c)
        info.update(steady=(~moved),tight=moved&(uv<=2.)&(angle<=5.),fair=moved&(uv<=5.)&(angle<=10.)&((uv>2.)|(angle>5.)),bad_turn=moved&(uv<=5.)&(angle>10.),bad_center=moved&(uv>5.)&(angle<=10.),bad_both=moved&(uv>5.)&(angle>10.),tight_full=moved&(uv<=2.)&(angle<=5.)&info['moved_clear'],tight_partial=moved&(uv<=2.)&(angle<=5.)&info['moved_obscured'])
        methods={tag:next(z for z in bank if z['episode']==r['source_episode_index'] and z['task']==r['task'])for tag,bank in candidates.items()}
        result[key(r)]={}
        for name,row in methods.items():
            y,_=extract(model,row,c,v)
            sim=(F.normalize(y.double(),dim=1)*F.normalize(g.double(),dim=1)).sum(1).numpy()
            assert abs(sim[v].mean()-row['scores']['same_frame'])<1e-5
            result[key(r)][name]={k:[int((m&v).sum()),sim[m&v].sum().item()]for k,m in info.items()}
        print('scored',key(r),round(time.monotonic()-start,2))
    if not dry:
        for name in candidates:
            with (root/name/'motion_conditioned_report.json').open('x')as fp:json.dump({k:d[name]for k,d in result.items()},fp,indent=1)
    for group in info:
        def summary(name):
            m,x=np.array([rec[name][group]for rec in result.values()]).sum(0)
            return int(m),round(float(x/max(m,1)),6)
        print(group,summary(next(iter(candidates)))[0],[summary(k)[1]for k in methods])
if __name__=='__main__':audit('--probe'in sys.argv)


