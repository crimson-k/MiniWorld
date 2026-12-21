"""Offline analysis of phase and pixel errors in published development renderings.
Never imported by the image model. The benchmark is unchanged.
"""
from score_development_full import *
from common import bgr
from audit_preview_limit import phases
from common import read_rows as detailed
from torch.nn import functional as F
def run(probe):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pool=sorted(detailed('dev'),key=nframes,reverse=True)
    net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    variant='actorVideo_2500_actor_dev48'
    summary=json.loads((root/variant/'summary.json').read_text())
    db={(s['task'],s['episode']):s for s in summary}
    logs=[];start=time.monotonic()
    for i,r in enumerate(pool[:1 if probe else 48]):
        n=nframes(r)
        with np.load(area/'development48'/(key(r)+'.npz'))as f:
            c,v,t=f['crops'],f['valid'],torch.from_numpy(f['gt'])
            h=str(f['sha256'])
        candidate=db[r['task'],r['source_episode_index']]
        assert candidate['gt_hash']==h
        y,_=extract(net,candidate,c,v)
        y,t=F.normalize(y.double(),dim=1),F.normalize(t.double(),dim=1)
        sim=(y*t).sum(1).numpy()
        adj=np.r_[0.,(y[1:]*y[:-1]).sum(1).numpy()]
        orig=np.r_[0.,(t[1:]*t[:-1]).sum(1).numpy()]
        active=np.r_[False,v[1:]&v[:-1]]
        assert abs(sim[v].mean()-candidate['scores']['same_frame'])<1e-6
        phase=phases(r)
        for j in range(4):
            pick=(np.arange(n)%4==j)
            for k,s in {'all':np.ones(n,bool),**phase}.items():
                a=pick&s&v;b=pick&s&active
                logs.append([key(r),j,k,int(a.sum()),float(sim[a].sum()),int(b.sum()),float(adj[b].sum()),float(orig[b].sum())])
        if i%12==0:print('audited',i+1,round(time.monotonic()-start,2))
    if not probe:
        with (root/'temporal_phase_development48.json').open('x')as h:json.dump(logs,h)
    for k in ('all','at_ref_clear','moved_clear','moved_obscured','moving','still_at_new_pose'):
        def stats(j):
            m,s,n,a,b=np.array([x[3:]for x in logs if x[2]==k and (x[1]==j or j==4)]).sum(0)
            return [int(m),round(s/max(1,m),5),round(a/max(1,n),5),round(b/max(1,n),5)]
        print(k,*map(stats,range(5)))
if __name__=='__main__':run('--probe'in sys.argv)
