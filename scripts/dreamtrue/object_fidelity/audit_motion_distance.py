"""Offline analysis of phase and pixel errors in published development renderings.
Never imported by the image model. The benchmark is unchanged.
"""
from score_development_full import *
from common import bgr
from audit_preview_limit import phases
from common import read_rows as detailed
from torch.nn import functional as F
from audit_visible_view import errors
def pose_error(r):
    P=torch.from_numpy(np.load(root/'followPhoto_2100_pose'/(key(r)+'.npy')))
    a,b,c,u=P.split((3,3,9,1),1)
    return errors(r,(a,c.reshape(-1,3,3),b,u.flatten()))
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
        dist=pose_error(r)
        with np.load(root/'followPhoto_2100_pose'/(key(r)+'.npz'))as z:
            ca,cb,cc,cu=torch.from_numpy(z['prior']).split((3,3,9,1),1)
            cmd=errors(r,(ca,cc.reshape(-1,3,3),cb,cu.flatten()))
        for j in np.flatnonzero(v):
            label=next(k for k in ('at_ref_clear','at_ref_obscured','moved_clear','moved_obscured')if phase[k][j])
            logs.append([key(r),label,int(j),float(sim[j]),float(adj[j])if active[j]else None,
                float(orig[j])if active[j]else None,float(dist[j,0]),float(dist[j,1]),float(cmd[j,0]),float(cmd[j,1]),int(c[j,2])])
        if i%12==0:print('audited',i+1,round(time.monotonic()-start,2))
    if not probe:
        w=root/'trajectory_accuracy_energy48.json'
        assert not w.exists() or w.stat().st_size<512
        w.write_text(json.dumps(logs))
    def detail(logs):
        if not logs:return []
        return [len(logs),round(np.mean([x[3] for x in logs]),5),round(np.mean([x[4]for x in logs if x[4]is not None]),5)]
    for name,pair in [('visual',6),('command',8)]:
        for l in ['moved_clear','moved_obscured','at_ref_clear','at_ref_obscured']:
            z=[x for x in logs if x[1]==l]
            print(l,name,*[detail([x for x in z if low<=x[pair]<high]) for low,high in zip([0,1,2,4,10],[1,2,4,10,1e5])])
if __name__=='__main__':run('--probe'in sys.argv)
