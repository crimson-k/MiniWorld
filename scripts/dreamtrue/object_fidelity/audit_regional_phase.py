"""After export only: partition the existing local metric, exactly retaining frame indices.
No features, coordinates, masks or colors are saved. Does not feed the generator.
"""
from score_development_full import *
from audit_preview_limit import phases
from common import read_rows as detailed,D,S,bgr,video_write
from torch.nn import functional as F
import tempfile,cv2

def audit(tags,probe):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    sample=sorted(detailed('dev'),key=nframes,reverse=True)
    assert len(sample)==48
    allrows={}
    for tag in tags:
        if tag in ('GT','B','C','control'):continue
        a=json.loads((root/tag/'summary.json').read_text());assert len(a)==48
        allrows[tag]={(r['task'],r['episode']):r for r in a}
    t=time.monotonic()
    for j,r in enumerate(sample[:1 if probe else len(sample)]):
        n=nframes(r)
        data=json.loads((area/'development48'/(key(r)+'.json')).read_text())
        with np.load(area/'development48'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==data['GT']['sha256']
            c,v,g=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        info=phases(r)
        with np.load(S/'gt'/(key(r)+'.npz'))as f:
            vis=(f['x'][...,7]>0).sum((1,2))
        size=np.interp(np.arange(n),np.arange(0,n,4),vis)
        info.update(tiny=size<650,small=(size>=650)&(size<1750),large=size>=1750)
        info["all"]=np.ones(n,dtype=bool)
        with tempfile.TemporaryDirectory(dir=area/'work')as tmp:
            results={}
            for name in tags:
                if name=='control':
                    p=Path(tmp)/'rec.mp4'
                    video_write(p,bgr(D/r['video'],range(n)))
                    row=dict(tag='control',task=r['task'],episode=r['source_episode_index'],source=str(p),sha256=enc.sha(p),frames=n)
                else:
                    row=data[name] if name in data else allrows[name][r['task'],r['source_episode_index']]
                y=g if name=='GT' else extract(net,row,c,v)[0]
                same=(F.normalize(y.double(),dim=1)*F.normalize(g.double(),dim=1)).sum(1).numpy()
                change=(F.normalize(y[1:].double(),dim=1)*F.normalize(y[:-1].double(),dim=1)).sum(1).numpy()
                if name!='control':
                    assert np.isclose(same[v].mean(),row['scores']['same_frame'],atol=.0001)
                    assert np.isclose(change[v[1:]&v[:-1]].mean(),row['scores']['adjacent'],atol=.0001)
                tab={}
                for h,sel in info.items():
                    m=sel&v
                    m2=m[1:]&v[:-1]
                    tab[h]=[int(m.sum()),float(same[m].sum()),int(m2.sum()),float(change[m2].sum())]
                results[name]=tab
            if j==0:observed={}
            observed[key(r)]=results
        if j%12==0:print("rows",j+1,round(time.monotonic()-t,2))
    for hg in info:
        def avg(tag):
            n,f,m,a=np.sum([r[tag][hg]for r in observed.values()],0)
            return (int(n),round(f/max(1,n),5),round(a/max(1,m),5))
        print(hg,avg(tags[0])[0],[avg(u)[1:]for u in tags])
    if not probe:
        with (root/'dev_phase_audit_camera_B.json').open('x')as f:json.dump(observed,f)

if __name__=='__main__':audit([q for q in sys.argv[1:]if not q.startswith('--')],'--probe'in sys.argv)

