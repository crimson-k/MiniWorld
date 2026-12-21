"""Offline sensitivity of the existing 8 development clips to controlled camera errors.
Tests use copies of reference photographs only. Not a model, never imported at inference.
The output diagnostics contain feature distances only. No generated comparison videos.
"""
import cv2, tempfile, time
from score_closed_dev import *
from common import D,bgr,video_write,read_rows
from audit_preview_limit import phases
from torch.nn import functional as F
def run(probe):
    cv2.setNumThreads(1)
    rows=json.loads((area/'development_inputs.json').read_text())
    table={(x['task'],x['episode']):x for x in rows if x['tag']=='GT'}
    work=[r for r in read_rows('dev') if (r['task'],r['source_episode_index']) in table]
    assert len(work)==8
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    start=time.monotonic()
    results=[]
    for r in sorted(work,key=nframes,reverse=True)[:1 if probe else 8]:
        n=nframes(r);row=table[r['task'],r['source_episode_index']]
        with np.load(area/'dev'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==row['sha256']
            c,v,g=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        phase=phases(r)
        data=bgr(D/r['video'],range(n))
        for kind in ('roundtrip','width1','width2','width4','mixed1','gaussian55','gaussian95','gaussian150','mix1blur'):
            with tempfile.TemporaryDirectory(dir=area/'work')as tmp:
                x=data
                if kind.startswith('width'):x=np.roll(x,int(kind[-1]),axis=2)
                if kind.startswith('gaussian'):
                    sigma=float(kind[8:])*.01
                    x=np.array([cv2.GaussianBlur(u,(0,0),sigma) for u in x])
                if kind in ('mixed1','mix1blur'):
                    x=np.roll(x,1,axis=2)
                    if kind=='mix1blur':x=np.array([cv2.GaussianBlur(u,(0,0),.83) for u in x])
                    else:x=(x.astype('i')+np.roll(x,-1,axis=1).astype('i')+1).__floordiv__(2).astype('uint8')
                p=Path(tmp)/'frame_control.mp4'
                video_write(p,x)
                z=dict(task=r['task'],episode=r['source_episode_index'],source=str(p),sha256=enc.sha(p),frames=n)
                y,_=extract(net,z,c,v)
                sim=(F.normalize(y.double(),dim=1)*F.normalize(g.double(),dim=1)).sum(1).numpy()
                for name,msk in dict(all=v,**phase).items():
                    val=sim[msk&v]
                    results.append((key(r),kind,name,len(val),float(val.sum())))
        print(key(r),round(time.monotonic()-start,1))
    if not probe:
        with (root/'physical_error_sensitivity_8.json').open('x')as f:json.dump(results,f)
    for phase in ('all','moved_clear','moved_obscured'):
        for tag in sorted(set(q[1]for q in results)):
            a,b=map(sum,zip(*[(q[3],q[4])for q in results if q[1]==tag and q[2]==phase]))
            print(phase,tag,a,round(b/max(a,1),5))
if __name__=='__main__':run('--probe'in sys.argv)

