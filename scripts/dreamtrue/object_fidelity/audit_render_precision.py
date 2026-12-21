"""Measure the repeatability of the emitter and of the output recording.
First RGB, commands and an immutable, already-generated B are the only inputs.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from apply_registered_colour import *
from pathlib import Path
from rgb_io import sha
import tempfile
def stat(a,b):
    d=np.abs(a.astype(np.float32)-b.astype(np.float32))
    return [round(float(d.mean()),8),round(float(d.max()),8),int(np.count_nonzero(d)),d.size]
@torch.no_grad()
def splat_observation(pack,trace,splat):
    idx=torch.arange(min(12,len(pack[0])),device='cuda')
    x,uv,ref,origin,poses,_,tf=get(pack,idx,(0,))
    return surface(splat,trace,idx,pack[2][idx],origin[:,0],ref,pack[6][pack[2][idx]],False).cpu().numpy()
def run(step,probe):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    net=restore('associagram_3200')
    splat,prior=pointModel('pointFine_14600'),canvas('litArmatlas_4200')
    pool=sorted(rows('dev'),key=length,reverse=True)
    cases=pool[:1]if probe else [r for r in pool if (r['task'],r['source_episode_index']) in {
        ('move_can_pot',920033),('dump_bin_bigbin',920234),('move_playingcard_away',920125),('place_empty_cup',920083)}]
    assert len(cases)==(1 if probe else 4)
    for r in cases:
        package,trace=frozen(r,step);item=key(r)
        print(item,'frames',length(r))
        for det in (False,True):
            torch.use_deterministic_algorithms(det)
            torch.backends.cudnn.deterministic=det
            p=splat_observation(package[1],trace,splat)
            q=splat_observation(package[1],trace,splat)
            a=emit(net,package,prior,trace,splat)
            b=emit(net,package,prior,trace,splat)
            with tempfile.TemporaryDirectory(dir=Path(os.environ['localdir'])/'work')as d:
                d=Path(d);f=d/'one.mp4';g=d/'two.mp4';h=d/'repeat.mp4'
                video_write(f,a);video_write(g,b);video_write(h,a)
                assert sha(f)==sha(h)
                t=read_video(f,list(range(len(a))));u=read_video(g,list(range(len(a))))
                print(det,'moving input',stat(p,q),'raw output',stat(a,b),'decoded',stat(t,u),'same?',sha(f)==sha(g))
                if det:assert np.array_equal(a,b) and sha(f)==sha(g)
        del package,trace
    print('complete',torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

