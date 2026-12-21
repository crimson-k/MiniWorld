"""Causal development buffer of pre-rendered B and geometry predictions.
No future target, template ID or measured orientation is read.
"""
from transfer_from_render import *
from collect_command_palette import store,src
from rgb_io import sha,pred
from render_lit_robot import capture
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def directory(step):return store(step).parent/("B_observations_dev"+str(step))
def packet(inputs,r,step):
    p=store(step)/(key(r)+'.npz')
    m=json.loads(p.with_suffix('.json').read_text())
    assert m['reference']==sha(pred(src(step),r))and m['observed']==sha(p)
    with np.load(p)as f:
        assert str(f["task"])==r["task"]and int(f["episode"])==r["source_episode_index"]
        package=capture(inputs[0],r,f['bgr'])
    trace=forecast(r,package,inputs[1])
    return package,trace
def save(item,file):
    t=file.with_suffix('.writing')
    with t.open("xb")as f:np.savez(f,*item)
    t.replace(file)
def frozen(r,step):
    with np.load(directory(step)/(key(r)+'.npz'))as f:
        assert len(f.files)==15
        a=[torch.from_numpy(f['arr_'+str(i)]).cuda()for i in range(15)]
    assert len(a[0])==len(a[11])==length(r)
    return (a[0],tuple(a[1:11])),tuple(a[11:])
def export(step,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    learners=((base_model(),suite()),objects())
    pool=sorted(rows('dev'),key=length,reverse=True)
    assert len(pool)==48 and all(r['split']=='train' for r in pool)
    d=directory(step);d.mkdir(exist_ok=True)
    t=time.monotonic()
    with ThreadPoolExecutor(1)as p:
        copy=None
        for i,r in enumerate(pool[:1 if probe else len(pool)]):
            file=d/(key(r)+'.npz')
            if file.exists():
                assert not probe
                h=frozen(r,step)
                del h
                continue
            (y,x),m=packet(learners,r,step)
            a=[y,*x,*m]
            assert len(a)==15
            if copy is not None:copy.result()
            copy=p.submit(save,[v.cpu().numpy()for v in a],file)
            if i%8==0:print(step,i,key(r),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
        if copy is not None:copy.result()
    if probe:
        (u,z),q=frozen(r,step)
        assert all(torch.equal(i,j)for i,j in zip(a,[u,*z,*q]))
    print(step,'complete',len(list(d.glob('*.npz'))))
if __name__=='__main__':export(sys.argv[1],'--probe'in sys.argv)

