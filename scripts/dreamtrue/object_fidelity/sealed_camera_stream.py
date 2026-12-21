"""Cache native first-image and command-only predictions on the 48 development clips.
This module does not load annotations or target RGB beyond the first frame.
"""
from render_lit_robot import capture,base_model,suite,torch,root,rows,length,key,np,S
import sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
supercache=S.parent/'surface_train_20261216'
def folder(step):
    assert step in ('3000','4000')
    return supercache/('camera_input_dev_'+step)
def make(r,models,step):
    path=S/'native_dev_4000'/'raw' if step=='4000' else S.parent/'causal_memory_20261216'/'native_dev_C3000'
    with np.load(path/(key(r)+'.npz'))as f:
        assert f['task']==r['task'] and f['episode']==r['source_episode_index']
        bgr=f['bgr']
        assert len(bgr)==length(r)
    return capture(models,r,bgr)
def write(dst,data):
    with dst.open('xb')as f:
        np.savez(f,*data)
def read(r,step):
    with np.load(folder(step)/(key(r)+'.npz'))as f:
        assert len(f.files)==11
        y,*data=[torch.from_numpy(f['arr_'+str(i)]).cuda()for i in range(11)]
    assert len(y)==length(r)
    return y,tuple(data)
def run(step,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.backends.cudnn.allow_tf32=True
    pool=sorted(rows('dev'),key=length,reverse=True)
    assert len(pool)==48
    folder(step).mkdir(exist_ok=True)
    models=base_model(),suite()
    t=time.monotonic()
    with ThreadPoolExecutor(1)as tp:
        worker=None
        for j,r in enumerate(pool[:1 if probe else 48]):
            file=folder(step)/(key(r)+'.npz')
            if file.exists():
                unused=read(r,step)
                del unused
                continue
            y,args=make(r,models,step)
            data=[a.cpu().numpy()for a in [y,*args]]
            if worker is not None:worker.result()
            worker=tp.submit(write,file,data)
            if j%8==0:print(step,j,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
        if worker is not None:worker.result()
    if probe:
        ym,am=read(r,step)
        assert torch.equal(ym,y) and all(torch.equal(u,v)for u,v in zip(am,args))
    print('ok',time.monotonic()-t)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

