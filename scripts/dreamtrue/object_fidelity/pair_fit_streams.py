"""Paired forecasts for fitting a transport and confidence mixer.
Only the 432 fitting scenes are eligible. Sealed B and C share command, camera and frame zero.
No benchmark row is used to fit either stream or their mixture.
"""
from capture_forecast_sequence import source,capture,ArmRenderer,Fields,base_model,cache
from train_palette_forecasts import divide,store
from rgb_io import rows,key,sha,length
from concurrent.futures import ThreadPoolExecutor
import sys,time,torch,numpy as np,json
def dest():return cache/'B_packet_fit_issued'
def selected(n):
    data=[r for i in range(n)for j in range(4)for r in divide(i,j)[1]]
    assert len(set(map(key,data)))==len(data)==[0,96,240,432][n]
    return sorted(data,key=length,reverse=True)
def feature_inputs(r):
    k=key(r);p=store()/(k+'.npz')
    info=json.loads(p.with_suffix('.json').read_text())
    assert sha(p)==info['digest']
    csource=source(r)
    with np.load(p)as f:
        assert f['task']==r['task']and f['episode']==r['source_episode_index']
        bgr=f['bgr']
    assert len(bgr)==length(r) and bgr.shape==csource[0].shape
    return bgr,*csource[1:]
def cut(sample,r):
    _,b,uv,origin,tf=sample
    k=key(r)
    with np.load(cache/'surface_video_fit'/(k+'.npz'))as f:
        assert np.array_equal(origin,f['origin']) and np.max(abs(tf-f['tf']))<.000002
        c=f['images']
        assert np.array_equal(c[...,8:16],b[...,8:16])
        assert np.array_equal(c[...,21:24],b[...,21:24])
    p=dest()/(k+'.npz')
    with p.with_suffix('.writing').open('xb')as file:
        np.savez(file,crop=np.concatenate([b[...,:8],b[...,16:21],b[...,24:27]],-1),flow=uv)
    p.with_suffix('.writing').replace(p)
def run(n,shard,count,probe):
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    data=selected(n)[shard::count]
    dest().mkdir(exist_ok=True)
    if probe:data=data[:1]
    todo=[r for r in data if not(dest()/(key(r)+'.npz')).is_file()]
    if not todo:print('already complete',n,shard);return
    learner=base_model(),ArmRenderer(),Fields()
    t=time.monotonic()
    with ThreadPoolExecutor(2)as tp:
        seq=tp.submit(feature_inputs,todo[0]);slot=None
        for i,r in enumerate(todo):
            z=seq.result()
            if i+1<len(todo):seq=tp.submit(feature_inputs,todo[i+1])
            x=capture(learner,z)
            if slot is not None:slot.result()
            slot=tp.submit(cut,x,r)
            if i%8==0:print(key(r),i,len(todo),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
        if slot is not None:slot.result()
    print('complete',len(todo),round(time.monotonic()-t,2))
if __name__=='__main__':run(*map(int,sys.argv[1:4]),'--probe'in sys.argv)

