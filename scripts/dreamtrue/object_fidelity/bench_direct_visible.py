"""Time the original C path before encoding. Compare same fixed six with the direct path on one device."""
import time,json,sys,os
from eval_direct_visible import memory,models,seal,rows,length,key,torch,Path,direct,load
from command_motion import CommandMotion
from pose_correspondences import PoseFit
from grip_observer import MovementObserver
def run(phase):
    seal.deterministic()
    ref=(seal.base_model(),seal.suite()),seal.objects()
    display=models('Bgram')
    cls=[CommandMotion,PoseFit,MovementObserver]
    save=[k.forward for k in cls]
    new=load()
    blocked=[k.forward for k in cls]
    pool=sorted(rows('test'),key=length,reverse=True)
    items=[r for r in pool if r['source_episode_index']in (920040,920090,920140,920190,920240,920290)]
    if phase=='probe':items=pool[:1]
    result=[]
    for j,r in enumerate(items):
        frames,_=seal.rawB('4000',r)
        entry=dict(episode=r['source_episode_index'],frames=len(frames))
        for approach in (['current','direct']if j%2==0 else ['direct','current']):
            current=approach=='current'
            for k,fn in zip(cls,save if current else blocked):k.forward=fn
            torch.cuda.synchronize();start=time.monotonic()
            if current:
                packet=seal.capture(ref[0],r,frames)
                trace=seal.forecast(r,packet,ref[1])
            else: packet,trace=direct(r,frames,new,False)
            v=display(packet,trace)
            torch.cuda.synchronize()
            entry[approach]=time.monotonic()-start
            del packet,trace,v
            print(key(r),approach,entry[approach],flush=True)
        result.append(entry)
    with (Path(os.environ['direct'])/('timing_'+phase+'.json')).open('x')as f:json.dump(result,f)
with memory():run(sys.argv[1])
