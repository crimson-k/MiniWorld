"""C ablation: estimate pose from the original B RGB stream, without CommandMotion or visual pose iterations.
Retain the arm rendering, learned first-frame prototype search and frozen RGB fusion.
Run per checkpoint, pilot first. Run score_link_checkpoints only after all videos have been sealed.
"""
import os,sys,time,json,threading,shutil
from pathlib import Path
import torch,numpy as np
from rgb_io import D,rows,key,read_video,robot,length,sha
import seal_forecast_photometry as seal
from evaluate_layer_variants import models
from surface_patches import anchor,patches,batchval,reader,root
from causal_view_infer import load_model,estimate
from sample_actor_view import base_model,observe,read_response,ArmRenderer,Fields,byte
from infer_hand_response import predict
from particle_observations import seed_mask
from detect_photo_shape import VisualPrior
from pose_correspondences import center
from common import video_write
from contextlib import contextmanager

@contextmanager
def memory():
    done=threading.Event()
    reading=[]
    def sample():
        while True:
            a=int(next(line.split()[1] for line in open('/proc/meminfo') if line.startswith('MemAvailable:')))//1024
            reading.append((a,shutil.disk_usage('/dev/shm').free//2**20,torch.cuda.mem_get_info()[0]//2**20))
            if done.wait(.2):break
    t=threading.Thread(target=sample,daemon=True)
    t.start()
    try:yield
    finally:
        done.set();t.join()
        print('MiB: min_host, min_shm, min_gpu, max_gpu_reserved',*np.min(reading,axis=0),torch.cuda.max_memory_reserved()//2**20)
        assert np.min(reading,axis=0).min()>3000

def load():
    import command_motion as cm
    def forbidden(*args,**kwargs):raise RuntimeError('CommandMotion not allowed')
    cm.CommandMotion.forward=forbidden
    from pose_correspondences import PoseFit
    from grip_observer import MovementObserver
    PoseFit.forward=MovementObserver.forward=forbidden
    tr=set(map(key,rows('fit')))
    assert len(tr)==432 and set(r['pair'] for r in rows('fit')).isdisjoint(r['pair'] for r in rows('test')+rows('dev'))
    rec=torch.load(root/'visible_7200.pt',map_location='cpu',weights_only=False)
    assert rec['uses_arm']==False and set(rec['keys'])==tr
    return (reader(),load_model('visible_7200'),base_model(),read_response('motorFull_3200')[0],ArmRenderer(),Fields(),VisualPrior('softPhotos'))

@torch.inference_mode()
def direct(r,frames,system,check):
    loc,model,actor,srv,renderer,fields,field=system
    n=len(frames)
    im=batchval(read_video(D/r['video'],[0]))
    raw=batchval(frames)
    arm=batchval(robot(r,range(n)))
    ref,top=anchor(loc,im,arm[:1])
    chunks=[];coords=[]
    for i in torch.arange(n,device='cuda').split(16):
        u,_,_,c=patches(loc,raw[i],raw[(i-1).clamp_min(0)],arm[i],im.expand(len(i),-1,-1,-1),top)
        chunks.append(torch.nn.functional.avg_pool2d(u,2));coords.append(c)
    del arm
    # Same four causal streams as causal_view_infer. Pool per chunk to keep peak bounded.
    x=torch.cat(chunks);orig=torch.cat(coords).float()
    init=torch.nn.functional.avg_pool2d(ref,2)
    def run(data,orig):
        ids=torch.arange(n,device='cuda')
        streams=[ids[j::4]for j in range(4)]
        with torch.autocast('cuda',torch.bfloat16):
            result=[model(data[ix][None],init,orig[ix][None],top.float(),im.new_zeros((1,len(ix),2,13)))for ix in streams]
        order=torch.cat(streams).argsort()
        def join(k):return torch.cat([a[k][0]for a in result])[order]
        return torch.cat((join(0),result[0][2].expand(n,-1),join(1).flatten(1),join(3)[:,None]),1)
    pose=run(x,orig)
    assert torch.isfinite(pose).all()
    if check:
        h=n//2
        def flip(x):return torch.cat([x[:h],x[h:].flip(0)])
        err=(pose[:h]-run(flip(x),flip(orig))[:h]).abs().max().item()
        print('future prefix error',err);assert err<1e-6
    # No access to C pose caches. Downstream crop centres are recomputed from the new poses.
    motors=predict(srv,r,ref,top)[1]
    tf=torch.from_numpy(motors[0].reshape(-1,20,3,4)).cuda()
    info=im,seed_mask(ref,top),pose,tf,batchval(renderer(motors,slice(None))),batchval(fields(motors,slice(None)))
    y,p,uv,q=observe(actor,raw,torch.cat([raw[:1],raw[:-1]]),info,top)
    g=torch.zeros(n,device='cuda',dtype=torch.long)
    packet=y,(p,uv,g,byte(ref),q.float(),pose,top.float(),tf,g[:1],torch.tensor([n],device='cuda'))
    torch.set_float32_matmul_precision("highest")
    code,first,b,_,error=field.match(ref,top,pose[0,3:6])
    tau=(.53-error).clamp(0.,.23)/.23
    calibrated=center(pose,pose[:,3:6]*(1.-tau)+first[None]*tau)
    torch.set_float32_matmul_precision("high")
    return packet,(calibrated,code.reshape(1),b.reshape(1,3,3),error.reshape(1))

def main(step,phase):
    assert step in ('3000','4000') and phase in ('probe','six','paired','full')
    probe=phase=='probe'
    dest=Path(os.environ['direct'])/step
    dest.mkdir(parents=True,exist_ok=True)
    parent=json.loads((root/('final_layers_Bgram_'+step)/'inputs.json').read_text())
    pool=sorted(rows('test'),key=length,reverse=True)
    assert len(pool)==len(parent)==120
    seal.deterministic()
    system=load()
    emit=models('Bgram')
    table=[]
    start=time.monotonic()
    for idx,r in enumerate(pool[:1]if probe else pool):
        if phase=='paired' and r['source_episode_index']!=40:continue
        if phase=='six' and r['source_episode_index'] not in (920040,920090,920140,920190,920240,920290):continue
        target=dest/(key(r)+'.mp4');meta=target.with_suffix('.json')
        old=parent[idx]
        assert old['task']==r['task'] and old['episode']==r['source_episode_index']
        if meta.exists():
            entry=json.loads(meta.read_text());assert entry['sha256']==sha(target) and entry['raw_sha256']==old['raw_sha256']
        else:
            frames,sig=seal.rawB(step,r)
            assert sig['raw']==old['raw_sha256']
            torch.cuda.synchronize();t=time.monotonic()
            packet,trace=direct(r,frames,system,probe)
            torch.cuda.synchronize();pose_seconds=time.monotonic()-t
            video=emit(packet,trace)
            torch.cuda.synchronize();total=time.monotonic()-t
            assert video.shape==frames.shape
            video_write(target,video)
            entry=dict(task=r['task'],episode=r['source_episode_index'],tag='direct_visible_'+step,source=str(target),sha256=sha(target),frames=len(frames),raw_sha256=sig['raw'],pre_fusion_seconds=pose_seconds,compute_seconds=total)
            with meta.open('x')as f:json.dump(entry,f)
            del frames,video,trace,packet
        table.append(entry)
        if phase in ('six','paired') or idx%5==0 or idx==119:print(step,idx+1,key(r),entry['frames'],round(entry['compute_seconds'],3),round(time.monotonic()-start,2))
    if phase=='full':
        assert len(list(dest.glob('*.mp4')))==len(table)==120
        with (dest/'inputs.json').open('x')as f:json.dump(table,f,indent=1)
if __name__=='__main__':
    with memory():main(*sys.argv[1:])

