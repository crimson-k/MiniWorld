"""Measure the actual recording response of a trained image renderer on FIT only.
The original export path is unchanged. The labels are never added to inference packets.
"""
from pair_fit_streams import selected,feature_inputs,capture,ArmRenderer,Fields,base_model,cut,dest as fields
from apply_registered_colour import restore,canvas,pointModel
from moving_prior_inputs import surface,fit_observations
from clip_material_buffer import get
from prepare_surface_labels import root as cache
from particle_observations import addr
from rgb_io import rows,key,length,read_video
from common import video_write
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import sys,torch,time,numpy as np
def directory():return cache/'surface_sensor_B_v1'
def save(r,frame,corner):
    t=directory()/(key(r)+'.npz')
    with TemporaryDirectory(dir=directory())as p:
        v=Path(p)/'reprojected.mp4'
        video_write(v,frame)
        recorded=read_video(v,range(len(frame)))
        assert recorded.shape==frame.shape
    q=np.arange(128)
    idx=(np.arange(len(frame))[:,None,None],corner[:,1,None,None]+q[None,:,None],corner[:,0,None,None]+q[None,None,:])
    with t.with_suffix('.writing').open('xb')as f:np.savez(f,lights=frame[idx],signal=recorded[idx])
    t.with_suffix('.writing').replace(t)
def sources(r):
    native=feature_inputs(r)
    with np.load(cache/'surface_video_fit'/(key(r)+'.npz'))as f:
        ref=f['first'];top=f['top'];pose=f['pose']
    return native,ref,top,pose
@torch.no_grad()
def draw(models,r,inputs):
    sysnet,splat,arm,renderer=models
    images,ref,top,pose=inputs
    b,patch,flow,origin,tf=capture(sysnet,images)
    fields().mkdir(exist_ok=True)
    if not (fields()/(key(r)+'.npz')).exists():cut((b,patch,flow,origin,tf),r)
    n=len(b);u=lambda x:torch.as_tensor(x,device='cuda')
    packet=(u(patch),u(flow),u(np.zeros(n,dtype='int64')),u(ref),u(origin),u(pose),u(top.reshape(1,2)),u(tf),u([0]),u([n]))
    trace=fit_observations((packet,(),[key(r)]))
    rgb=u(b).float()/255.
    for sl in torch.arange(n,device='cuda').split(12):
        x,uv,first,org,_,corner,links=get(packet,sl,(0,))
        field=surface(splat,trace,sl,packet[2][sl],org[:,0],first,corner,False)
        with torch.autocast('cuda',torch.bfloat16):
            unlit=arm(x[:,0],uv,first,org[:,0],links[:,0])[0]
            shade=renderer(x[:,0],unlit,field,uv,first)[0]
        idx=addr(packet[4][sl].long())
        rgb[(sl[:,None,None],*idx[1:])]=shade.permute(0,2,3,1)
    assert torch.isfinite(rgb).all()
    return rgb.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy(),origin
def run(n,index,world,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    data=selected(n)[index::world]
    assert set(map(key,data))<=set(map(key,rows('fit')))
    todo=[r for r in data if not(directory()/(key(r)+'.npz')).exists()]
    directory().mkdir(exist_ok=True)
    if probe:todo=todo[:1]
    if not todo:return
    models=(base_model(),ArmRenderer(),Fields()),pointModel('pointFine_14600'),canvas('litArmatlas_4200'),restore('associagram_3200')
    start=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        job=pool.submit(sources,todo[0]);prev=None
        for j,r in enumerate(todo):
            feed=job.result()
            if j+1<len(todo):job=pool.submit(sources,todo[j+1])
            result=draw(models,r,feed)
            if prev:prev.result()
            prev=pool.submit(save,r,*result)
            if j%12==0:print('fitting',j,key(r),length(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
        if prev:prev.result()
    print('committed',len(todo),round(time.monotonic()-start,2))
if __name__=='__main__':run(*map(int,sys.argv[1:4]),'--probe'in sys.argv)

