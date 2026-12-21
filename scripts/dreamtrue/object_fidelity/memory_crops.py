"""Online input to 2D memory. No future-frame teacher information or object metadata."""
from pathlib import Path
from rgb_io import rows,length,key,inputs,robot,read_video,pred,sha,O,X,D
from surface_reader import SurfaceReader
import torch,numpy as np,json,time,sys,os
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

home=Path(os.environ["mem"])
cache=Path(os.environ["mc"])
SIDE=128

def read_net():
    d=torch.load(home/'silhouette.pt',weights_only=True,map_location='cpu')
    return load_silhouette(d)
def load_silhouette(d):
    z=SurfaceReader().cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    z.load_state_dict(d['net'])
    return z

def box(prob,side=SIDE):
    # Center using the model's own estimate of the entire object. Do not extrapolate outside frame.
    weight=prob[:,1].float().pow(2)
    x=weight.sum(1)
    y=weight.sum(2)
    px=(x*torch.arange(x.shape[1],device=x.device)).sum(1)/x.sum(1).clamp_min(1)
    py=(y*torch.arange(y.shape[1],device=y.device)).sum(1)/y.sum(1).clamp_min(1)
    left=(px-side/2).round().clamp(0,320-side)
    top=(py-side/2).round().clamp(0,240-side)
    return torch.stack([left,top],-1).long()

def indices(boxes,side=SIDE):
    d=torch.arange(side,device=boxes.device)
    row=boxes[:,1,None,None]+d[None,:,None]
    col=boxes[:,0,None,None]+d[None,None,:]
    return (torch.arange(len(boxes),device=boxes.device)[:,None,None],row,col)

def infer(reader,first,frames,arms):
    # Image time is a batch dimension for compute only. BatchNorm uses frozen running statistics.
    visible=[]
    for a,k in zip(frames.split(24),arms.split(24)):
        with torch.autocast('cuda',torch.bfloat16):
            logits=reader(a,first.expand(len(a),-1,-1,-1),k)
        visible.append(logits.sigmoid())
    masks=torch.cat(visible)
    rect=box(masks)
    arm=arms[:,3:4]
    crop=torch.cat([frames,masks,arm],1).permute(0,2,3,1)[indices(rect)]
    return rect,crop.contiguous()

def source(part,step,kind):
    if part in ('dev','fit'):
        return X/('train_C'+step) if kind=='C' else home/('train_'+kind+step)
    if part=='test':
        return O/(step+'step')/kind/'inference' if kind in ('B','C') else home/('test_'+kind+step)
    raise ValueError(part)

def load(r,src,stride):
    ids=range(0,length(r),stride)
    first=read_video(D/r['video'],[0])
    g=read_video(pred(src,r),ids)
    arm=robot(r,ids)
    return (first,g,arm)
def detect(reader,arr):
    first,g,arms=[torch.from_numpy(v).cuda().permute(0,3,1,2).float()/255. for v in arr]
    both=torch.cat([first,g],0)
    k=torch.cat([arms[:1],arms],0)
    rect,patch=infer(reader,first,both,k)
    return rect,patch

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    part,step,kind,stride,rank,world,mode=sys.argv[1:]
    stride=int(stride)
    src=source(part,step,kind)
    reader=read_net()
    h=sha(home/'silhouette.pt')
    items=sorted([r for r in rows(part) if pred(src,r).is_file()],key=length,reverse=True)
    if part=='fit':assert len(items)==(432 if step=='4000' else 96)
    else:assert len(items)==(48 if part=='dev' else 120)
    folder=cache/(part+'_'+kind+step+'_s'+str(stride))
    folder.mkdir(exist_ok=True)
    dst=lambda r:folder/(key(r)+'.npz')
    items=items[int(rank)::int(world)]
    if mode=='probe':items=items[:1]
    print('clips',len(items),folder,h)
    for r in items:
        if dst(r).exists():
            with np.load(dst(r))as v:assert str(v['reader'])==h
    items=[r for r in items if not dst(r).exists()]
    later=None
    t=time.time()
    with ThreadPoolExecutor(1)as pool:
        for i,r in enumerate(items):
            a=load(r,src,stride) if later is None else later.result()
            if i+1<len(items):later=pool.submit(load,items[i+1],src,stride)
            rect,p=detect(reader,a)
            if mode=='probe':
                early=tuple(v[:47]for v in a)
                rb,cut=detect(reader,early)
                err=(p[:len(cut)]-cut).abs().max().item()
                print('prefix error',err)
                assert err<=.004 and (rect[:len(cut)]==rb).all()
            tmp=dst(r).with_suffix('.writing.npz')
            np.savez(tmp,crop=p.mul(255.).round_().byte().cpu().numpy(),rect=rect.short().cpu().numpy(),reader=h)
            tmp.replace(dst(r))
            if i%25==0:print(i+1,len(p),round(time.time()-t,1))
    print('peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
