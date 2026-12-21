"""Freeze online pixel references. Targets and scores are read by separate scripts."""
from memory_crops import home,cache,rows,key,length,pred,sha,source
from recall import *
from pathlib import Path as P
import sys,os,time,json,numpy as np

@torch.inference_mode()
def bank_step(x,ix,B):
    ref=x[B[ix]]
    curr=x[ix+1]
    flat=ref.flatten(0,1)
    pairs=curr[:,None].expand(-1,ref.shape[1],-1,-1,-1).flatten(0,1)
    y=warp_pairs(pairs,flat)
    return y.unflatten(0,(len(ix),ref.shape[1]))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    part,step,kind,stride,rank,world,mode=sys.argv[1:]
    stride=int(stride)
    name=part+'_'+kind+step+'_s'+str(stride)
    src=cache/name
    folder=cache/(name+'_aligned')
    folder.mkdir(exist_ok=True)
    data=sorted([r for r in rows(part) if (src/(key(r)+'.npz')).is_file()],key=length,reverse=True)
    assert len(data)==({'fit':(432 if step=='4000' else 96),'dev':48,'test':120}[part]),(len(data),src)
    data=data[int(rank)::int(world)]
    if mode=='probe': data=data[:1]
    t=time.time()
    batch=24
    for j,r in enumerate(data):
        dest=folder/(key(r)+'.npz')
        if dest.is_file():continue
        with np.load(src/(key(r)+'.npz'))as v:
            x=torch.as_tensor(v['crop'],device='cuda').permute(0,3,1,2).float()/255
        B=select_bank(x,stride)
        assert (B<=torch.arange(len(B),device='cuda')[:,None]).all()
        if mode=='probe':
            early=x[:49]
            b=select_bank(early,stride)
            assert torch.equal(B[:len(b)],b)
            a=bank_step(x,torch.arange(24,device=x.device),B)
            alt=bank_step(early,torch.arange(24,device=x.device),b)
            print('prefix match',float((a-alt).abs().max()))
            assert (a-alt).abs().max()<=1e-6
        packed=[]
        for ix in torch.arange(len(B),device='cuda').split(batch):
            y=bank_step(x,ix,B)
            assert torch.isfinite(y).all()
            packed.append(y.mul(255.).round_().byte().cpu().numpy())
        tmp=dest.with_suffix('.writing.npz')
        np.savez(tmp,bank=B.cpu().short().numpy(),pairs=np.concatenate(packed,0))
        tmp.replace(dest)
        if j%18==0:print(j+1,len(data),len(B),round(time.time()-t,1))
    print('peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
