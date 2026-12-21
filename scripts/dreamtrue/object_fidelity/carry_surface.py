"""Cache predicted details on training episodes only. No labels are read or used to place a crop."""
import os,sys,time,json
from pathlib import Path as P
import numpy as np,torch
from fine_memory import FineMemory
from memory_crops import read_net,indices
from read_motion import read,tensor,load_model
from rgb_io import key,rows,length,sha,D,robot,read_video
from fit_motion import native
from recall import warp_pairs,select_bank
from copy_detail import known

p=P(os.environ['mem'])
store=P(os.environ['mc'])/'subject_parts_v1'

def edge_reader():
    edge=FineMemory().to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    edge.load_state_dict(torch.load(p/'reproject_edge.pt',map_location='cpu',weights_only=True)['net'])
    return edge

def patches(first,cur,arm,mr,detector,edge,stride=1,initial=1):
    crop,rect=known(first,cur,arm,detector)
    bank=select_bank(crop,1)
    assert (bank<=torch.arange(len(bank),device=bank.device)[:,None]).all()
    for ix in torch.arange(initial,len(cur),stride,device=cur.device).split(16):
        n=len(ix)
        q=torch.cat((ix,ix[-1:].expand(16-n)))
        x=crop[q+1]
        boxes=rect[q+1]
        rel=crop[bank[q]]
        raw=x[:,None].expand_as(rel).flatten(0,1)
        refs=warp_pairs(raw,rel.flatten(0,1)).unflatten(0,(len(q),4))
        with torch.autocast('cuda',torch.bfloat16):anchor=edge(x,refs,'all')[0]
        _,r,c=indices(boxes)
        m=mr.permute(0,2,3,1)[q[:,None,None],r,c].permute(0,3,1,2)
        signals=torch.cat([x,m,anchor,refs.flatten(1,2)],1)
        assert signals.shape[1]==32
        yield ix,q,boxes,signals

def datasets():
    out=[]
    for part,s in [('fit','4000'),('dev','4000'),('dev','3000')]:
        a=native(part,s)
        seq=[(part,s,a,r)for r in rows(part)if(a/(key(r)+'.npz')).is_file()]
        assert len(seq)==(96 if part=='fit' else 48)
        out.extend(seq)
    return sorted(out,key=lambda y:length(y[3]),reverse=True)

def pathof(part,s,r):
    return store/(part+s+'_'+key(r)+'.npz')

@torch.inference_mode()
def main():
    mode,rank,world=sys.argv[1:4]
    torch.set_num_threads(1)
    store.mkdir(exist_ok=True)
    net,info=load_model('short_s4')
    det=read_net()
    edge=edge_reader()
    clips=datasets()[int(rank)::int(world)]
    if mode=='probe':clips=clips[:1]
    st=time.monotonic()
    for j,(part,s,a,r) in enumerate(clips):
        assert r['split']=='train'
        file=pathof(part,s,r)
        if file.exists():
            with np.load(file)as f:assert f['signal'].shape==((length(r)+3)//4,32,128,128)
            continue
        with np.load(a/(key(r)+'.npz'),allow_pickle=False)as h:cur=tensor(h['bgr'])
        arm=tensor(robot(r,range(len(cur))))
        first=tensor(read_video(D/r['video'],[0]))
        mr=read(net,cur,first,arm,['all'],info['offsets'])['all']
        gathered=[];rect=[]
        for ix,q,boxes,signals in patches(first,cur,arm,mr,det,edge,4,0):
            gathered.append(signals[:len(ix)].clamp(0,1).mul(255.).round_().byte())
            rect.append(boxes[:len(ix)])
        out=torch.cat(gathered).cpu().numpy()
        pos=torch.cat(rect).cpu().numpy()
        assert len(out)==(length(r)+3)//4
        with file.with_suffix('.writing').open('wb')as f:
            np.savez(f,signal=out,rect=pos,source=info['weights'])
        file.with_suffix('.writing').replace(file)
        if j%8==0:print(j+1,len(clips),round(time.monotonic()-st,2),file.name,flush=True)
    print('seconds',round(time.monotonic()-st,1),'peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
