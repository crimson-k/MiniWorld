"""Only the paired training episodes are used for optimization. First and generated history are the only references."""
from train_rgb import pack,loss,roughness,grow,diff_loss,gray
from patch_memory import CausalTexture
from rgb_io import R,X,rows,key
from pathlib import Path as P
import numpy as np, json, math, os,sys,time,torch
from copy import deepcopy
from torch.nn import functional as F
dest=P(os.environ['mem'])
def get(ds,ix):
    frames,f,lab,_=ds
    cur,robot,gt,m=frames[ix].permute(0,3,1,2).float().div_(255).split((3,4,3,1),dim=1)
    who=lab[ix]
    first=f[who].permute(0,3,1,2).float()/255.
    start=torch.searchsorted(lab,who.contiguous())
    previous=torch.maximum(ix[:,None]-ix.new_tensor([1,4,10])[None],start[:,None])
    idx=torch.cat((ix[:,None],start[:,None],previous),1)
    hist=frames[previous,:,:,:3].permute(0,1,4,2,3).float()/255.
    target=frames[idx,:,:,10].float()/255.
    target=F.avg_pool2d(target,8)[:,:,None]
    return (cur,first,robot,hist),gt,m,target

@torch.inference_mode()
def validate(model,data,n,ablate=None):
    def psnr(x,y,w=None):
        d=(x-y).square().mean(1,keepdim=True)
        if w is None:return -10*d.mean((1,2,3)).clamp_min(1e-10).log10()
        n=w.sum((1,2,3))
        return -10*torch.where(n>120,(d*w).sum((1,2,3))/n,torch.nan).clamp_min(1e-10).log10()
    allv=[]
    for ix in torch.arange(0,len(data[0]),n,device='cuda').split(16):
        args,gt,m,_=get(data,ix)
        with torch.autocast('cuda',torch.bfloat16):p=model(*args,ablate)[0].clamp(0,1)
        region=grow(m,9)
        mean=lambda z:(z*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
        x,y=map(roughness,(p,gt))
        allv.append(torch.stack([psnr(p,gt),psnr(p,gt,region),mean(x.abs()),mean(y.abs()),mean((x-y).abs())],1))
    return torch.cat(allv).nanmean(0).cpu().numpy()

def main():
    torch.set_num_threads(2)
    torch.manual_seed(240)
    dry=sys.argv[1]=='probe'
    steps=int(sys.argv[2])
    model=CausalTexture().to(device='cuda',memory_format=torch.channels_last)
    weights=torch.load(R/'restorer.pt',map_location='cpu',weights_only=True)['net']
    miss,extra=model.load_state_dict(weights,strict=False)
    assert not extra and all(s.startswith(('memory.','tone.','adjust.')) for s in miss)
    ema=deepcopy(model).requires_grad_(False).eval()
    fast=[p for name,p in model.named_parameters() if name not in weights]
    slow=[p for name,p in model.named_parameters() if name in weights]
    opt=torch.optim.AdamW([{'params':fast,'lr':.0003},{'params':slow,'lr':.000055}],weight_decay=.002,fused=True)
    state=lambda m:list(m.parameters())+[x for x in m.buffers() if x.dtype==torch.float]
    u,v=state(model),state(ema)
    a,b=pack('fit',4000,432,dry),pack('fit',3000,96,dry)
    dev=[pack('dev',s,48,dry)for s in [3000,4000]]
    assert not(set(a[-1]+b[-1])&set(dev[-1][-1]))
    if not dry:
        assert set(a[-1])==set(map(key,rows('fit')))
        assert set(dev[-1][-1])==set(map(key,rows('dev')))
    best=-100
    t=time.time()
    hist=[]
    for i in range(1,(4 if dry else steps)+1):
        d=b if i%4==0 else a
        lr=min(1,i/120)*(.12+.88*(1+math.cos(i/steps*math.pi))/2)
        opt.param_groups[0]['lr']=lr*.00032
        opt.param_groups[1]['lr']=lr*.00007
        ix=torch.randint(0,len(d[0]),(16,),device='cuda')
        args,gt,m,vt=get(d,ix)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            rec,seg,use=model(*args)
            basic=loss(rec,seg,gt,m,args[2][:,3:4])
            aux=F.binary_cross_entropy_with_logits(use,vt,pos_weight=use.new_tensor(12.))
            edge=diff_loss(rec,gt,m+.08)
            val=basic+.11*aux+2.0*edge
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.4,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(v,u,max(.008,2/(i+2)))
        if i==150 or i%600==0 or i==steps or dry and i==4:
            z=np.stack([validate(ema,d,4) for d in dev])
            q=z[:,0]+.8*z[:,1]-3*np.abs(z[:,2]/z[:,3]-1)-55*z[:,4]
            score=float(q.mean()+.25*q.min())
            print(i,round(val.item(),5),np.round(z,5).tolist(),round(time.time()-t,2))
            if score>best:
                best=score
                tmp=dest/'texture.writing'
                torch.save(dict(net=ema.state_dict(),step=i,history=[1,4,10],version='causal_rgb_attention_v1',score=score),tmp)
                tmp.replace(dest/('probe_texture.pt' if dry else 'texture.pt'))
            hist.append(dict(step=i,validation=z.tolist(),selection=score,loss=val.item()))
            if not dry:
                (dest/'patch_training.json').write_text(json.dumps(dict(fit=a[-1],dev=dev[0][-1],log=hist),indent=2))
    print('done',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
