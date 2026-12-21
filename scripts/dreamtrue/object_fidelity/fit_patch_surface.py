"""Independent DINO-v1 teacher, masked by training-only foreground. No evaluation encoder is loaded.
Q/K supervision ties the newest image patches to historical *observations* containing similar material.
The decoded images are trained against their individual GT targets. No temporal freezing objective.
"""
from pathlib import Path
import os,sys,json,time,math,copy
import torch
import numpy as np
from torch.nn import functional as F
from fit_motion import sample,pack,yuv,ShortMemory,loss,diff_loss,grow,roughness,p
from patch_surface_bank import PatchSurfaceBank,smooth
from rgb_io import sha

def teacher():
    path=Path(os.environ['WA'])/'video_quality/models_downloaded/subject_consistency'
    sys.path.insert(0,str(path/'facebookresearch_dino_main'))
    from vision_transformer import vit_base
    net=vit_base(patch_size=16)
    net.load_state_dict(torch.load(path/'dino_vitbase16_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
    return net.eval().requires_grad_(False).cuda()
def material_features(net,x):
    # Keep native 240x320 resolution, ViT-B/16 patch data only, never CLS.
    color=x[:,[2,1,0]]
    mean=color.new_tensor([.485,.456,.406])[None,:,None,None]
    std=color.new_tensor([.229,.224,.225])[None,:,None,None]
    h=net.prepare_tokens((color-mean)/std)
    desc=[]
    for i,b in enumerate(net.blocks):
        h=b(h)
        if i in (4,8,11):
            desc.append(F.normalize(net.norm(h)[:,1:].float(),dim=-1))
    return torch.stack(desc,1)

def supervised(y,gt,m,fk,refs,net,aux,ak,dk,base):
    # Reference loss knows the GT tile content during training, but the value path only sees generated colors.
    with torch.no_grad():
        z=material_features(net,torch.cat([gt,refs.flatten(0,1)],0))
        truth=z[:len(y)]
        older=z[len(y):,-1].reshape(len(y),4,300,-1)
        anchor=truth[:,-1]@older[:,0].transpose(-2,-1)
        dynamic=truth[:,-1]@older[:,1:].flatten(1,2).transpose(-2,-1)
        w=F.avg_pool2d(.12+2.*m+.28*(fk[:,3:4]>0),16).flatten(1)
    den=w.sum().clamp_min(1)
    def affinity(q,t):
        target=(t.float()*10.).softmax(-1)
        pred=(q.float()*10.).log_softmax(-1)
        return (F.kl_div(pred,target,reduction='none').sum(-1)*w).sum()/den
    address=affinity(ak,anchor)+affinity(dk,dynamic)
    current=yuv(y.clamp(0,1))
    z=material_features(net,current)
    surface=((1.-(z*truth).sum(-1))*w[:,None,:]).sum()/(3.*den)
    quality=((base-gt).abs().mean(1,True)*9.).clamp(0,1)
    select=F.binary_cross_entropy_with_logits(aux[:,0],(1-F.avg_pool2d(quality,16)).flatten(1))
    d=(current-gt).square()
    log=torch.log((d*(1+grow(m,7))).mean((1,2,3))+.00003).mean()
    local=diff_loss(current,gt,grow(m,7)+.05)
    detail=F.avg_pool2d(roughness(current).abs(),5,1,2)-F.avg_pool2d(roughness(gt).abs(),5,1,2)
    mask=grow(m,7)+.12
    restore=(detail.abs()*mask).sum()/mask.sum()
    err=.31*log+4.2*local+3.0*restore+2.8*surface+.035*address+.026*select
    return err,torch.stack([log,local,restore,surface,address,select])
def setup():
    old=p/'motion_short_s4.pt'
    fixed=ShortMemory('short')
    fixed.load_state_dict(torch.load(old,map_location='cpu',weights_only=True)['net'])
    return fixed.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
def run():
    mode=sys.argv[1]
    assert mode in ('probe','run')
    probe=mode=='probe'
    torch.manual_seed(818)
    torch.set_num_threads(1)
    nsteps=1152
    batch=12
    start=time.monotonic()
    fixed=setup()
    fixedteacher=teacher()
    model=PatchSurfaceBank().cuda().to(memory_format=torch.channels_last)
    shadow=copy.deepcopy(model).requires_grad_(False).eval()
    ds=pack('fit','4000',probe)
    optim=torch.optim.AdamW(model.parameters(),lr=.00024,weight_decay=.0015,fused=True)
    def trainables(m):
        return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float32]
    a,b=trainables(model),trainables(shadow)
    stat=dict(seed=818,train=ds[-1],teacher='DINO v1 ViT-B/16 patch layers 5 9 12',source='C 4000',batch=batch,
              base=sha(p/'motion_short_s4.pt'),weights='unchanged',steps=nsteps,history=[-1,-4,-16],record=[])
    output=p/('material_patch_distill'+('_probe'if probe else '')+'.pt')
    assert not output.exists()
    elapsed=lambda:round(time.monotonic()-start,2)
    print('ready',len(ds[2]),elapsed(),flush=True)
    record=[]
    for i in range(1,(6 if probe else nsteps)+1):
        select=ds[2][torch.randint(len(ds[2]),(batch,),device='cuda')]
        (x,first,fk,past),gt,m,_=sample(ds,select,False)
        assert (select>ds[1][select]).all()
        lr=min(1.,i/40.)*(.10+.90*(1+math.cos(i*math.pi/nsteps))*.5)
        optim.param_groups[0]['lr']=.00028*lr
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            with torch.no_grad():
                base,seg,_=fixed(x,first,fk,past)
            y,aux,ak,dk=model(x,first,fk,past,base,seg)
            refs=torch.cat([first[:,None],past],1)
            err,row=supervised(y,gt,m,fk,refs,fixedteacher,aux,ak,dk,base)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(b,a,max(.013,2./(i+2)))
        record.append(row.detach())
        if i%96==0 or i in (1,6):
            line=dict(step=i,elapsed=elapsed(),terms=torch.stack(record).mean(0).tolist(),
                allocated=torch.cuda.max_memory_reserved()//(1024**2))
            print(line,flush=True)
            stat['record'].append(line);record=[]
    torch.save(dict(net=shadow.state_dict(),step=i),output)
    stat['model']=sha(output);stat['actual_steps']=i;stat['elapsed']=elapsed()
    output.with_suffix('.json').write_text(json.dumps(stat,indent=2))
if __name__=='__main__':run()
