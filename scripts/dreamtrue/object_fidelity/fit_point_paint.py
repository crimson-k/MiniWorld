"""Fit deferred radiance from training RGB foreground pixels and projection targets.
GT view is used to rasterize the target surface at fitting time only. No per-clip
test parameter or simulation model is ever loaded by a deployment forward call.
"""
from neural_point_paint import *
from fit_moving_radiance import obs,root
import sys,time,copy
def burn(z):
    return (z.square()+.00005).sqrt()
def stage_loss(net,ds,batch,seed=None):
    imgs,pose,labels,probs,_=ds
    k=torch.multinomial(probs,batch,replacement=True) if seed is None else seed
    y=imgs[k].permute(0,3,1,2).float()/255.
    P=pose[k]
    q=labels[k]
    draw,alpha,_=net(q,P[:,:3],P[:,3:12].unflatten(-1,(3,3)),P[:,12:])
    gt,vis,amodal=y.split([3,1,1],1)
    w=vis*(alpha>.33)
    def mean(v,m):
        return ((v.mean(1,keepdim=True)*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(35.)).mean()
    edges=F.avg_pool2d(vis,3,1,1)
    core=w*(edges>.98)
    delta=draw-gt
    normal=mean(burn(delta),w)
    detail=mean(burn(delta-F.avg_pool2d(delta,3,1,1)),core)
    sharp=mean(burn((draw-F.avg_pool2d(draw,3,1,1)).abs()-(gt-F.avg_pool2d(gt,3,1,1)).abs()),core)
    bias=mean(delta.square(),w)
    return normal+1.3*detail+.4*sharp+1.6*bias,[normal,detail,bias.sqrt(),sharp]
@torch.no_grad()
def estimate(net,ds):
    # A fixed diagnostic minibatch drawn only from the FIT split.
    fixed=torch.linspace(0,len(ds[0])-1,96,device='cuda').round().long()
    z=[torch.stack(stage_loss(net,ds,0,chunk)[1])for chunk in fixed.split(8)]
    return torch.stack(z).mean(0)
def train(tag,mode,n,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(5209);torch.set_float32_matmul_precision('highest')
    ds,grid=obs(probe)
    key='pointFine_14600';p=fixed(key)
    assert p.illum
    net=DeferredSurface(p,mode).cuda().to(memory_format=torch.channels_last) if mode!='plane'else DeferredSurface(p,mode).cuda()
    weights=[v for k,v in net.named_parameters()if v.requires_grad and k!='palette']
    opt=torch.optim.AdamW([dict(params=weights,lr=.00055),dict(params=[net.palette],lr=.016)],weight_decay=.0002,fused=True)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    mult=lambda v:[w for k,w in v.named_parameters()if not k.startswith('painter.')]+[w for k,w in v.named_buffers()if k.endswith(('running_mean','running_var'))]
    left,right=mult(ema),mult(net)
    print('before',estimate(p,ds).tolist())
    t=time.monotonic()
    for j in range(1,n+1):
        decay=min((j+5)/110,1.)*(.53+.47*math.cos(math.pi*j/n))
        for g,lr in zip(opt.param_groups,[.00065,.022]):g['lr']=lr*decay
        opt.zero_grad(set_to_none=True)
        loss,y=stage_loss(net,ds,batch)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.02,2./(j+2.)))
        if j in (1,10,n)or j%500==0:
            print('fit',j,[round(float(q.detach()),6)for q in y],round((time.monotonic()-t)/j,5),torch.cuda.max_memory_reserved()//1048576)
        if j in (n//2,n) and (not probe or j==n):
            print('after',estimate(ema,ds).tolist())
            with (root/(tag+'_'+str(j)+'.pt')).open('xb')as out:
                torch.save(dict(pretrained=key,kind=mode,keys=ds[-1],step=j,model={k:v for k,v in ema.state_dict().items()if not k.startswith('painter.')}),out)
if __name__=='__main__':train(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:5]),'--probe'in sys.argv)
