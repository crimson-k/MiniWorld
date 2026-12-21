"""Supervised retrieval representation. No trajectory IDs enter a network."""
from texture_retrieval import *
from fit_texel_canonical import get_inputs,loadset,root,mean
import math,time,sys,copy
def sample(sim,idx):
    return flatten(sim).gather(1,idx[:,:,None].expand(-1,-1,sim.shape[1]))
def distances(a,b):
    return (a.square().sum(-1,True)+b.square().sum(-1)[:,None]-2.*(a@b.transpose(1,2))).clamp_min(0.)
def criterion(net,inp,targets):
    x,uv,origin,pose,first,top=inp
    gt,mask,_=targets
    key,query,a,b=net(x,uv,first,gt)
    vis=mask[:,:1]
    zone=F.max_pool2d(vis,5,1,2)
    w=.01+vis+.18*zone
    w4=F.avg_pool2d(w,4)
    def reg(q):
        y,d=q
        return mean(norm(y-gt),w)+1.7*mean(norm(d-sharp(gt)),w)
    learned=reg(a)
    read=reg(b)
    angle=mean(1.-(key.detach()*query).sum(1,True),w4)
    # Soft contrastive correspondence targets admit nearly identical high-frequency motifs.
    with torch.autocast('cuda',enabled=False):
        i=torch.multinomial(w4.flatten(1),128,True)
        desc=cat(patch(gt-.5),patch(sharp(gt))*5.,patch(smooth(gt,7)-.5))
        part=sample(desc,i)
        d=distances(part,part)/float(part.shape[-1])
        proba=(-d/.008).softmax(-1)
        genuine=sample(key,i)
        q=sample(query,i)
        matrix=lambda a,b:torch.bmm(a,b.transpose(1,2))
        divergence=lambda grid:((proba*(proba.clamp_min(1.e-8).log()-grid.log_softmax(-1))).sum(-1)).mean()
        exact=divergence(matrix(genuine,genuine)*19.)
        pred=divergence(matrix(q,genuine.detach())*16.)
    loss=18.*learned+6.*read+.51*angle+.067*exact+.063*pred
    return loss,[learned,read,angle,exact,pred]
def run(tag,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(5274);torch.set_float32_matmul_precision('highest')
    net=TextureKey().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.00042,weight_decay=.0002,fused=True)
    ds=loadset(probe)
    t=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00049*min((i+3)/130.,1.)*(.605+.395*math.cos(math.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        data,target=get_inputs(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,items=criterion(net,data,target)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.014,2./(i+2.)))
        if i%500==0 or i in (1,10,steps):
            print(i,round(float(loss.detach()),4),[round(float(v.detach()),5)for v in items],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
    with (root/(tag+'.pt')).open('xb')as f:torch.save(dict(model=ema.state_dict(),keys=ds[-1],step=steps),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

