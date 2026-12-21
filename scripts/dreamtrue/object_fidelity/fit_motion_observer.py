"""Regress object motion from two sources: commands and generated images. Never use ground truth as history."""
from fit_visible_view import load,objective,cache,root
from observe_command import ObjectObserver,xy,axes
from command_motion import prev
from causal_view_infer import load_model
from motion_partitions import split
from prepare_surface_labels import train_examples,key
from torch.nn import functional as F
import torch,numpy as np,time,math,sys,copy

@torch.no_grad()
def prepare(probe):
    start=time.monotonic()
    x,f,top,base,arm,y,offset,duration,keys=load(probe)
    split_dict={key(r):split(r)for r in train_examples()}
    cmd=torch.empty(len(x),16,device='cuda')
    vision=torch.empty_like(cmd)
    net=load_model('multi_axes_7200')
    work=cache/('motion_check'if probe else 'motion_fit')
    for j,(v,n,k)in enumerate(zip(offset.tolist(),duration.tolist(),keys)):
        sl=slice(v,v+n)
        with np.load(work/(k+'.npz')) as a:
            assert int(a['fold'])==split_dict[k] and len(a['pose'][::4])==n
            cmd[sl].copy_(torch.from_numpy(a['pose'][::4].copy()))
        with torch.autocast('cuda',torch.bfloat16):
            p,R,r,q=net(x[sl].float()[None],f[j:j+1],top[sl][None],base[j:j+1],arm[sl][None])
        vision[sl]=torch.cat([p[0],r.expand(n,-1),R[0].flatten(1),q[0,:,None]],1)
    print('prepared',len(x),'frames',round(time.monotonic()-start,2),flush=True)
    return x,top,arm,cmd,vision,y,offset,duration,keys
def perturb(t,amp):
    b,s=t.shape[:2]
    variable=lambda w:torch.randn(b,1,w,device=t.device)+.38*torch.randn(b,s,w,device=t.device)
    scale=torch.rand(b,1,1,device=t.device).square()*amp
    noise=variable(3)*t.new_tensor([.005,.005,.011])*scale
    deviation=axes(variable(6)*scale*.11+t.new_tensor([1.,0.,0.,0.,1.,0.]))
    t[...,:3]+=noise
    t[...,6:15]=(deviation@t[...,6:15].view(b,s,3,3)).flatten(2)
    t[...,-1:]=(t[...,-1:]+variable(1)*1.7).clamp(-4,4)
    return t
def batch(data,n,steps=20):
    x,top,arm,cmd,cam,y,offset,duration,_=data
    ix=torch.randint(len(duration),(n,),device='cuda')
    start=((duration[ix]-steps+1)*torch.rand(n,device='cuda')).long()+offset[ix]
    indices=start[:,None]+torch.arange(steps,device='cuda')
    return (x[indices].float(),top[indices],arm[indices],perturb(cmd[indices],.55),perturb(cam[indices],1.6)),y[indices],y[offset[ix],:3]
def error(net,pred,y,ref):
    base,stat=objective(pred,y,ref)
    p,rot,_,q=pred
    true=y[...,:3];turn=y[...,3:].view(*y.shape[:2],3,3)
    logits,a,A,b,B=net.aux
    net.aux=None
    def cost(x,r):
        return torch.stack([.42*(xy(x)-xy(true)).norm(dim=-1),105.*(x[...,2]-true[...,2]).abs(),5.*(r-turn).norm(dim=(-1,-2))],-1)
    w=(cost(a,A)-cost(b,B)).sigmoid()
    choose=F.binary_cross_entropy_with_logits(logits,w)
    d=p-true;v=rot-turn
    smooth=torch.log1p(500*(d-prev(d,1)).norm(dim=-1)+16*(v-prev(v,1)).norm(dim=(-1,-2))).mean()
    return base+.32*choose+.35*smooth,stat
def run(tag,count,uses_arm,probe):
    torch.set_num_threads(1);torch.manual_seed(634)
    torch.backends.cudnn.allow_tf32=True
    net=ObjectObserver(uses_arm).cuda()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01,fused=True)
    data=prepare(probe)
    def params(m):return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    pa,pb=params(avg),params(net)
    start=time.monotonic()
    for i in range(1,count+1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00055*min(1,(i+15)/150)*(.15+.85*(1+math.cos(math.pi*i/count))*.5)
        inp,y,base=batch(data,10)
        with torch.autocast('cuda',torch.bfloat16):outputs=net(*inp)
        loss,stats=error(net,outputs,y,base)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(pa,pb,max(.01,2/(1+i)))
        if i in (1,50,count)or i%300==0:
            print('iter',i,'loss',round(loss.item(),4),'median px, angle, dz mm, hit, reference',[round(a,3)for a in stats.tolist()],'sec',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if i==count or (i==count//2 and not probe):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as fp:torch.save(dict(weights=avg.state_dict(),align=uses_arm,keys=data[-1]),fp)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--visual-only'not in sys.argv,'--probe'in sys.argv)

