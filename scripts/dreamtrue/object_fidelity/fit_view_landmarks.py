from fit_visible_view import load,sample,objective,root,torch,math,time,copy,F,sys
from view_landmarks import candidates,landmarks,LandmarkReader
def precompute(dataset):
    img,ref,pos,base,arm,gt,start,count,names=dataset
    bank=torch.zeros(arm.shape[0],2,18,device='cuda')
    for i,n in zip(start.tolist(),count.tolist()):
        a=arm[i:i+n]
        bank[i:i+n]=candidates(a[None]).reshape(n,2,18)
    return img,ref,pos,base,torch.cat([arm,bank],-1),gt,start,count,names

def geom_scores(net,outputs,y,base):
    base_loss,stats=objective(outputs,y,base)
    truth=y[...,:3];R=y[...,3:].view(*y.shape[:2],3,3)
    target=landmarks(truth,R)
    uv,logits,proposals=net.aux;net.aux=None
    curr,orient,ref,score=outputs
    # Extra emphasis on non-static views so a constant identity hypothesis is not preferred.
    change=(R-net.identity).norm(dim=(-1,-2))
    weights=.3+(change/.45).clamp(0,1)
    def weighted(v):return (v*weights).sum()/weights.sum().clamp_min(1)
    def dist(q):return (target-q).abs().mean((-2,-1))
    virtual=weighted(dist(uv)+dist(landmarks(curr,orient)))
    err=(proposals-R.unsqueeze(2)).norm(dim=(-1,-2))
    # A soft target allows both wrists and the learned rotation to coincide during static frames.
    scale=torch.softmax(-12*err.detach(),dim=2)
    classify=weighted(-(scale*logits.log_softmax(-1)).sum(-1))
    regress=weighted(err[:,:,-1])
    return .76*base_loss+4.*virtual+.45*classify+.4*regress,stats
def run(tag,count,uses_arm,probe):
    torch.set_num_threads(1);torch.manual_seed(634)
    torch.backends.cudnn.allow_tf32=True
    net=LandmarkReader(uses_arm).cuda()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01,fused=True)
    data=precompute(load(probe))
    def params(m):return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    pa,pb=params(avg),params(net)
    start=time.monotonic()
    for i in range(1,count+1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00055*min(1,(i+15)/150)*(.15+.85*(1+math.cos(math.pi*i/count))*.5)
        batch,y,base=sample(data,10)
        with torch.autocast('cuda',torch.bfloat16):outputs=net(*batch)
        loss,stats=geom_scores(net,outputs,y,base)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(pa,pb,max(.01,2/(1+i)))
        if i in (1,50,count)or i%300==0:
            print('iter',i,'loss',round(loss.item(),4),'median px, angle, dz mm, hit, reference',[round(a,3)for a in stats.tolist()],'sec',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if i==count or (i==count//2 and not probe):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as fp:torch.save(dict(weights=avg.state_dict(),uses_arm=True,kinematic=uses_arm,keys=data[-1]),fp)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--no-axis'not in sys.argv,'--probe'in sys.argv)

