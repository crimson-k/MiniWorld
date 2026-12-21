"""Learn a photo-based pivot independent of each training example's future sequence."""
from motion_anchor_vote import *
from prepare_surface_labels import root as cache,train_examples,nframes,D,key
from surface_patches import root
from concurrent.futures import ThreadPoolExecutor
import sys,time,numpy as np,copy,math
def examples(probe):
    group=sorted(train_examples(),key=nframes,reverse=True)
    if probe:group=group[:38]
    def load(r):
        k=key(r)+'.npz'
        with np.load(cache/'patch_fit'/k)as x,np.load(cache/'observation_fit'/k)as z,np.load(D/r['reward'])as y:
            return x['ref'][0],z['first'],(E[:,:3]@y['object_pose'][0,0,:3]+E[:,3]).astype('f')
    with ThreadPoolExecutor(4)as pool:
        f,b,label=[torch.as_tensor(np.stack(a),device='cuda').float()for a in zip(*pool.map(load,group))]
    f=F.avg_pool2d(f.permute(0,3,1,2)/255.,2)
    return f,b,label,[key(r)for r in group]
def draw(dataset,n):
    idx=torch.randint(len(dataset[-1]),(n,),device='cuda')
    f,b,y=[x[idx]for x in dataset[:-1]]
    flip=torch.rand(n,1,device='cuda')>.5
    f=torch.where(flip[:,:,None,None],f.flip(3),f)
    b[:,0]=torch.where(flip[:,0],193.-b[:,0],b[:,0])
    y[:,0]=torch.where(flip[:,0],-y[:,0],y[:,0])
    u=torch.randint(-4,5,(n,2),device='cuda')
    j=torch.arange(64,device='cuda')[None,None]+u[:,:,None]
    f=f.permute(0,2,3,1)[torch.arange(n,device='cuda')[:,None,None],j[:,1,:,None].clamp(0,63),j[:,0,None,:].clamp(0,63)].permute(0,3,1,2)
    b+=2*u.float()
    f[:,:3].mul_(.91+.18*torch.rand(n,3,1,1,device=f.device)).add_(.07*torch.rand(n,1,1,1,device=f.device)-.035)
    f[:,3:]=f[:,3:].pow(.7+.7*torch.rand(n,1,1,1,device=f.device))
    return (f,b),y
def run(tag,steps,batch,probe):
    torch.manual_seed(11924)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    net=AnchorVote().to('cuda',memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    a,b=params(avg),params(net)
    ds=examples(probe)
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.003,fused=True)
    start=time.monotonic()
    for i in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00065*min(1.,(i+8)/80)*(.1+.9*(math.cos(i*math.pi/steps)+1)*.5)
        inputs,y=draw(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            p,v,w=net(*inputs)
        error=(xy(p)-xy(y)).norm(dim=-1)
        h=y@net.column-net.reference
        target=torch.cat([xy(y),h[:,None]],1)
        dense=((v-target[:,:,None,None])*v.new_tensor([1.,1.,440.])[None,:,None,None]).norm(dim=1,keepdim=True)
        loss=(error.log1p()+torch.log1p((p-y).norm(dim=1)*520.)).mean()+.75*((dense.log1p()*w).sum((1,2,3))/w.sum((1,2,3)).clamp_min(1.)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.018,2/(i+2)))
        if i in (1,50,steps)or i%500==0:
            print(i,round(loss.item(),4),'pixels',round(error.median().item(),4),'sec/it',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if i==steps or (i==steps//2 and not probe):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as fp:
                torch.save(dict(weights=avg.state_dict(),keys=ds[-1]),fp)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

