"""Empirical output camera transfer measured on generated training videos.
The probe is never used in the exporter or the evaluator. Its only purpose
is predicting the chroma resampling and recording blur in a training loss.
"""
from net import torch,nn,F,conv,stage
from clip_material_buffer import load,get,root
import time,sys,copy,math
def cat(*x):return torch.cat(x,1)
def smooth(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def high(x):
    return cat((x-smooth(x,3))*4.,(x-smooth(x,7))*2.)
def measure(x,y):
    return ((x-y).square()+1.e-6).sqrt()
def chroma(x,origin):
    # Locations of the 4:2:0 samples relative to an integer-centered crop.
    b,_,h,w=x.shape
    X=torch.arange(w,device=x.device);Y=torch.arange(h,device=x.device)
    xx=X[None,:]+origin[:,0:1].long()
    yy=Y[None,:]+origin[:,1:2].long()
    regs=lambda X:torch.stack([((X%k).float()+.5)/k-.5 for k in [2,4,8,16]],1)
    phase=cat(regs(xx)[:,:,None,:].expand(-1,-1,h,-1),regs(yy)[:,:,:,None].expand(-1,-1,-1,w))
    p=torch.arange(b,device=x.device)[:,None,None]
    sx=(X[None,:]+1-2*(xx%2)).clamp(0,w-1)
    sy=(Y[None,:]+1-2*(yy%2)).clamp(0,h-1)
    v=x.permute(0,2,3,1)
    a=v[p,sy[:,:,None],X[None,None,:]]+v[p,Y[None,:,None],sx[:,None,:]]+v[p,sy[:,:,None],sx[:,None,:]]
    d=(a.permute(0,3,1,2)-3*x)*.25
    return x+d-(d*x.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,keepdim=True),phase
def at_origin(x,m,a,b):
    h=x.shape[-1]
    offset=torch.arange(h,device=x.device)
    y=torch.stack(torch.broadcast_tensors(offset[None,:],offset[:,None]),-1)[None].float()
    v=y+(a-b)[:,None,None]
    return F.grid_sample(m,(v+.5)*(2./h)-1.,padding_mode="border",align_corners=False)
class Record(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(3+3+6+3+8+3),64,1),stage(64,3))
        self.coarse=nn.Sequential(conv(64,80,3,2),stage(80,3),nn.Conv2d(80,48*4,3,padding=1),nn.PixelShuffle(2))
        self.head=nn.Sequential(conv(112,80,1),stage(80,2),nn.Conv2d(80,4*4,3,padding=1),nn.PixelShuffle(2))
    def forward(self,x,prev,org,last):
        with torch.autocast('cuda',enabled=False):
            src,phase=chroma(x.float(),org)
            ref=at_origin(x,prev.float(),org,last)
            u=cat(src,x-src,high(src),ref-src,phase,high(ref-src)[:,:3])
        a=self.enc(u)
        f=self.head(cat(a,self.coarse(a))).float()
        return src+.018*f[:,:3],F.softplus(f[:,3:4])*.012
def restore(tag='cameraResponse_4400'):
    p=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert len(p['keys'])>=400
    net=Record().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    net.load_state_dict(p['model'])
    return net
def run(tag,iters,batch,probe):
    torch.manual_seed(13555);torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    x,target,keys=load(probe)
    net=Record().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers() if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00045,fused=True)
    t=time.monotonic()
    def sample(split):
        j=1 if probe else 28
        start=x[8];l=x[9]
        idx=torch.randint(0,j,(batch,),device='cuda') if split else torch.randint(j,len(keys),(batch,),device='cuda')
        cur=start[idx]+(l[idx]*torch.rand(batch,device='cuda')).long()
        step=torch.stack((cur,torch.maximum(cur-1,start[idx])),1)
        img=x[0][step][...,:3].permute(0,1,4,2,3).float()/255.
        origin=x[4][step]
        obs=target[0][cur][...,3:].permute(0,3,1,2).float()/255.
        return img[:,0],img[:,1],origin[:,0],origin[:,1],obs
    for i in range(1,iters+1):
        d=sample(False);opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00047*(.56+.44*math.cos(i*math.pi/iters))*min(1.,(i+8)/50)
        with torch.autocast('cuda',torch.bfloat16):out,std=net(*d[:-1])
        err=measure(out,d[-1])
        sig=err.detach().mean(1,True)
        l=err.mean()+16.*err.square().mean()+.32*measure(sig,std).mean()
        (l*100.).backward();nn.utils.clip_grad_norm_(net.parameters(),.65,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.015,2./(i+2.)))
        if i in(1,10,iters)or i%400==0:
            with torch.no_grad():
                vals=[]
                for _ in range(4):
                    d=sample(True)
                    base=chroma(d[0],d[2])[0]
                    pr,s=ema(*d[:-1])
                    vals.append(torch.stack([(a-d[-1]).abs().mean() for a in (d[0],base,pr)]+[s.mean()]))
                print(i,'held fitting frames RGB MAE', (255*torch.stack(vals).mean(0)).cpu().numpy(),round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i==iters:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(keys=keys[1 if probe else 28:],model=ema.state_dict()),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

