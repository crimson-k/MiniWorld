"""Discrete natural-detail codes for fine manipulation imagery (training images only).
Low frequencies are carried separately. Only the scene predictor decides which
codes are used on an unseen input. Never run a GT encoder on a test target.
"""
import time,sys,numpy as np,torch,math,copy
from net import conv,stage
from torch import nn
from torch.nn import functional as F
from clip_material_buffer import root,load,examples
from video_patch_motion import high,sharp,smooth,cat
from fit_causal_surface import mean
def low(x):
    return F.interpolate(F.avg_pool2d(x.float(),2),scale_factor=2,mode='bilinear',align_corners=False)
def lum(x):
    return x[:,:1]*.114+x[:,1:2]*.587+x[:,2:]*.299
def norm(z):
    return torch.sqrt(z**2+.000002)
def grad(err,w):
    return mean(norm(err[:,:,1:]-err[:,:,:-1]),w[:,:,1:])+mean(norm(err[:,:,:,1:]-err[:,:,:,:-1]),w[:,:,:,1:])
class DetailCodes(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.width=width
        self.invert=nn.Sequential(nn.PixelUnshuffle(2),conv(4*12,72,1),stage(72,2),
            nn.PixelUnshuffle(2),conv(4*72,120,1),stage(120,2),nn.Conv2d(120,width,3,padding=1))
        self.trunk=nn.Sequential(conv(width,112,1),stage(112,2),nn.Conv2d(112,64*4,3,padding=1),nn.PixelShuffle(2))
        self.shape=nn.Sequential(nn.PixelUnshuffle(2),conv(4*9,40,1),stage(40,2))
        self.decode=nn.Sequential(conv(104,72,1),stage(72,2),nn.Conv2d(72,12,3,padding=1),nn.PixelShuffle(2))
    def encode(self,z):
        y=low(z)
        v=self.invert(cat(high(z),z,(z-y)*9.)).float().tanh()*2.2
        a=v.clamp(-2.,2.)
        r=a+(a.round()-a).detach()
        return r
    def generate(self,codes,base):
        f=self.trunk(codes.float()*.5)
        g=self.shape(cat(base,high(base)))
        return base+self.decode(cat(f,g)).float()*.088
    def forward(self,z):
        q=self.encode(z)
        y=low(z)
        return self.generate(q,y),q
def run(tag,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(18027);torch.set_float32_matmul_precision("high")
    net=DetailCodes().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001,fused=True)
    ds=load(probe)
    t=time.monotonic()
    for it in range(1,steps+1):
        _,(gt,_,alpha)=examples(ds,batch,(0,))
        opt.param_groups[0]['lr']=.00052*min(1.,(it+5)/100)*(.63+.37*math.cos(math.pi*it/steps))
        opt.zero_grad(set_to_none=True)
        m=alpha[:,0:1]
        weight=.13+F.max_pool2d(m,5,1,2)
        with torch.autocast('cuda',torch.bfloat16):
            img,z=net(gt)
            err=img-gt
            l1=mean(norm(err),weight)
            detail=grad(err,weight)
            loss=25*l1+12*detail+52*mean(err.square(),weight)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.016,2./(it+2.)))
        if it%300==0 or it in (1,10,steps):
            with torch.no_grad():
                bins=(torch.bincount((z+2).long().flatten(),minlength=5)/z.numel()).tolist()
                stats=[mean((v-gt).abs(),weight)for v in (low(gt),img)]
                print(it,[round(float(j),5)for j in stats],np.round(bins,3),round((time.monotonic()-t)/it,5),torch.cuda.max_memory_reserved()//1048576,flush=True)
    with (root/(tag+'.pt')).open('xb')as f:torch.save(dict(keys=ds[-1],model=ema.state_dict(),step=steps),f)
if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

