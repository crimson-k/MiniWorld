"""Causal burst reconstruction guided by the motion of material points.
Feedback uses only past forecasts. The measured motion in a burst is never input.
Frame data are sampled before video export. The phase of each physical correspondence
is preserved by gathering the original sensor samples rather than warping a blurred RGB average.
"""
from video_patch_motion import cat,high,sharp,smooth,gridread
from net import conv,stage
import torch,math
from torch import nn
from torch.nn import functional as F
def phase_field(now,old,q,r,grid):
    center=now[...,0:3]
    R=now[...,6:15].unflatten(-1,(3,3));S=old[...,6:15].unflatten(-1,(3,3))
    step=S@R.transpose(-1,-2)
    shift=old[...,:3]-(step@center.unsqueeze(-1)).squeeze(-1)
    focal=358.64218
    axis=q.new_tensor([159.5,119.5])
    xy=(q[:,None,None]+grid-axis)/focal
    ray=torch.cat([xy,torch.ones_like(xy[...,:1])],-1)
    direction=(ray.flatten(1,2)@step.transpose(-1,-2)).view_as(ray)
    Z=center[:,2,None,None,None]
    def lookup(v):
        a=direction*v+shift[:,None,None]
        return a[...,:2]/a[...,2:].clamp_min(.14)*focal+axis-r[:,None,None]
    coord=lookup(Z)
    return coord,(lookup(Z-.04)-lookup(Z+.04)).clamp(-20.,20.)*.5
def sensor(img,q):
    global_shape=q.shape
    b,h,w,_=q.shape
    x=q.floor()
    shifts=x.new_tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    p=q-x
    block=x[:,:,:,None]+shifts
    z=F.grid_sample(img.float(),(block.flatten(2,3)-63.5)/64.,mode='nearest',align_corners=False)
    return z.view(b,img.shape[1],h,w,4),p.permute(0,3,1,2)
class Burst(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.stamps=(0,1,2,4,8)
        t=torch.arange(128,dtype=torch.float)
        self.register_buffer('uv',torch.stack(torch.broadcast_tensors(t[None],t[:,None]),-1).float())
        self.start=nn.Sequential(nn.PixelUnshuffle(2),conv((27+3+6+5+6)*4,88,1),stage(88,2))
        self.pack=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(5+5+2+2+2+1),48,1),stage(48,2))
        self.vec=nn.Sequential(conv(48,64,3,2),stage(64,2),nn.Conv2d(64,40*4,3,padding=1),nn.PixelShuffle(2))
        self.adjust=nn.Sequential(conv(48+40,56,1),stage(56,1),nn.Conv2d(56,4*4,3,padding=1),nn.PixelShuffle(2))
        # Learn reconstruction from the four nearest native samples at the predicted location.
        self.tap=nn.Sequential(nn.PixelUnshuffle(2),conv((4*4+2+5+5+4)*4,64,1),stage(64,2))
        self.quality=nn.Sequential(conv(112,64,1),stage(64,1),nn.Conv2d(64,1,3,padding=1))
        self.stem=nn.Sequential(conv(88+64,104,1),stage(104,2),conv(104,132,3,2),stage(132,2))
        self.mid=nn.Sequential(conv(132,160,3,2),stage(160,2),nn.Conv2d(160,96*4,3,padding=1),nn.PixelShuffle(2))
        self.albedo=nn.Sequential(conv(228,144,1),stage(144,2),nn.Conv2d(144,84*4,3,padding=1),nn.PixelShuffle(2))
        self.output=nn.Sequential(conv(88+64+84,104,1),stage(104,2),nn.Conv2d(104,4*13,3,padding=1),nn.PixelShuffle(2))
        for out in (self.output,self.adjust):
            out[-2].weight.data.mul_(.055);nn.init.zeros_(out[-2].bias)
    def integrate(self,x,origin,pose):
        B,T=x.shape[:2]
        K=T-1
        repeated=lambda t:t[:,0:1].expand(-1,K,*t.shape[2:]).flatten(0,1)
        ref=repeated(x[:,:,:5])
        images=x[:,1:,:5].flatten(0,1)
        with torch.autocast('cuda',enabled=False):
            q,deep=phase_field(repeated(pose),pose[:,1:].flatten(0,1),repeated(origin),origin[:,1:].flatten(0,1),self.uv)
            guess=gridread(images,q)
            u=(q-self.uv).permute(0,3,1,2)
            sin=(q-q.round()).permute(0,3,1,2)
            t=x.new_tensor(self.stamps[1:])[None,:,None,None,None].expand(B,-1,1,128,128).flatten(0,1)
            loc=cat(ref,guess,deep.permute(0,3,1,2)*.4,(u/12.).clamp(-1.,1.),sin,t/8.)
        layer=self.pack(loc)
        displacement=self.adjust(cat(layer,self.vec(layer))).float()
        with torch.autocast('cuda',enabled=False):
            uv=q+deep*displacement[:,:1].tanh().permute(0,2,3,1)*1.7
            uv=uv+(displacement[:,1:3].tanh()*1.65).permute(0,2,3,1)
            samples,phase=sensor(images[:,:4],uv)
            y=gridread(images,uv)
            # Centring around the current observation removes a DC bias without erasing the phase.
            pack=(samples-ref[:,:4,:,:,None]).permute(0,1,4,2,3).reshape(-1,16,128,128).clamp(-.44,.44)
            if self.mode=='smooth':
                pack=pack*0.
                phase=phase*0.
            extra=cat(pack*6.,phase,ref,y,displacement)
        reads=self.tap(extra)
        logit=self.quality(cat(reads,layer)).float()
        available=F.avg_pool2d(y[:,3:4],2,2)
        w=(logit+(available+.04).log()).view(B,K,1,64,64).softmax(1)
        grid=reads.float().view(B,K,-1,64,64)
        a=(grid*w).sum(1)
        image=(y.view(B,K,5,128,128)*F.interpolate(w.flatten(0,1),scale_factor=2,mode='nearest').unflatten(0,(B,K))).sum(1)
        return a,image,uv.unflatten(0,(B,K))
    def forward(self,x,uv,ref,origin,pose,base):
        now=x[:,0]
        start=gridread(ref,uv)
        inp=self.start(cat(now,base,high(base),start,high(start[:,:3])))
        context,photo,warped=self.integrate(x,origin,pose)
        current=cat(inp,context)
        mid=self.stem(current)
        r=self.albedo(cat(mid,self.mid(mid)))
        v=self.output(cat(current,r)).float()
        vis=now[:,3:4];full=now[:,4:5]
        delta=v[:,:3]*.053+v[:,3:6].tanh()*.47*sharp(base)
        carry=vis*photo[:,3:4]*v[:,6:9].tanh()*(photo[:,:3]-base).clamp(-.19,.19)
        detail=v[:,9:12].tanh()*sharp(start[:,:3])*start[:,3:4]*vis*now[:,19:20]
        a=torch.sigmoid(v[:,12:13])
        ring=(1.-(self.uv-63.5).abs().amax(2)/64.).mul(6.).clamp(0.,1.)
        focus=F.max_pool2d(full,11,1,5)*ring[None,None]
        result=base+focus*(delta+.68*detail+.87*carry*a)
        return result,photo,warped

