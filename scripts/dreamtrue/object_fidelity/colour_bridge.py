"""Train a conditional clean-colour predictor on a bridge from the world-model
image to its training reference. History consists exclusively of model frames.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from video_patch_motion import cat,sharp,high,gridread
from burst_reconstruction import phase_field

def norm(c):return nn.GroupNorm(8,c,affine=True)
class Dynamic(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.norm=norm(w)
        self.gate=nn.Linear(128,w*2)
        self.f=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,w,3,padding=1))
        nn.init.normal_(self.f[-1].weight,std=.003);nn.init.zeros_(self.f[-1].bias)
    def forward(self,x,e):
        a,b=self.gate(e)[:,:,None,None].chunk(2,1)
        return x+self.f(F.silu(self.norm(x)*(1.+a)+b))
class Plate(nn.Module):
    def __init__(self,w,n=2):
        super().__init__()
        self.run=nn.ModuleList(Dynamic(w)for _ in range(n))
    def forward(self,x,e):
        for k in self.run:x=k(x,e)
        return x
def reduce(a,b):
    return nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(4*a,b,1),norm(b),nn.SiLU())
def up(a,b):return nn.Sequential(nn.Conv2d(a,4*b,3,padding=1),nn.PixelShuffle(2))
class PhotoProcess(nn.Module):
    stamps=(0,1,4)
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        g=torch.arange(128,dtype=torch.float)
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(g[None],g[:,None]),-1))
        self.register_buffer('periods',torch.exp(torch.linspace(-.25,4.,32)))
        self.time=nn.Sequential(nn.Linear(64,192),nn.SiLU(),nn.Linear(192,128))
        # 27 current camera and geometric channels, 3+6 stage prediction,
        # 5+6 reference, and 2x(5+3) previous aligned observations.
        self.evidence=nn.Sequential(reduce(27+3+6+5+6+16,104),nn.Conv2d(104,104,3,padding=1))
        self.noise=reduce(3+3+3+1,56)
        self.res0=Plate(160)
        self.r1=reduce(160,184);self.res1=Plate(184,2)
        self.r2=reduce(184,232);self.res2=Plate(232,3)
        self.u0=up(232,136);self.j1=nn.Conv2d(136+184,176,1)
        self.r3=Plate(176,2)
        self.u1=up(176,104);self.j0=nn.Conv2d(104+160,144,1)
        self.r4=Plate(144,2)
        self.end=nn.Sequential(norm(144),nn.SiLU(),nn.Conv2d(144,4*13,3,padding=1),nn.PixelShuffle(2))
        nn.init.zeros_(self.end[-2].weight);nn.init.zeros_(self.end[-2].bias)
    def observe(self,x,uv,ref,origin,poses,base):
        with torch.autocast('cuda',enabled=False):
            fg=x[:,0]
            current=gridread(ref,uv)
            aligned=[]
            for p in (1,2):
                field,_=phase_field(poses[:,0],poses[:,p],origin[:,0],origin[:,p],self.grid)
                y=gridread(x[:,p,:5],field)
                aligned.extend([y,(y[:,:3]-base)*3.])
            data=cat(fg,base,high(base),current,high(current[:,:3]),*aligned)
        h=self.evidence(data)
        return h,base,current,fg
    def forward(self,observation,y,t):
        h,base,current,fg=observation
        delta=(y-base)
        a=t.view(-1,1)*self.periods
        e=self.time(torch.cat([torch.cos(a),torch.sin(a)],1))
        context=self.noise(cat((y-.5)*2.,delta*10.,sharp(y)*4.,t.expand_as(y[:,:1])))
        u=self.res0(cat(context,h),e)
        d=self.res1(self.r1(u),e)
        z=self.res2(self.r2(d),e)
        v=self.r3(self.j1(cat(self.u0(z),d)),e)
        c=self.r4(self.j0(cat(self.u1(v),u)),e)
        output=self.end(c).float()
        preserve=output[:,3:4].sigmoid()*(1.-t)
        residual=output[:,:3]*.067+output[:,4:7].tanh()*.62*sharp(base)
        transfer=output[:,7:10].tanh()*sharp(current[:,:3])*current[:,3:4]*fg[:,19:20]*fg[:,3:4]
        echo=output[:,10:].tanh()*sharp(y)*.41*(1.-t)
        restore=residual+preserve*delta+.46*transfer+echo
        window=(1.-(self.grid-63.5).abs().amax(-1)/64.).mul(6.).clamp(0.,1.)
        return base+window[None,None]*restore

