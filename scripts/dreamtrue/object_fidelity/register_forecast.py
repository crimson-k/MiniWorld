"""Iteratively register a forecast to a predicted object volume. No external image or asset input."""
from fuse_texel_volume import *
from invert_texel_volume import plane
from read_visible_view import axes,xy,unproject
def spin(q):
    a,b,c=q.unbind(-1)
    o=torch.zeros_like(a)
    return torch.stack([o,-c,b,c,o,-a,-b,a,o],-1).reshape(-1,3,3)
def around(q):
    w=spin(q.float())
    square=q.float().square().sum(-1,True)[:,:,None]
    return torch.eye(3,device=w.device)+w*(1.-square/6.)+(w@w)*(.5-square/24.)
def fix(p,x):
    with torch.autocast("cuda",enabled=False):
        g=x.float()
        P,Q,R,_=p.split((3,3,9,1),-1)
        UV=xy(P)+g[:,:2]
        z=P[:,2:3]+g[:,2:3]*.01
        r=around(g[:,3:6])@R.reshape(-1,3,3)
        return cat(unproject(UV,z),Q,r.flatten(1),p[:,15:])
class ShapeRegister(nn.Module):
    def __init__(self):
        super().__init__()
        def stem(n):
            return nn.Sequential(nn.PixelUnshuffle(2),conv(4*n,48,1),stage(48,2),conv(48,64,3,2),stage(64,2))
        self.eye=stem(27+3+2)
        self.material=stem(3+1+12+1+3+2)
        self.matcher=nn.Sequential(conv(64*2+25+3,96,1),stage(96,2),conv(96,128,3,2),stage(128,2),conv(128,160,3,2),stage(160,2),conv(160,128,3,2),stage(128,1),conv(128,80,1),nn.Flatten())
        self.step=nn.Sequential(nn.Linear(80*16+16+3,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,96),nn.SiLU(),nn.Linear(96,7))
        self.register_buffer('units',torch.tensor([8.,8.,2.,.195,.195,.195]),persistent=False)
        nn.init.zeros_(self.step[-1].bias)
        self.step[-1].weight.data.mul_(.08)
        ar=(torch.arange(128)+.5)/64.-1.
        self.register_buffer('pos',torch.stack(torch.broadcast_tensors(ar[None,:],ar[:,None]),0)[None],persistent=False)
    def forward(self,images,evidence,p,origin,scale):
        rgb,ell,h,d=evidence
        alpha=torch.sigmoid(ell)
        x=self.eye(cat(2.*images-1.,gradients(images[:,:3])*5.,self.pos.expand(len(p),-1,-1,-1)))
        R=self.material(cat((2.*rgb-1.)*alpha,alpha,h.tanh(),d*8.,gradients(rgb)*6.,self.pos.expand(len(p),-1,-1,-1)))
        B,C,H,W=R.shape
        # Local correspondence scores between generated and rendered image features at 4-pixel stride.
        distance=F.unfold(F.normalize(R,dim=1),5,padding=2).view(B,C,25,H,W)
        similarity=(distance*F.normalize(x,dim=1)[:,:,None]).sum(1)
        mask=F.avg_pool2d(cat(images[:,3:5],alpha),4)
        info=self.matcher(cat(x,R,similarity*4.,mask))
        u=(xy(p[:,:3])-origin-64.)/64.
        z=u[:,:1]*0.+scale
        val=self.step(cat(info,p,u,z)).float()
        shift=val[:,:6].tanh()*self.units*scale
        return fix(p,shift),val[:,6:7]
@torch.no_grad()
def reproject(volume,z,o,q,pose,origin):
    return volume.render(plane(volume,z),z,pose,origin,o,q)
def register(model,volume,images,pose,origin,views,rounds=2):
    seq=[]
    z,o,q=views
    for i in range(rounds):
        v=reproject(volume,z,o,q,pose.detach(),origin)
        pose,uncertainty=model(images,v,pose.detach(),origin,.60**i)
        seq.append((pose,uncertainty))
    return seq

