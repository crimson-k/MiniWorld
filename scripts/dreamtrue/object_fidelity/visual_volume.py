"""An image-only memory of object features indexed by candidate depths.
All rotations below are inferred from the current and historical RGB. Each 3D
query is made after its frame has been generated, never to extrapolate a trajectory.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from surface_lookup import fmt,pool,grid,up

def rotation(z):
    a,b=z.chunk(2,-1)
    x=F.normalize(a,dim=-1,eps=1.e-5)
    y=F.normalize(b-(b*x).sum(-1,True)*x,dim=-1,eps=1.e-5)
    return torch.stack((x,y,torch.linalg.cross(x,y)),2)

def sweep(ref,K,Fv,loc,axis,xy,d):
    # For each pixel in a query, project its candidate depths into earlier views.
    # Soft attention retrieves an appearance vector. No stored RGB pixel is pasted.
    b,n=ref.shape[:2]
    h,w=ref.shape[-2:]
    uv=(xy-loc[:,:1,:2,None,None])/loc[:,:1,2:,None,None]
    xyz=torch.cat((uv.expand(-1,len(d),-1,-1,-1),d[None,:,None,None,None].expand(b,-1,-1,h,w)),2)
    with torch.autocast('cuda',enabled=False):
        R=axis[:,1:,:2,:]@axis[:,:1].transpose(2,3)
        q=R@xyz.transpose(1,2).flatten(2)[:,None]
        point=q*loc[:,1:,2:,None]+loc[:,1:,:2,None]
        point=point.permute(0,1,3,2).reshape(b*n,len(d)*h,w,2)
    # Each slot contains a 24-D key, 48-D value and visibility certainty.
    read=F.grid_sample(ref.flatten(0,1).float(),point,mode='bilinear',align_corners=False)
    read=read.view(b,n,-1,len(d),h,w).permute(0,1,3,2,4,5)
    keys,values,confidence=read.split((24,48,1),3)
    score=(K[:,None,None]*keys).sum(3)*.24+confidence.squeeze(3)
    valid=(point.abs().amax(3)<1.).reshape(b,n,len(d),h,w)
    score=score.masked_fill(~valid,-16.)
    # A learnable disocclusion alternative allows the read to be empty.
    alpha=torch.cat((score.flatten(1,2),Fv),1).softmax(1)[:,:-1].reshape_as(score)
    fetched=(values*alpha[:,:,:,None]).sum((1,2))
    depth=(alpha.sum(1)*d[None,:,None,None]).sum(1,True)
    flags=alpha.sum(2)
    return torch.cat((fetched,depth,flags),1)

class VolumeMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),conv(24,40,1),stage(40,1))
        self.down=nn.Sequential(conv(40,64,3,2),stage(64,2))
        self.semantic=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.pose=nn.Sequential(conv(192,128,3,2),stage(128,2),conv(128,128,3,2),stage(128,1),
                                nn.Flatten(),nn.Linear(2048,160),nn.SiLU(),nn.Linear(160,9))
        self.ref=nn.Sequential(conv(96,96,1),nn.Conv2d(96,73,1))
        self.query=nn.Sequential(conv(96,64,1),nn.Conv2d(64,25,1))
        self.context=nn.Sequential(conv(148,128,1),stage(128,4),conv(128,320,1),nn.PixelShuffle(2))
        self.restore=nn.Sequential(conv(144,96),stage(96,3),conv(96,192,1),nn.PixelShuffle(2))
        self.detail=nn.Sequential(conv(88,56,1),stage(56,3),nn.Conv2d(56,4*9,1),nn.PixelShuffle(2))
        self.register_buffer('xy',grid(16),persistent=False)
        self.register_buffer('steps',torch.linspace(-1.,1.,13),persistent=False)
        self.register_buffer('bias',torch.tensor([1.,0.,0.,0.,1.,0.]),persistent=False)
    def forward(self,query,slots):
        # Slots store the observation and two historical views in this episode.
        group=torch.cat((query[:,None],slots),1)
        b,n=group.shape[:2]
        assert n==4
        raw=group.flatten(0,1)
        h=self.stem(fmt(torch.cat((raw-.5,(raw-pool(raw,5))*3.),1)))
        g=self.down(h)
        f=self.semantic(g).unflatten(0,(b,n))
        pair=torch.cat((f,f[:,1:2].expand_as(f)),2)
        pose=self.pose(fmt(pair.flatten(0,1))).float().unflatten(0,(b,n))
        loc=torch.cat((pose[:,:,:2],(.36+1.38*(pose[:,:,2:3]-.2).sigmoid())),2)
        R=rotation(pose[:,:,3:]+self.bias)
        bank=self.ref(fmt(f[:,1:].flatten(0,1))).unflatten(0,(b,n-1))
        q,empty=self.query(fmt(f[:,0])).float().split((24,1),1)
        feature=sweep(bank,q,empty,loc,R,self.xy[:,None],self.steps)
        core=self.context(fmt(torch.cat((f[:,0],feature),1)))
        mid=self.restore(fmt(torch.cat((g[::n],core),1)))
        rgb,detail,alpha,cover,score=self.detail(fmt(torch.cat((h[::n],mid),1))).float().split((3,3,1,1,1),1)
        paint=rgb.sigmoid()
        delta=.083*(detail-pool(detail,5))+.018*detail
        draft=(query+delta).clamp(0,1)
        blend=score.sigmoid()
        out=torch.lerp(draft,paint,blend)
        return out,paint,draft,alpha,cover,score,loc,R,feature[:,-3:]
