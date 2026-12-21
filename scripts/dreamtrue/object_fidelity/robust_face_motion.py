"""Robust correspondence: learn which motion samples belong to a common rigid surface.
Fit a global image-plane transformation in normalized coordinates, then estimate
a compact mixture of residual planes. Neither frame labels nor assets are used here.
"""
from texel_canonical import *
def edge(a):
    return 5.*(a-avg(a,3))
def high(a):
    return 4.*(a-avg(a,7))
class FaceMatcher(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.inputs=reduce(27+2+2+3,48)
        self.initial=nn.Sequential(conv(48,64,3,2),stage(64,3),conv(64,80,3,2),stage(80,2),lift(80,64),lift(64,48))
        self.local=nn.Sequential(conv(96,64,1),stage(64,1),nn.Conv2d(64,4*8,3,padding=1),nn.PixelShuffle(2))
        self.surface=reduce(4+4+3+3+2+2,48)
        self.cost=nn.Sequential(conv(144,96,3,2),stage(96,2),conv(96,112,3,2),stage(112,3),lift(112,96),lift(96,64))
        self.propose=nn.Sequential(conv(64+48+48,72,1),stage(72,2),nn.Conv2d(72,4*10,3,padding=1),nn.PixelShuffle(2))
        self.lights=nn.Sequential(conv(64+48+48+4*25,80,1),stage(80,3),nn.Conv2d(80,4*12,3,padding=1),nn.PixelShuffle(2))
        for x in [self.propose,self.local,self.lights]:
            x[-2].weight.data.mul_(.06);nn.init.zeros_(x[-2].bias)
        g=(torch.arange(128)+.5)/64.-1.
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(g[None],g[:,None]),-1)[None],persistent=False)
        self.register_buffer('I',torch.eye(3))
        self.register_buffer('normal',torch.tensor(E[:,2].copy(),dtype=torch.float))
    def fit(self,uv,direction,conf):
        # Weighted affine fit around a geometric initialization with a robust scale.
        grid=self.grid.expand(len(uv),-1,-1,-1)
        design=cat(chw(grid),torch.ones_like(conf)).flatten(2).transpose(1,2)
        delta=(uv-direction).clamp(-.36,.36).flatten(1,2)
        w=conf.flatten(2)
        def solve(v):
            a=design.transpose(1,2)*v
            return torch.linalg.solve_ex(a@design+self.I*2.,a@delta)[0]
        x=solve(w)
        resid=(design@x-delta).square().sum(-1,True)
        x=solve(w/(1.+(resid.transpose(1,2)*340.).detach()))
        return direction+(design@x).view_as(grid)
    def horizontal(self,pose,origin,top):
        p,q,r,_=pose.split([3,3,9,1],1)
        rot=r.reshape(-1,3,3)
        xy=(self.grid+1.)*64.-.5+origin[:,None,None]-pose.new_tensor([160.,120.])
        ray=cat(chw(xy/358.64218),torch.ones_like(chw(xy)[:,:1]))
        normal=(rot@self.normal)
        plane=(ray*normal[:,:,None,None]).sum(1)
        d0=(p*normal).sum(1)[:,None,None]
        z=p[:,2,None,None]
        depth=d0/torch.where(plane<0,plane.clamp_max(-.13),plane.clamp_min(.13))
        depth=z+(depth-z).clamp(-.138,.138)
        pt=hwc(ray)*depth[...,None]-p[:,None,None]
        warped=(pt.flatten(1,2)@rot).reshape_as(pt)+q[:,None,None]
        coords=warped[...,:2]/warped[...,2:].clamp_min(.1)*358.64218+pose.new_tensor([160.5,120.5])
        return ((coords-top[:,None,None])/64.-1.).clamp(-3.,3.)
    def forward(self,x,flow,origin,pose,ref,top):
        frame=x[:,:3]
        mask=x[:,3:5].clamp(.001,.999)
        uv0=(flow+.5)/64.-1.
        size=len(x)
        grid=chw(self.grid).expand(size,-1,-1,-1)
        data=cat(2*x-1.,grid,chw(uv0).clamp(-2.,2.),edge(frame))
        view=self.inputs(data)
        common=self.initial(view)
        params=self.local(cat(common,view)).float()
        with torch.autocast('cuda',enabled=False):
            prior=self.horizontal(pose,origin,top)
            # Fit an offset to the rigid prior on confident target correspondences.
            weight=mask[:,:1].square()*(x[:,19:20]+.1)*params[:,:1].sigmoid()
            estimate=uv0+hwc(params[:,1:3].tanh())*.055
            plane=self.fit(estimate,prior,weight)
            local=self.fit(estimate,self.grid.expand_as(estimate),weight)
            reference=cat(ref[:,:3],ref[:,4:])
            h=project(reference,plane,'bilinear')
            a=project(reference,local,'bilinear')
        samples=self.surface(cat(h,a,edge(h[:,:3]),edge(a[:,:3]),chw((uv0-plane)*6).clamp(-2,2),mask))
        hidden=self.cost(cat(view,common,samples))
        feat=cat(view,hidden,samples)
        prop=self.propose(feat).float()
        with torch.autocast('cuda',enabled=False):
            choice=(prop[:,:3]+params[:,3:6]).softmax(1)
            sources=torch.stack([plane,local,estimate],1)
            fused=(sources*choice[...,None]).sum(1)
            residual=prop[:,3:5].tanh()*3.5
            if self.kind=='rigid':
                residual=avg(residual,13)
            uv=fused+hwc(residual)/64.
            donor=project(reference,uv,'bicubic').clamp(0,1)
        texture=donor[:,:3]
        seg=mask.logit()+prop[:,5:7]+params[:,6:8]
        quality=prop[:,7:8]
        allowed=quality.sigmoid()*seg[:,:1].sigmoid()*donor[:,3:4]
        info=cat(donor,frame,edge(texture),edge(frame),high(texture),high(frame),seg.sigmoid(),allowed,prop[:,8:10],x[:,11:12])
        out=self.lights(cat(feat,F.pixel_unshuffle(info,2))).float()
        # Shade the donor at low frequencies, keep its measured texture at the selected surface.
        lit=texture+avg(out[:,:3],7)*.106+avg(out[:,3:6],7).tanh()*.48*(texture-.5)
        mix=allowed*torch.sigmoid(out[:,6:7]+.38)
        rendered=frame+mix*(lit-frame)
        safe=F.max_pool2d(seg[:,1:].sigmoid(),9,1,4)*((1.-grid.abs().amax(1,keepdim=True))*8.).clamp(0,1)
        y=frame+safe*(rendered-frame+.032*out[:,7:10]+.5*mix*out[:,10:11].tanh()*(texture-avg(texture,3))+.45*out[:,11:12].tanh()*(frame-avg(frame,3)))
        return y,seg,uv,quality,donor,mix,lit

