"""Causal point appearance. Project texture gradients with the object's orientation.
Start from a scene model trained on the 432 learning sequences. No CADs or catalogue.
Inspired by Chao et al., Textured Gaussians, CVPR 2025. This implementation models
local colour using first derivatives rather than attaching a complete learned image.
"""
from moving_radiance import MovingRadiance,project,F,nn,torch
def raster(rays,power,xyz,sig,side=128):
    # xyz coordinates already in camera frame. Relative pixel centers are in 'rays'.
    B,N,_=xyz.shape
    z=xyz[...,2]
    x,y=rays.unbind(-1)
    lower=rays.detach().floor()-1
    k=xyz.new_tensor([(i,j)for i in range(4)for j in range(4)])
    coords=lower[:,:,None]+k
    df=coords-rays[:,:,None]
    d2=(df*df).sum(-1)
    angles=sig[...,None]
    f=torch.exp(-.5*d2/angles.square())
    ox,oy=coords.long().unbind(-1)
    valid=(ox>=0)&(oy>=0)&(ox<side)&(oy<side)&(z[...,None]>.08)
    offset=(ox+oy*side).clamp(0,side*side-1)
    offset=(offset+torch.arange(B,device=z.device)[:,None,None]*(side*side)).flatten()
    v=valid*f*power[...,None]
    reduction=lambda c:torch.zeros(B*side*side,device=z.device).scatter_add_(0,offset,c.flatten())
    # A hard min only selects the numerical centre of the exponential; it does
    # not define the output colour or the predicted surface coverage.
    with torch.no_grad():
        zbuf=torch.full((B*side*side,),5.,device=z.device)
        zbuf.scatter_reduce_(0,offset,torch.where(v>.022,z[...,None],5.).flatten(),reduce='amin')
        base=zbuf[offset].view_as(v)
    a=reduction(v)
    presence=1.-torch.exp(-a)
    depth=(z[...,None]-base)
    front=v*torch.exp((-depth/.006).clamp(-22.,1.))
    total=reduction(front)
    w=front/total[offset].view_as(front).clamp_min(.00002)
    return w,presence.reshape(B,1,side,side),reduction,df

class ColourFootprint(MovingRadiance):
    def __init__(self,groups,n,mode):
        super().__init__(groups,n,True)
        self.tex=nn.Parameter(torch.zeros(groups,n,3,3))
        self.warp=mode
        if mode=='ridge':self.curve=nn.Parameter(torch.zeros(groups,n,3,3))
    def forward(self,idx,p,R,origin,side=128):
        pix=self.p[idx]*.001
        delta=pix@R.transpose(1,2)
        xyz=delta+p[:,None]
        xy=project(xyz)-origin[:,None]
        ds=self.d[idx]
        amplitude=F.softplus(ds[...,0]).clamp_max(8.)
        sigma=(.32+.43*torch.sigmoid(ds[...,1])*self.scale[idx,None])
        sigma=(sigma*torch.sqrt(.59/xyz[...,2].clamp_min(.17))).clamp(.27,1.04)
        color=self.c[idx]
        if self.illum:
            center=F.normalize((-p[:,None]@R)[:,0],dim=-1)
            # In the camera frame the ambient light source is stable; its
            # direction changes in material coordinates when the object turns.
            orient=R[:,2]
            term=torch.cat([center,orient],1)
            color=color+(self.light[idx]*term[:,None,None]).sum(-1)
        albedo=color.sigmoid()
        w,a,scatter,delta=raster(xy,amplitude,xyz,sigma,side)
        def read(x):return scatter(w*x[...,None]).view(len(p),1,side,side)
        z=read(xyz[...,2])
        # The projected differential of the canonical colour field along both image axes.
        # A deformation by half a pixel can expose different parts of the same mark.
        mm=(xyz[:,:,2:3]*(1000./358.64218)).clamp(.24,4.)
        d=self.tex[idx]*.34
        gx,gy=torch.einsum('bqk,bnck->bnqc',R[:,:2].float(),d.float()).unbind(2)
        x,y=delta.unbind(-1)
        term0=color[:,:,None,:]
        fx=(x*mm).clamp(-3.,3.);fy=(y*mm).clamp(-3.,3.)
        increment=fx[...,None]*gx[:,:,None,:]+fy[...,None]*gy[:,:,None,:]
        bands=term0+increment
        if self.warp=='ridge':
            fxx,fxy,fyy=self.curve[idx].unbind(-1)
            bands=bands+.048*((fx**2)[...,None]*fxx[:,:,None]+(fx*fy)[...,None]*fxy[:,:,None]+(fy**2)[...,None]*fyy[:,:,None])
        layers=torch.cat([scatter(w*t).view(len(p),1,side,side)for t in bands.sigmoid().unbind(3)],1)
        return layers,a,z

def trained(tag):
    from surface_patches import root
    from rgb_io import rows,key
    d=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(d['keys'])==set(map(key,rows('fit')))
    m=ColourFootprint(len(d['model']['c']),d['points'],d['mode'])
    m.load_state_dict(d['model'])
    return m.cuda().requires_grad_(False).eval()

