"""Colour on a predicted, moving 3D surface from visual clusters learned on FIT data.
The point model is frozen. Trainable features are rendered BEFORE the view decoder,
so surface appearance and view-dependent highlights have separate parameterizations.
No trajectory, object ID or mesh lookup is an input to this module.
"""
from moving_radiance import *
from net import conv,stage
from render_moving_radiance import load as fixed
def cat(*x):return torch.cat(x,1)
class DeferredSurface(nn.Module):
    def __init__(self,painter,kind):
        super().__init__()
        self.kind=kind
        self.painter=painter.eval().requires_grad_(False)
        self.groups=painter.groups;self.n=painter.n
        a=painter.p.detach()*.001
        lo,hi=a.amin(1),a.amax(1)
        self.register_buffer('cm',.5*(lo+hi))
        self.register_buffer('spread',.55*(hi-lo).clamp_min(.009))
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(torch.arange(128)[None,:],torch.arange(128)[:,None]),-1)[None].float())
        if kind=='plane': self.palette=nn.Parameter(torch.randn(self.groups,3,4,80,80)*.028)
        else: self.palette=nn.Parameter(torch.randn(self.groups,self.n,12)*.028)
        self.start=nn.Sequential(conv(12+3+1+1+3+3+3,48,1),stage(48,2))
        self.refine=nn.Sequential(conv(48,64,3,2),stage(64,3),
                                  nn.Conv2d(64,144,3,padding=1),nn.PixelShuffle(2))
        self.last=nn.Sequential(conv(84,48,1),stage(48,2),nn.Conv2d(48,6,3,padding=1))
        self.last[-1].weight.data.mul_(.03)
        self.last[-1].bias.data.zero_()
    def forward(self,idx,p,R,origin,side=128):
        painter=self.painter
        pix=painter.p[idx]*.001
        delta=pix@R.transpose(1,2)
        xyz=delta+p[:,None]
        xy=project(xyz)-origin[:,None]
        ds=painter.d[idx]
        amplitude=F.softplus(ds[...,0]).clamp_max(8.)
        sigma=(.32+.43*torch.sigmoid(ds[...,1])*painter.scale[idx,None])
        sigma=(sigma*torch.sqrt(.59/xyz[...,2].clamp_min(.17))).clamp(.27,1.04)
        color=painter.c[idx]
        if painter.illum:
            center=F.normalize((-p[:,None]@R)[:,0],dim=-1)
            # In the camera frame the ambient light source is stable; its
            # direction changes in material coordinates when the object turns.
            orient=R[:,2]
            term=torch.cat([center,orient],1)
            color=color+(painter.light[idx]*term[:,None,None]).sum(-1)
        albedo=color.sigmoid()
        w,a,scatter=rgb(xy,amplitude,xyz,sigma,side)
        def read(x):return scatter(w*x[...,None]).view(len(p),1,side,side)
        z=read(xyz[...,2])
        layers=torch.cat([read(t)for t in albedo.unbind(2)],1)
        # Ray position in the reference material frame. Front-to-back depth comes
        # from the same predicted radiance as RGB. There is no reference depth input.
        u=(self.grid+origin[:,None,None]-origin.new_tensor([159.5,119.5]))/358.64218
        v=torch.cat([u,torch.ones_like(u[...,:1])],-1)
        source=(v*z.permute(0,2,3,1)-p[:,None,None]).flatten(1,2)@R
        loc=(source-self.cm[idx,None])/self.spread[idx,None]
        loc=loc.view(len(p),side,side,3)
        visible=(a>.01).float()
        position=loc.permute(0,3,1,2).clamp(-1,1)*visible
        if self.kind=='plane':
            atlas=self.palette[idx].flatten(0,1)
            uv=loc[...,[0,1,1,2,0,2]].unflatten(-1,(3,2)).permute(0,3,1,2,4).flatten(0,1)
            texture=F.grid_sample(atlas,uv,padding_mode='border',align_corners=False)
            texture=texture.view(len(p),12,side,side)*visible
        else:
            code=self.palette[idx]
            texture=torch.cat([read(cla)for cla in code.unbind(-1)],1)
        if self.kind=='image': texture=texture*0.
        xy=(z-p[:,2,None,None,None]).mul(13.).clamp(-1.,1.)*visible
        light=torch.cat([center,orient],1)[:,:,None,None]*visible
        context=cat(texture,position,xy,a,layers,light)
        with torch.autocast('cuda',torch.bfloat16):
            base=self.start(context.to(memory_format=torch.channels_last))
            raw=self.last(cat(base,self.refine(base))).float()
        pri=F.avg_pool2d(layers,3,1,1)
        new=layers+(.15*raw[:,:3]+.67*(layers-pri)*raw[:,3:].tanh())*visible
        return new.clamp(-.12,1.12),a,z

def load(tag):
    from surface_patches import root
    from rgb_io import rows,key
    d=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(d['keys'])==set(map(key,rows('fit')))
    painter=fixed(d['pretrained'])
    model=DeferredSurface(painter,d['kind']).cuda().eval()
    missing,extra=model.load_state_dict(d['model'],strict=False)
    assert not extra and all(v.startswith('painter.')for v in missing)
    return model.requires_grad_(False)

