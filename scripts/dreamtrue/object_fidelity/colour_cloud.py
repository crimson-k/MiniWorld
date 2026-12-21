"""Move coloured image samples in an object-centric 3D frame.
An RGB crop and an inferred visibility map of the first observation are the only texture
and shape inputs. Gaussian stencils are accumulated at the current camera coordinates.
"""
from texel_canonical import *
def normal(x):return x/(x.square().sum(1,True)+.0001).sqrt()
class ColourCloud(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in ('point','layer')
        self.mode=mode
        self.front=reduce(5+2+3+1,48)
        self.down=nn.Sequential(conv(48,64,3,2),stage(64,2),conv(64,96,3,2),stage(96,2))
        self.wide=nn.Sequential(conv(96,112,3,2),stage(112,3),lift(112,96))
        self.context=nn.Sequential(conv(192,112,1),stage(112,2),lift(112,80),lift(80,64))
        self.head=nn.Sequential(conv(112,80,1),stage(80,3),nn.Conv2d(80,4*22,3,padding=1),nn.PixelShuffle(2))
        self.shade=nn.Sequential(conv(16,40,1),stage(40,1),nn.Conv2d(40,6,1))
        self.head[-2].weight.data.mul_(.12)
        self.head[-2].bias.data.zero_()
        self.shade[-1].weight.data.mul_(.18)
        self.shade[-1].bias.data.zero_()
        axis=torch.arange(128,dtype=torch.float)
        self.register_buffer('pi',torch.tensor([160.,120.]))
        self.register_buffer('pixels',torch.stack(torch.broadcast_tensors(axis[None,:],axis[:,None]),2)[None])
        self.register_buffer('offset',torch.cartesian_prod(torch.arange(-1,2),torch.arange(-1,2))[None,None])
    def encode(self,ref,top,Q):
        mask=ref[:,4:5].clamp(.001,.999)
        with torch.autocast('cuda',enabled=False):
            ray=(self.pixels+top[:,None,None]-self.pi)/358.64218
            uv=chw(ray*Q[:,None,None,2:]-Q[:,None,None,:2])*11.
        attrs=cat((2.*ref-1.),uv,gradients(ref[:,:3])*mask*7.,Q[:,2:,None,None].expand_as(mask))
        h=self.front(attrs)
        low=self.down(h)
        feat=self.context(cat(low,self.wide(low)))
        p=self.head(cat(feat,h)).float()
        # Each surfel is anchored to a pixel. Occluded faces are not copied from assets.
        dz=.153*p[:,0:1].tanh()
        alpha=(mask.logit()+p[:,1:2]*2.8).sigmoid()
        width=.27+.46*(p[:,2:3]-.42).sigmoid()
        rgb=ref[:,:3]+.054*p[:,3:6]
        uv=self.pixels+.36*hwc(p[:,6:8].tanh())+top[:,None,None]
        shading=p[:,8:14]
        aux=normal(p[:,14:17]-p.new_tensor([0.,0.,1.])[None,:,None,None])
        return dz,alpha,width,rgb,uv,shading,aux,p[:,17:]
    def project(self,code,origin,pose):
        dz,alpha,width,rgb,uv,shading,normal0,aux=code
        n=len(pose)
        with torch.autocast('cuda',enabled=False):
            a,b,r,_=pose.split([3,3,9,1],1)
            mat=r.reshape(n,3,3)
            d=b[:,None,None,2:]+hwc(dz)
            pos=torch.cat([(uv-self.pi)*d/358.64218,d],3)-b[:,None,None]
            pt=(pos.flatten(1,2)@mat.transpose(1,2)).view(n,128,128,3)+a[:,None,None]
            normals=(mat@normal0.flatten(2)).view(n,3,128,128)
            ray=normal(chw(pt))
            pix=pt[...,:2]/pt[...,2:].clamp_min(.2)*358.64218+self.pi-origin[:,None,None]
            delta=pt[...,2:]-a[:,None,None,2:]
        lighting=self.shade(cat(shading,normals,normal0,ray,chw(delta)*8.)).float()
        albedo=rgb+avg(lighting[:,:3],5)*.056+lighting[:,3:].tanh()*(rgb-.5)*.19
        extent=(width*d.permute(0,3,1,2)/pt[...,2:].permute(0,3,1,2).clamp_min(.2)).clamp(.25,.87)
        with torch.autocast('cuda',enabled=False):
            attrs=cat(albedo,chw(uv),normal0,shading,chw(delta),rgb)
            vals=self.raster(pix,delta,alpha,extent,attrs)
        return vals
    def raster(self,xy,z,a,radius,values):
        # Compact normalized forward splat. Nearer surfaces are favored when multiple depths collide.
        n,_,h,w=values.shape
        coords=xy.flatten(1,2)
        ref=coords.round().long().unsqueeze(2)+self.offset
        ix,iy=ref.unbind(-1)
        ok=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        flat=(ix+iy*w).clamp_(0,h*w-1)
        d2=(coords.unsqueeze(2)-ref).square().sum(-1)
        sig=radius.flatten(2).transpose(1,2)
        weights=torch.exp(-.5*d2/sig.square())*a.flatten(2).transpose(1,2)*ok
        # The closest estimated layer supplies a numerical depth reference, with no gradient through sorting.
        depth=z.flatten(1,2)
        with torch.no_grad():
            hit=torch.where(weights>.024,depth,1.)
            closest=depth.new_ones(n,h*w).scatter_reduce_(1,flat.flatten(1),hit.flatten(1),'amin')
            origin=closest.gather(1,flat.flatten(1)).view_as(weights)
        prior=weights*torch.exp(((origin-depth)*75.).clamp(-12.,.7))
        zsum=depth.new_zeros(n,h*w).scatter_add_(1,flat.flatten(1),prior.flatten(1))
        idx=flat.flatten(1)[:,None]
        attr=values.flatten(2)
        color=(attr[:,:,:,None]*prior[:,None]).flatten(2)
        out=color.new_zeros(n,color.shape[1],h*w).scatter_add_(2,idx.expand(-1,color.shape[1],-1),color)
        out=(out/zsum[:,None].clamp_min(.0001)).view(n,-1,h,w)
        density=-torch.expm1(-3.25*zsum.view(n,1,h,w))
        return out,density

