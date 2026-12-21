"""Geometry measurements of a hypothetical contact between the two robotic hands
and a moving object. Only training photos define the shape parameters. Predictions
derive from the current/past predicted object and FK of arm commands.
"""
from torch.nn import functional as F
import numpy as np,torch
from torch import nn
from pathlib import Path
from surface_patches import root
from rgb_io import FK,key,rows
from grip_observer import prev,cat
def sample_vertices(n):
    # Fixed public arm geometry used to render all commanded joints, never object assets.
    mesh=np.load(FK.parent/'tri.npy')
    out=[]
    for j in [7,8]:
        a=mesh[mesh[:,15]==j,:9].reshape(-1,3)
        a=np.unique(a,axis=0)
        ix=[a[:,0].argmax()];d=np.full(len(a),np.inf)
        for i in range(n-1):
            d=np.minimum(d,((a-a[ix[-1]])**2).sum(1))
            ix.append(d.argmax())
        out.append(a[ix])
    return np.stack(out*2).astype('f')
def package():
    from scipy.ndimage import distance_transform_edt as edt,gaussian_filter
    from prepare_surface_labels import root as cache
    with np.load(cache/'matter_grid_80.npz')as x:
        trained=list(x['keys'].flatten())
        assert set(trained)==set(map(key,rows('fit')))
        volumes=x['occupancy'].astype('f')
        box=x['box']
    fields=[]
    for density,b in zip(volumes,box):
        occupied=density>0.
        spacing=((b[1]-b[0])/79.)[::-1]
        dist=edt(~occupied,spacing)-edt(occupied,spacing)
        sm=gaussian_filter(dist,sigma=1.)
        normal=np.stack(np.gradient(sm,*spacing)[::-1])
        n=normal/np.maximum(np.linalg.norm(normal,axis=0,keepdims=True),.01)
        fields.append(np.concatenate([sm[None],n],0).astype('f'))
    path=root/'proximity_field.pt'
    with path.open('xb')as f:
        torch.save(dict(keys=trained,field=torch.from_numpy(np.stack(fields)).half(),box=torch.from_numpy(box),arm=torch.from_numpy(sample_vertices(96))),f)
    print('stored',len(trained),len(fields))
class FingerField(nn.Module):
    def __init__(self):
        super().__init__()
        st=torch.load(root/'proximity_field.pt',weights_only=False,map_location='cpu')
        assert set(st['keys'])==set(map(key,rows('fit')))
        field=st['field'].float()
        self.n=len(field)
        self.register_buffer('data',field.transpose(0,1).flatten(1,2).contiguous()[None])
        self.register_buffer('box',st['box'].float())
        self.register_buffer('vertex',st['arm'])
    def query(self,x,code):
        # Query trilinear signed distance, preserving separate volumes at their boundaries.
        lo,hi=self.box[code].unbind(1);lo=lo[:,None,None,None];hi=hi[:,None,None,None]
        clip=torch.minimum(torch.maximum(x,lo),hi)
        outside=x-clip
        dist=outside.norm(dim=-1,keepdim=True)
        u=(clip-lo)/(hi-lo).clamp_min(.002)
        h=(code[:,None,None,None].float()+(u[...,2]*79.+.5)/80.)/self.n
        tex=cat((u[...,:2]*79.+.5)/80.,h[...,None])*2.-1.
        coord=tex.flatten(0,1)[None]
        samples=F.grid_sample(self.data,coord,mode='bilinear',align_corners=False)
        s=samples[0].permute(1,2,3,0).unflatten(0,x.shape[:2])
        normal=F.normalize(s[...,1:]+outside*160.,dim=-1)
        return s[...,0:1]+dist,normal
    @torch.no_grad()
    def forward(self,tf,p,code,basis):
        # tf: forecast wrist and individual jaws in camera coordinates.
        part=tf[:,:,[1,2,4,5]]
        point=(self.vertex[None,None]@part[...,:3].transpose(-1,-2))+part[...,3].unsqueeze(-2)
        R=p[...,6:15].unflatten(-1,(3,3))@basis[:,None]
        ctr=p[...,:3]
        def axis(z):return (z-ctr[:,:,None,None])@R[:,:,None]
        delta=point-prev(point)
        now=axis(point)
        d,n=self.query(now,code)
        # Contact features compare where the finger is now against a rigid object
        # remaining at its previous predicted pose. The normal and the tangent
        # constrain distinct forms of relative motion.
        static=(point-prev(ctr)[:,:,None,None])@prev(R)[:,:,None]
        gap,l=self.query(static,code)
        nc=n@R.transpose(-1,-2)[:,:,None]
        normal=l@prev(R).transpose(-1,-2)[:,:,None]
        weight=(-d/.0025).softmax(-2)
        other=(-gap/.0025).softmax(-2)
        offset=now-prev(now)
        def avg(x):return (x*weight).sum(-2)
        def past(x):return (x*other).sum(-2)
        region=avg(point)
        projected=(delta*normal).sum(-1,True)
        slide=delta-projected*normal
        penetration=(-d/.002).sigmoid().mean(-2)
        info=cat(avg(d)*160.,d.amin(-2)*120.,past(gap)*160.,gap.amin(-2)*120.,penetration,
                 avg(nc),past(normal),avg(now)*12.,avg(offset)*170.,(region-ctr[:,:,None])*14.,
                 avg(delta)*130.,past(projected)*170.,past(slide)*135.,(avg(offset)*avg(n)).sum(-1,True)*150.)
        return info.clamp(-6.,6.)
if __name__=='__main__':package()

