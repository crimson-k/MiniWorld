"""Estimate object appearance and initial orientation by fitting the first observed RGB only."""
import torch,math
from torch.nn import functional as F
from surface_patches import root
from common import E
from rgb_io import key,rows
def rotate(axis,angle):
    a=axis
    z=a[...,0]*0.
    x,y,w=a.unbind(-1)
    cross=torch.stack([z,-w,y,w,z,-x,-y,x,z],-1).view(*a.shape[:-1],3,3)
    identity=torch.eye(3,device=a.device)
    return identity+angle[...,None,None].sin()*cross+(1.-angle[...,None,None].cos())*(cross@cross)
def coordinate(n,side,device):
    q=(torch.arange(n,device=device)+.5)*side/n-.5
    return torch.stack(torch.broadcast_tensors(q[None,:],q[:,None]),-1).reshape(-1,2)
def image_at(ref,xy):
    sampled=F.grid_sample(ref,(xy/64.-(63.5/64.))[None,None],align_corners=False)
    return sampled[0,:,0].T
class VisualPrior:
    def __init__(self,tag):
        st=torch.load(root/(tag+'_prior.pt'),weights_only=False,map_location='cpu')
        assert set(st['keys'])==set(map(key,rows('fit')))
        self.M=len(st['base'])
        self.vol=st['volume'].cuda().float().transpose(0,1).flatten(1,2)[None].contiguous()
        self.extent=st['bounds'].cuda().float()
        self.resolution=self.vol.shape[-1]
        self.camera=torch.tensor(E,device='cuda',dtype=torch.float)
        self.axes=self.camera[:,:3]@st['base'].float().cuda()
        self.height=st['height'].flatten().float().cuda()
        self.up=self.camera[:,2]
    def line(self,which,batch,origin,dir,t):
        n=self.resolution
        b=self.extent[which]
        lo=b[:,0];size=(b[:,1]-lo).clamp_min(1.e-5)
        near=(lo-origin)/(dir+1.e-10);far=(lo+size-origin)/(dir+1.e-10)
        start=torch.minimum(near,far).amax(-1,True).clamp_min(.04)
        end=torch.maximum(near,far).amin(-1,True)
        gap=(end-start).clamp_min(0.)
        start=torch.where(gap>0,start,torch.zeros_like(start))
        z=start+gap*t
        local=origin[:,None]+dir[:,None]*z[...,None]
        unit=((local-lo[:,None])/size[:,None]).clamp_(0,1)
        other=(n*which[:,None]+(n-1)*unit[...,2])/(self.M*n-1)
        q=torch.cat([unit[...,:2],other[...,None]],2)
        p=F.grid_sample(self.vol,(2.*q-1.)[None,None],align_corners=True,padding_mode='border')[0,:,0].permute(1,2,0)
        flux=F.softplus(p[...,0])*(gap/(.0025*t.shape[1]))
        trans=torch.exp(-torch.cumsum(flux,1))
        coeff=F.pad(trans[:,:-1],(1,0),value=1.)-trans
        rgb=(coeff[...,None]*p[...,1:4].sigmoid()).sum(1)
        return torch.cat([rgb,1.-trans[:,-1:],(coeff*z).sum(1,keepdim=True)],1)
    def render(self,index,P,R,xy,ns=64):
        if xy.ndim==2:xy=xy[None].expand(len(P),-1,-1)
        if isinstance(index,int):index=torch.full((len(P),),index,device=P.device,dtype=torch.long)
        e=-(P[:,None]@R)
        ray=torch.cat([(xy-xy.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(xy[...,:1])],-1)@R
        origin=e.expand_as(ray).flatten(0,1)
        rays=ray.reshape(-1,3)
        w=index[:,None].expand(-1,xy.shape[1]).flatten()
        t=(torch.arange(ns,device=xy.device)[None,:]+.5)/ns
        return torch.cat([self.line(w[k:k+49152],None,origin[k:k+49152],rays[k:k+49152],t) for k in range(0,len(w),49152)]).view(len(P),xy.shape[1],5)
    def camera_pose(self,index,angle,center):
        yaw=rotate(self.up,angle)
        return yaw@self.axes[index]
    def centroid(self,rgb,uv):
        a=rgb[...,3:4]
        return (a*uv).sum(-2)/a.sum(-2).clamp_min(1.e-3)
    def matching(self,views,label):
        alpha=views[:,:,3]
        mask=label[:,4]
        area=(alpha+mask).sum(1).clamp_min(1.)
        matte=((alpha-mask).abs().sum(1))/area
        image=(views[...,:3]-label[None,:,:3]*alpha[...,None]).abs().mean(-1)
        chroma=(image*mask[None]).sum(1)/(alpha*mask).sum(1).clamp_min(1.)
        # Account for a visibly different colour even if the rendered boundary agrees.
        dc=views[...,:3].sum(1)/alpha.sum(1).clamp_min(1.)[:,None]
        di=(label[:,:3]*mask[:,None]).sum(0)/mask.sum().clamp_min(1.)
        diff=(dc-di).abs().mean(1)
        # Include shape extents not just the intersection.
        return matte+1.45*chroma+1.35*diff
    def correct(self,center,shift):
        # Convert an image translation to motion on the learned resting plane.
        xy=center[:,:2]/center[:,2:3]+shift/358.64218
        r=torch.cat([xy,torch.ones_like(xy[:,:1])],1)
        return r*((center@self.up)/(r@self.up).clamp_max(-.07))[:,None]
    @torch.no_grad()
    def match(self,ref,top,proposed,angles=24):
        assert ref.shape==(1,5,128,128)
        device=ref.device
        q=proposed.float().view(1,3)
        loc=top.float().reshape(1,2)
        index=torch.arange(self.M,device=device).repeat_interleave(angles)
        theta=torch.arange(angles,device=device).repeat(self.M)*(2.*math.pi/angles)
        H=self.height[index]+(self.camera[:,3]@self.up)
        c=q*H[:,None]/(q@self.up)[:,None]
        R=self.camera_pose(index,theta,c)
        grid=coordinate(40,128,device)
        x=grid+loc
        label=image_at(ref,grid)
        image=self.render(index,c,R,x,48)
        delta=(self.centroid(label[:,[0,1,2,4]],x)-self.centroid(image,x)).clamp(-24.,24.)
        c=self.correct(c,.93*delta)
        image=self.render(index,c,R,x,56)
        err=self.matching(image,label)
        # Retain multiple plausible poses for different face appearances.
        top_ids=err.view(self.M,-1).min(1)
        ids=top_ids.values.topk(7,largest=False).indices
        keep=torch.cat([err.topk(11,largest=False).indices,ids*angles+top_ids.indices[ids]])
        idx=index[keep];angle=theta[keep];c=c[keep]
        # Resolve translation and yaw against measured colours and the predicted mask of frame zero.
        grid=coordinate(78,128,device)
        x=grid+loc
        label=image_at(ref,grid)
        for level,step in enumerate([.0022,.0015,.001,.0006,.0004]):
            rot=self.camera_pose(idx,angle,c)
            A=self.camera[:,:2].T*step
            d=torch.cat([A,torch.zeros_like(A[:1])],0)
            da=torch.tensor([0.,0.,1.],device=device)*step/.051
            sign=torch.tensor([-1.,1.],device=device)
            offsets=(sign[None,:,None]*d[:,None,:]).reshape(-1,3)
            increments=(sign[None,:]*da[:,None]).flatten()
            cc=torch.cat([c[:,None],c[:,None]+offsets[None]],1).flatten(0,1)
            tt=torch.cat([angle[:,None],angle[:,None]+increments[None]],1).flatten()
            group=idx.repeat_interleave(7)
            RR=self.camera_pose(group,tt,cc)
            z=self.render(group,cc,RR,x,68).reshape(len(c),7,-1,5)
            def residual(zv):
                a=zv[...,3:]
                return torch.cat([(zv[...,:3]-label[None,:,:3]*a)*label[None,:,4:5],.45*(a-label[None,:,4:5])],-1)
            error=residual(z[:,:,:,:4])
            jac=(error[:,1::2]-error[:,2::2])*(-.5)
            r=error[:,0]
            weight=(1.+r.abs()*9.).rsqrt()
            J=(jac*weight[:,None]).flatten(2)
            A=J@J.transpose(1,2)
            rhs=(J@(r*weight).flatten(1).unsqueeze(2)).squeeze(2)
            scale=A.diagonal(dim1=1,dim2=2)*.05+.008
            h=torch.linalg.solve(A+torch.diag_embed(scale),-rhs).clamp(-1.45,1.45)
            c=c+h@d
            angle=angle+h@da
        grid=coordinate(128,128,device);x=grid+loc
        R=self.camera_pose(idx,angle,c)
        obs=self.render(idx,c,R,x,80)
        error=self.matching(obs,image_at(ref,grid))
        j=error.argmin()
        return idx[j],c[j],R[j],obs[j].view(128,128,5),error[j]

