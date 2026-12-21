"""Stereo from predicted pose without observing the future.
Evaluate per-ray depth alternatives against the first observation, then transport valid detail.
"""
from texel_frequency import DetailTransport,bands
from texel_canonical import *
class MatchSurface(DetailTransport):
    def __init__(self,mode):
        super().__init__(mode)
        self.D=29
        self.register_buffer('z_offset',torch.linspace(-.164,.164,self.D)[None,:,None,None],persistent=False)
        self.correlate=nn.Sequential(conv(self.D*6,80,1),stage(80,2))
        self.observation=reduce(27+3+1+3+1+2+2,64)
        self.low=nn.Sequential(conv(144,128,3,2),stage(128,3),conv(128,128,3,2),stage(128,2),lift(128,112),lift(112,64))
        self.find=nn.Sequential(conv(208,96,1),stage(96,2),nn.Conv2d(96,self.D+4*8,3,padding=1))
        self.recover=nn.Sequential(conv(208+4*34,96,1),stage(96,3),nn.Conv2d(96,4*14,3,padding=1),nn.PixelShuffle(2))
        self.find[-1].weight.data.mul_(.06);self.find[-1].bias.data.zero_()
        self.recover[-2].weight.data.mul_(.07);self.recover[-2].bias.data.zero_()
    def line(self,pose,origin,top):
        p,q,r,_=pose.split((3,3,9,1),1)
        r=r.reshape(-1,3,3)
        centre=p.new_tensor([160.,120.])
        grid=(self.grid+1)*64.-.5+origin[:,None,None]
        ray=cat(chw((grid-centre)/358.64218),torch.ones_like(grid[...,:1]).permute(0,3,1,2))
        local=torch.bmm(ray.flatten(2).transpose(1,2),r).view(-1,128,128,3)
        delta=q-(p[:,None]@r).squeeze(1)
        offset=centre-top
        return local,delta[:,None,None],offset[:,None,None]
    def project_first(self,xyz,heading):
        return 358.64218*xyz[...,:2]/xyz[...,2:].clamp_min(.14)+heading
    @torch.no_grad()
    def correspondence(self,img,ref,flow,geo,rays,pose):
        # Per-ray costs. An independent visibility head suppresses absent correspondences.
        col,ell,_,dep=geo
        b=len(img)
        low=lambda a:F.avg_pool2d(a,2)
        vec,base,head=rays
        vec=hwc(low(chw(vec)))
        zs=(pose[:,2,None,None,None]+self.z_offset)[...,None]
        pts=zs*vec[:,None]+base[:,None]
        grid=self.project_first(pts,head[:,None])
        src=cat(ref[:,:3],ref[:,4:5],gradients(ref[:,:3]))
        inp=(grid+.5)/64.-1.
        pix=project(src,inp.flatten(1,2)).reshape(b,7,self.D,64,64)
        def gap(t):
            return (pix[:,:3]-low(t)[:,:,None]).abs().mean(1)
        photo=gap(img[:,:3]); pred=gap(col)
        grad=(pix[:,4:]-low(gradients(img[:,:3]))[:,:,None]).abs().mean(1)
        prior=(grid-hwc(low(chw(flow)))[:,None]).norm(dim=-1)
        term=(low(dep)-self.z_offset).abs()
        missing=1.-pix[:,3]
        match=cat(photo*4.,pred*3.,grad*6.,missing,(prior/9.).clamp_max(1.8),term*6.)
        c=2.3*photo+.55*pred+.35*grad+.07*prior.clamp_max(4.)+.6*missing+.2*term
        cost=avg(c,3)*-5.
        return match,cost
    def forward(self,geo,images,flow,origin,pose,ref,top):
        draft,seg,warped,estimate,alpha,disp=super().forward(geo,images,flow,origin,pose,ref,top)
        col,ell,_,dep=geo
        with torch.autocast('cuda',enabled=False):
            rays=self.line(pose,origin,top)
            match,cost=self.correspondence(images,ref,flow,geo,rays,pose)
        vol=self.correlate(match)
        camera=self.observation(cat(images*2.-1.,draft*2.-1.,dep*6.,col*2.-1.,ell.sigmoid(),seg.sigmoid(),chw(flow/64.-1.).clamp(-1.,1.)))
        hist=cat(vol,camera)
        feat=cat(hist,self.low(hist))
        z=self.find(feat).float()
        score=z[:,:self.D]+cost
        params=F.pixel_shuffle(z[:,self.D:],2)
        diff=torch.softmax(score,1)
        depth=F.interpolate((diff*self.z_offset).sum(1,True),scale_factor=2,mode='bilinear',align_corners=False)
        depth=depth+.014*params[:,:1].tanh()+pose[:,2,None,None,None]
        with torch.autocast('cuda',enabled=False):
            vec,base,head=rays
            uv=self.project_first(vec*hwc(depth)+base,head)
            uv=uv+2.65*hwc(params[:,1:3].tanh())
            candidate=project(cat(ref[:,:3],ref[:,4:5]),(uv+.5)/64.-1.,'bicubic').clamp(0.,1.)
        photo=candidate[:,:3]
        guide=params[:,3:4]+.5
        mask=(seg+params[:,4:6]).sigmoid()
        conf=guide.sigmoid()*candidate[:,3:4]*mask[:,:1]
        d=cat(draft,photo,warped[:,:3],candidate[:,3:],bands(photo),bands(draft),bands(warped[:,:3]),mask,conf,images[:,11:12],params[:,6:])
        residual=self.recover(cat(feat,F.pixel_unshuffle(d,2))).float()
        valid=F.max_pool2d(mask[:,1:2],11,1,5)
        edge=((1.-self.grid.abs().amax(-1))*6.).clamp(0.,1.)[:,None]
        offset=(residual[:,3:4]-1.65).sigmoid()*conf
        mixture=draft+(photo-draft)*offset
        d1=gradients(draft);d2=gradients(photo);d3=gradients(warped[:,:3])
        out=mixture+(.054*residual[:,:3]+.8*residual[:,4:7].tanh()*conf*d2+
                     .85*residual[:,7:10].tanh()*d1+.6*mask[:,:1]*residual[:,10:13].tanh()*d3)
        out=draft+valid*edge*(out-draft)
        if self.training:self.diagnostics=(uv+top[:,None,None],photo,guide)
        return out,seg+params[:,4:6],warped,estimate,alpha,disp

