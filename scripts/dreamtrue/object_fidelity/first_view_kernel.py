"""The scene prior predicts a map to the observed frame. Compose that map with
a deformable alignment field before sampling any high-frequency colour. The
old point colours and gate still control sites with no stable correspondence.
The new coordinate channels contain no annotations or future information.
"""
from moving_prior_inputs import project,jitter
from aligned_radiance import AlignedRadiance
from lit_robot_model import cat,high,sharp,conv,stage,nn,F,torch
def surface(splat,ctx,idx,group,origin,first,top,augment=False):
    p,which,basis,score=ctx
    with torch.autocast('cuda',enabled=False),torch.no_grad():
        t=p[idx]
        R=basis[group]
        if augment:t=jitter(t)
        v=t[:,6:15].reshape(-1,3,3)
        zmin=t[:,2,None,None,None]
        bed=splat(which[group],t[:,:3],v@R,origin)
        col,coverage,depth=bed
        d0=t[:,3:6]
        d0color,d0mask,d0depth=splat(which[group],d0,R,top)
        axis=torch.arange(128,device=p.device)
        grid=torch.stack(torch.broadcast_tensors(axis[None],axis[:,None]),-1)[None]
        cam=(origin[:,None,None]+grid-t.new_tensor([159.5,119.5]))/358.64218
        ray=torch.cat([cam,torch.ones_like(cam[...,:1])],3)
        xyz=ray*torch.where(coverage>.15,depth,zmin).permute(0,2,3,1)
        canonical=(xyz.flatten(1,2)-t[:,None,:3])@v+d0[:,None]
        xyz0=canonical.view_as(ray)
        coords=(project(xyz0)-top[:,None,None]-63.5)/64.
        source=F.grid_sample(torch.cat([first,d0color,d0mask,d0depth],1),coords,align_corners=False)
        observed=source[:,:5];rendered=source[:,5:8]
        weight=torch.exp(-(xyz0[...,2].unsqueeze(1)-source[:,9:]).abs()/.009)*source[:,8:9]
        valid=(coverage*observed[:,3:4]*weight).clamp(0.,1.)
        difference=(observed[:,:3]-rendered)*valid
        adjusted=(col+difference).clamp(0.,1.)
        energy=((depth-zmin)*8.).clamp(-1.,1.)
        trust=(1.-score[group].clamp(0.,1.))[:,None,None,None].expand_as(weight)
        # 3+1+1, 5,3,1,3,1
        out=torch.cat([col,coverage,energy,observed,rendered,valid,adjusted,trust],1)
    return torch.cat([out,coords.permute(0,3,1,2)],1)


class SingleWarp(AlignedRadiance):
    def __init__(self,mode):
        super().__init__('context')
        self.warp=mode
        if mode=='kernel':
            # Input consists of warped reference colours, the two visibility maps,
            # quantization phase, prediction, and the confidence of the existing gate.
            self.kernel=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(3+3+3+3+3+1+1+1+2+2+3),72,1),
                                      stage(72,2),nn.Conv2d(72,7*4,3,padding=1),nn.PixelShuffle(2))
            self.kernel[-2].weight.data.mul_(.03);nn.init.zeros_(self.kernel[-2].bias)
    def forward(self,x,base,mem,uv,ref):
        uvcoord=mem[:,18:20].float(); mem=mem[:,:18]
        with torch.autocast('cuda',enabled=False):
            first=F.grid_sample(ref,(uv-63.50)/64.,align_corners=False)
        baseFeat=self.embed(cat(x,base,high(base),first,high(first[:,:3])))
        source=self.colour(cat(mem,high(mem[:,:3])))
        mid=self.compare(cat(baseFeat,source))
        hidden=self.fine(cat(mid,self.context(mid)))
        adjust=self.align(cat(hidden,baseFeat,source)).float()
        with torch.autocast('cuda',enabled=False):
            flow=4.2*torch.tanh(adjust[:,:2])
            coords=(self.grid+flow.permute(0,2,3,1)-63.5)/64.
            aligned=F.grid_sample(mem,coords,align_corners=False)
            donor=aligned[:,:3]
            truth=aligned[:,14:17]
            rgb=base.float()
            mask=aligned[:,3:4]
            feat=cat(aligned,high(donor),rgb-donor,rgb-truth,adjust)
        texture=self.read(feat)
        out=self.enhance(cat(baseFeat,hidden,texture)).float()
        # Transfer can abstain over wrong geometry, novel materials or occlusions.
        visible=x[:,3:4]
        support=x[:,4:5]
        allow=mask*visible
        z=torch.sigmoid(out[:,:3]-1.3)*allow
        w=torch.sigmoid(out[:,3:6]-1.3)*allow*aligned[:,13:14]
        rgb=base+.055*out[:,6:9]+.62*sharp(base)*out[:,9:12].tanh()
        highres=out[:,12:15].tanh()*.66*sharp(donor)+out[:,15:18].tanh()*.51*sharp(truth)
        if self.mode=='frequency':
            residual=z*sharp(donor-base)+w*sharp(truth-base)+highres*allow
        else:
            residual=z*(donor-base)+w*(truth-base)+highres*allow
        rgb=rgb+residual
        away=(1.-(self.grid-63.5).abs().amax(-1)/64.).mul(5.).clamp(0.,1.)
        field=F.max_pool2d(support,15,1,7) if self.mode!='context' else torch.ones_like(support)
        # Interpolate coordinates and mask first, then use one lookup in native RGB.
        with torch.autocast('cuda',enabled=False):
            trusted=mem[:,13:14]
            interp=F.grid_sample(uvcoord*trusted,coords,align_corners=False)
            move=interp/aligned[:,13:14].clamp_min(.025)
            once=F.grid_sample(ref,move.permute(0,2,3,1),mode='bicubic',padding_mode='border',align_corners=False)
            fresh=once[:,:3].clamp(0.,1.)
            conf=allow*aligned[:,13:14]*once[:,3:4].clamp(0.,1.)
            old=aligned[:,5:8]
            delta=(fresh-old).clamp(-.16,.16)
            art=sharp(fresh)-sharp(old)
        if self.warp=='compose':
            rgb=rgb+conf*delta
        elif self.warp=='kernel':
            phase=(move*64.+63.5).remainder(1.)-.5
            feature=cat(rgb,base,fresh,old,donor,mask,visible,conf,phase,flow*.25,delta)
            h=self.kernel(feature).float()
            guide=h[:,:3].sigmoid()*conf
            rgb=rgb+guide*delta+conf*torch.tanh(h[:,3:6])*.8*art+conf*torch.tanh(h[:,6:7])*.045
        elif self.warp!='off':raise ValueError(self.warp)
        result=base+(rgb-base)*(field*away[:,None])
        return result,donor,mask,flow,adjust[:,2:3],out[:,18:]

