"""Learned screen-space shading. No simulator object catalogue or future labels at inference.
A foreground feature field indexed by initial photographic resemblance is projected
using the current *predicted* pose. The local renderer estimates occlusions and disocclusions.
"""
from texel_canonical import cat,chw,hwc,gradients,project,reduce,lift,avg,nn,torch,F
from pose_correspondences import coordinate,location,uvmap
from net import conv,stage
from surface_patches import root
def warp(ref,grid):
    return project(ref,(grid-63.5)/64.,'bicubic').clamp(0.,1.)
def geometry(draw,origin,p,basis,extent,top):
    a=draw[:,3:4].clamp(0.,1.)
    y=draw[:,4:]
    t,q,r=location(p)
    d=torch.where(a>.03,y/a.clamp_min(.03),t[:,2:,None,None])
    uv=coordinate(128,128,origin.device)[None]+origin[:,None]
    ray=torch.cat([(uv-uv.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(uv[:,:,:1])],2)
    loc=(ray*d.flatten(2).transpose(1,2)-t[:,None])@r
    object_point=loc@basis
    low,high=extent[:,0:1],extent[:,1:]
    pos=2.*(object_point-low)/(high-low).clamp_min(.004)-1.
    dst=uvmap(loc+q[:,None])-top[:,None]
    return pos.reshape(-1,128,128,3).clamp(-1.3,1.3),dst.reshape(-1,128,128,2),d,r@basis
class SurfaceMaterial(nn.Module):
    def __init__(self,mode,rank=8):
        super().__init__()
        self.mode=mode
        st=torch.load(root/'softPhotos_prior.pt',weights_only=False,map_location='cpu')
        self.register_buffer('limits',st['bounds'].float())
        n=len(self.limits)
        # Three coordinate planes plus a shared image shader. Entries are learned, not textures from assets.
        self.grid=nn.Parameter(.026*torch.randn(n,3*rank,96,96))
        self.image=reduce(27+6+2,56)
        self.geometry=reduce(rank*3+3+2+1+3+5+2+2+1,64)
        self.context=nn.Sequential(nn.Linear(16+9+2,96),nn.SiLU(),nn.Linear(96,96))
        self.down=nn.Sequential(conv(120,96,3,2),stage(96,2))
        self.zoom=nn.Sequential(conv(96,144,3,2),stage(144,2),lift(144,96))
        self.up=nn.Sequential(conv(192,112,1),stage(112,1),lift(112,88))
        self.flow=nn.Sequential(conv(208,96,1),stage(96,2),nn.Conv2d(96,4*10,3,padding=1),nn.PixelShuffle(2))
        self.head=nn.Sequential(conv(208+4*26,112,1),stage(112,3),nn.Conv2d(112,4*17,3,padding=1),nn.PixelShuffle(2))
        self.register_buffer('axis',(coordinate(128,128,'cpu')-63.5).view(1,128,128,2)/64.,persistent=False)
        for m in [self.flow,self.head]:
            m[-2].weight.data.mul_(.04);m[-2].bias.data.zero_()
    def gather(self,code,p):
        tex=self.grid[code].reshape(len(code)*3,-1,96,96)
        uv=torch.stack([p[...,[0,1]],p[...,[0,2]],p[...,[1,2]]],1)
        q=F.grid_sample(tex,uv.flatten(0,1),align_corners=True,padding_mode='border')
        return q.view(len(code),-1,128,128)
    def forward(self,x,flow,origin,pose,ref,top,render,code,basis,quality):
        with torch.autocast('cuda',enabled=False):
            idx=code.long()
            loc,source,z,view=geometry(render,origin,pose,basis,self.limits[idx],top)
            front=render[:,3:4]
            tone=render[:,:3]+.8*(1.-front)
            uv0=flow+(source-flow)*hwc(front)
            base=warp(ref,uv0)
            material=self.gather(idx,loc)*front
            if self.mode=='plain':material=material*0.
            arm_z=(x[:,12:13]+256.*x[:,13:14])*(255./32768.)
            occlude=x[:,11:12]*torch.sigmoid(150.*(z-arm_z))
            depth=(z-pose[:,2:3,None,None])*9.
            axis=chw(self.axis).expand(len(x),-1,-1,-1)
            rgb=x[:,:3]
            data=cat(2.*x-1.,gradients(rgb)*6.,rgb-x[:,5:8],axis)
            field=cat(material,2.*tone-1.,front,occlude,depth,front*chw(loc),base,chw((uv0-63.5)/64.).clamp(-1.5,1.5),axis,front-occlude)
            info=cat(pose[:,:16],view.flatten(1),quality[:,None],pose[:,16:17])
        im=self.image(data)
        gf=self.geometry(field)
        pooled=self.down(cat(im,gf))+self.context(info)[:,:,None,None]
        features=cat(self.up(cat(pooled,self.zoom(pooled))),im,gf)
        correction=self.flow(features).float()
        mask=correction[:,0:2]+x[:,3:5].clamp(.015,.985).logit()
        visible=mask[:,0:1].sigmoid()
        blend=(correction[:,2:3]+1.).sigmoid()*front
        u=flow+(source-flow)*hwc(blend)+hwc(3.*correction[:,3:5].tanh())
        donor=warp(ref,u)
        # Learn shared relighting, including colour changes on contact with the robot.
        sample=donor[:,:3]
        lit=sample+avg(correction[:,5:8],7)*.12
        second=cat(donor,lit,rgb,visible,front,tone,gradients(lit)*5.,gradients(rgb)*5.,(tone-rgb)*front,occlude)
        y=self.head(cat(features,F.pixel_unshuffle(second,2))).float()
        restore=rgb+.11*y[:,:3]+.55*y[:,3:6].tanh()*gradients(rgb)
        relit=lit+.085*y[:,6:9]+.5*y[:,9:12].tanh()*gradients(lit)
        field_rgb=tone+.21*y[:,12:15]
        weights=cat(y[:,15:16],y[:,16:]+.5,correction[:,8:9]-1.1).softmax(1)
        donor_weight=weights[:,1:2]*visible*donor[:,4:]
        draw_weight=weights[:,2:]*visible*front
        blended=restore+donor_weight*(relit-restore)+draw_weight*(field_rgb-restore)
        support=F.max_pool2d(torch.maximum(mask[:,1:].sigmoid(),x[:,4:5]),17,1,8)
        falloff=((1.-axis.abs().amax(1,True))*8.).clamp(0,1)
        out=rgb+support*falloff*(blended-rgb)
        return out,mask,u,relit,restore,field_rgb,donor_weight,draw_weight

