"""Appearance transport conditioned on a measured first-view surface and a predicted image.
Causal at the forecasting layer. The task, trajectory ID, future images, true coordinates
and object identifiers cannot be provided to the forward function.
"""
from projected_cloud import *
from torch import nn
class ProjectedTexture(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.obs=reduce(27+3+3+2,56)
        self.splat=reduce(18+1+3+3+1,56)
        self.encoder=nn.Sequential(conv(112,80,3,2),stage(80,2),conv(80,128,3,2),stage(128,2))
        self.scene=nn.Sequential(conv(128,144,3,2),stage(144,1),lift(144,112))
        self.decode=nn.Sequential(conv(112+128,96),stage(96,1),lift(96,88),lift(88,64))
        self.adjust=nn.Sequential(conv(64+56+56,80,1),stage(80,2),nn.Conv2d(80,4*16,3,padding=1),nn.PixelShuffle(2))
        self.radiance=nn.Sequential(conv(4*32+176,96,1),stage(96,3),nn.Conv2d(96,4*15,3,padding=1),nn.PixelShuffle(2))
        for h in [self.adjust,self.radiance]:h[-2].weight.data.mul_(.045);h[-2].bias.data.zero_()
    def forward(self,material,x,flow,origin,pose,ref,top):
        frame=x[:,:3]
        seg0=x[:,3:5].clamp(.0005,.9995)
        grid=local_axis(x)
        surf,mass=material
        rough=surf[:,:3].clamp(0.,1.)
        projected=surf[:,3:5]-top[:,:,None,None]
        depth=surf[:,14:15]
        raw=x[:,8:16]
        robot=(raw[:,4:5]+256.*raw[:,5:6])*(255./32768.)
        gap=((robot-pose[:,2,None,None,None]-depth)*20.).clamp(-1.,1.)*raw[:,3:4]
        ctx=cat(rough,((projected-63.5)/64.).clamp(-2.,2.),surf[:,5:14],depth*6.,surf[:,15:])
        visible=self.splat(cat(ctx*mass,mass,(rough-frame)*mass,gradients(rough)*5.*mass,gap))
        static=self.obs(cat(2.*x-1.,gradients(frame)*7.,frame-x[:,5:8],chw(grid).expand(len(x),-1,-1,-1)))
        enc=self.encoder(cat(visible,static))
        feat=cat(self.decode(cat(enc,self.scene(enc))),visible,static)
        st=self.adjust(feat).float()
        masks=seg0.logit()+st[:,:2]
        sourceweight=mass*(st[:,2:3]+1.6).sigmoid()
        baseline=chw(flow)+sourceweight*(projected-chw(flow))
        uv=hwc(baseline+2.7*st[:,3:5].tanh())
        donor=project(cat(ref[:,:3],ref[:,4:]),(uv+.5)/64.-1.,'bicubic').clamp(0,1)
        sourcecolour=donor[:,:3]
        relight=avg(st[:,5:8],7)*.080
        shade=avg(st[:,8:11],7).tanh()*.5
        illuminated=sourcecolour+relight+shade*(sourcecolour-.5)
        candidate=cat(donor,illuminated,rough,frame,masks.sigmoid(),mass,gradients(frame)*5.,gradients(illuminated)*5.,
            (rough-frame)*mass,st[:,11:],gap,sourceweight)
        y=self.radiance(cat(feat,F.pixel_unshuffle(candidate,2))).float()
        # Two routes: exposed first-observation colour, or generated content in disoccluded zones.
        synth=frame+.092*y[:,:3]+.45*y[:,3:6].tanh()*gradients(frame)
        corrected=illuminated+avg(y[:,6:9],5)*.085+.56*y[:,9:12].tanh()*gradients(illuminated)
        support=(st[:,11:12]+y[:,12:13]).sigmoid()*donor[:,3:4]
        quality=y[:,13:14]
        ownership=masks[:,:1].sigmoid()
        alpha=(quality+.5).sigmoid()*support*ownership
        combined=synth+alpha*(corrected-synth)
        extent=F.max_pool2d(masks[:,1:].sigmoid(),13,1,6)
        edge=((1.-grid.abs().amax(3))[:,None]*7.).clamp(0,1)
        result=frame+extent*edge*(combined-frame)
        return result,masks,uv,corrected,synth,support,quality,alpha
@torch.no_grad()
def surface_projection(frozen,inputs):
    x,flow,c,m,ref,top=inputs
    code=frozen.encode(ref,top,m[:,3:6])
    rendered,opacity=frozen.project(code,c,m)
    with torch.autocast('cuda',enabled=False):
        photo,conf,offset,coef=align_donor(x,rendered,opacity,iterations=5)
    return photo,conf

