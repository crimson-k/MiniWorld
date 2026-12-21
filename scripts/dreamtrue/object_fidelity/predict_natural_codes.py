"""Restricted, deterministic reconstruction of sharp detail from the first observation
and a generated frame. An optional temporal read is aligned by the inferred rigid motion.
Neither labels nor any evaluator representation is consumed at inference.
"""
from natural_detail_codes import *
from video_patch_motion import gridread,LocalDecoder
def teacher_load():
    pack=torch.load(root/'fsqAtoms5000.pt',map_location='cpu',weights_only=False)
    from rgb_io import rows,key
    assert set(pack['keys'])==set(map(key,rows('fit')))
    model=DetailCodes().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(pack['model'])
    return model.eval().requires_grad_(False)
class ForecastCodes(nn.Module):
    transfer=LocalDecoder.transfer
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.stamps=(0,1,4)if mode=='track'else(0,)
        t=torch.arange(128)
        self.register_buffer('px',torch.stack(torch.broadcast_tensors(t[None],t[:,None]),2).float())
        self.register_buffer('levels',torch.arange(-2,3).float()[:,None,None,None])
        self.cache=nn.Sequential(nn.PixelUnshuffle(2),conv((5+6+6)*4,56,1),stage(56,2))
        self.start=nn.Sequential(nn.PixelUnshuffle(2),conv((27+6+6+2)*4,96,1),stage(96,2))
        self.coarse=nn.Sequential(conv(152,112,1),stage(112,2),conv(112,128,3,2),stage(128,2))
        self.fuse=nn.Sequential(conv(128,160,3,2),stage(160,2),conv(160,160,3,2),stage(160,2),
            nn.Conv2d(160,96*16,3,padding=1),nn.PixelShuffle(4))
        # The residual logits are anchored to descriptors extracted from the forecast and a
        # first-view warp. Confidence selects soft vs concentrated reconstructions.
        self.center=nn.Sequential(conv(128+96+32,160,1),stage(160,2))
        self.logits=nn.Conv2d(160,5*16,3,padding=1)
        self.texture=nn.Sequential(nn.Conv2d(160,80*4,3,padding=1),nn.PixelShuffle(2))
        self.paint=nn.Sequential(conv(152+80,96,1),stage(96,3),nn.Conv2d(96,11*4,3,padding=1),nn.PixelShuffle(2))
        self.paint[-2].weight.data.mul_(.05)
        self.paint[-2].bias.data.zero_()
    def forward(self,codec,x,uv,ref,origin,pose,top,tf):
        now=x[:,0]
        img=now[:,:3]
        sample=F.grid_sample(ref.float(),(uv-63.5)/64.,mode='bicubic',align_corners=False).clamp(0.,1.)
        source=sample[:,:3]
        prev=img
        older=img
        if len(self.stamps)>1:
            with torch.autocast('cuda',enabled=False):
                grid=self.transfer(x,pose,origin,tf)
            prev=gridread(x[:,1,:3],grid[:,0,:,:,0])
            older=gridread(x[:,2,:3],grid[:,1,:,:,0])
        h=self.start(cat(now,high(img),high(now[:,5:8]),self.px.permute(2,0,1)[None].expand(len(x),-1,-1,-1)/64.-1.))
        v=self.cache(cat(sample,high(source),prev-img,older-img))
        layer=cat(h,v)
        b=self.coarse(layer)
        with torch.no_grad():
            q,t=codec.encode(torch.cat([img,source])).chunk(2)
        latent=self.center(cat(b,self.fuse(b),q*.5,t*.5))
        p=self.logits(latent).float().unflatten(1,(5,16))
        r=self.paint(cat(layer,self.texture(latent))).float()
        logit=p-1.75*(q[:,None]-self.levels).abs()
        temperature=.39 if self.mode=='crisp'else .82
        post=(logit/temperature).softmax(1)
        z=(self.levels*post).sum(1)
        extrap=img+.075*r[:,0:3]
        y=low(extrap)
        coarse=codec.generate(z,y)
        visibility=now[:,3:4]
        edge=sample[:,3:4]*visibility*now[:,19:20]
        donor=sharp(source)*edge*r[:,3:6].tanh()
        detail=sharp(img)*r[:,6:9].tanh()
        direct=extrap+.74*donor+.72*detail
        alpha=torch.sigmoid(r[:,9:10]+(-.35 if self.mode!='strict'else 1.2))
        rec=torch.lerp(direct,coarse,alpha)
        gate=(F.max_pool2d(now[:,4:5],13,1,6)+.52*F.max_pool2d(now[:,11:12],7,1,3)).clamp(0.,1.)
        taper=(1.-(self.px-63.5).abs().amax(-1)/64.).mul(5.).clamp_(0.,1.)
        weight=gate*taper[None,None]
        out=img+(rec-img)*weight
        return out,coarse,logit,alpha,extrap

