"""Recover high-frequency details by sampling registered appearance rather than sharpening the whole image.
The first observation, the geometry-conditioned forecast and learned object field are the only sources.
"""
from fuse_texel_volume import *
def bands(image):
    lo=avg(avg(image,3),3)
    mid=avg(avg(image,5),5)
    return cat((image-lo)*6.,(lo-mid)*9.)
class DetailTransport(VolumeFusion):
    def __init__(self,kind):
        super().__init__(kind)
        self.writeback=nn.Sequential(conv(64+56*2+31*4,96,1),stage(96,3),nn.Conv2d(96,4*14,3,padding=1),nn.PixelShuffle(2))
        self.writeback[-2].weight.data.mul_(.05)
        nn.init.zeros_(self.writeback[-2].bias)
        self.mask_refine=nn.Sequential(conv(64+56*2,64,1),stage(64,2),nn.Conv2d(64,4*3,3,padding=1),nn.PixelShuffle(2))
        self.mask_refine[-2].weight.data.mul_(.04);nn.init.zeros_(self.mask_refine[-2].bias)
    def forward(self,evidence,images,flow,origin,pose,ref,top):
        colour,full,features,depth,*_=evidence
        x=images[:,:3]
        geo=full.clamp(-12.,12.).sigmoid()
        p=images[:,3:5].clamp(.001,.999)
        cmd=images[:,8:16]
        hand_z=(cmd[:,4:5]+cmd[:,5:6]*256.)*(255./32768.)
        dist=pose[:,2,None,None,None]+depth
        front=(20.*(hand_z-dist)).clamp(-1,1)*cmd[:,3:4]
        vol=cat((colour*2.-1.)*geo,geo,features.tanh(),depth*6.,gradients(colour)*6.,front,cmd[:,3:4])
        if self.kind=='omit':vol=vol*0.;colour=images[:,16:19];geo=images[:,19:20]
        pos=chw(self.grid).expand(len(images),-1,-1,-1)
        original=self.read(cat(2.*images-1.,pos,gradients(x)*6.))
        context=self.scene(vol)
        a=self.mix(cat(original,context))
        b=self.match(cat(a,self.compact(a)))
        h=cat(original,b,context)
        z=self.predict(h).float()
        disp=.145*hwc(z[:,:2].tanh())
        warped=project(cat(colour,geo),self.grid+disp,'bicubic').clamp(0.,1.)
        seg=p.logit()+z[:,2:4]
        ownership=seg.sigmoid()
        guide=cat(x,gradients(x)*6.,warped,gradients(warped[:,:3])*6.,images[:,16:19],z[:,4:9],ownership)
        out=self.decode(cat(h,F.pixel_unshuffle(guide,2))).float()
        estimate=warped[:,:3]+.084*out[:,:3]
        alpha=ownership[:,:1]*(out[:,3:4]-2.15).sigmoid()*warped[:,3:]
        wall=F.max_pool2d(ownership[:,1:],21,1,10)
        edges=((1.-pos.abs().amax(1,keepdim=True))*6.).clamp(0.,1.)
        candidate=x+(.06+.94*wall)*(.058*out[:,4:7]+.026*cmd[:,3:4]*out[:,7:10])
        result=x+edges*(candidate-x+alpha*(estimate-candidate))
        # Candidate 1 transports visible surface colours from the initial observation.
        # Candidate 2 synthesizes disoccluded surfaces in the learned object coordinate system.
        shift=self.mask_refine(h).float()
        src_uv=(flow+.5+2.75*hwc(shift[:,:2].tanh()))/64.-1.
        src=cat(ref[:,:3],ref[:,4:5])
        donor=project(src,src_uv,'bicubic').clamp(0.,1.)
        source=donor[:,:3]
        trusted=donor[:,3:4]*(shift[:,2:3]+images[:,19:20]*2.-1.).sigmoid()
        shuttle=cat(bands(x),bands(estimate),bands(source),estimate-x,source-x,warped[:,3:],trusted,ownership,cmd[:,3:4],alpha,edges)
        w=self.writeback(cat(h,F.pixel_unshuffle(shuttle,2))).float()
        dec=ownership[:,:1]
        # The high-pass signal is transferred only after predicting coverage and visibility.
        v=torch.stack([trusted*dec,warped[:,3:]*dec,wall],1)
        srcs=torch.stack([source,estimate,x],1)
        weights=w[:,:3,None].sigmoid()*v
        detail=(srcs.flatten(0,1)-avg(srcs.flatten(0,1),3)).view_as(srcs)
        lift=(weights*w[:,3:12].reshape(-1,3,3,128,128).tanh()*detail).sum(1)
        blend=(w[:,12:13]-1.9).sigmoid()*trusted*dec
        result=result+edges*(.94*lift+blend*(source-result)+.018*w[:,13:]*wall)
        return result,seg,warped,estimate,alpha,disp

