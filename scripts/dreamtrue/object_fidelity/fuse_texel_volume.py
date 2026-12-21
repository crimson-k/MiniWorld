"""Fuse an independently estimated object volume into the camera frame, conditioned on predicted occlusion."""
from texel_volume import CameraVolume
from texel_canonical import *
from surface_patches import root
from rgb_io import rows,key
def read_volume(tag,pilot=False):
    d=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert not(set(d['keys'])&set(map(key,rows('dev')+rows('test'))))
    if not pilot:assert set(d['keys'])==set(map(key,rows('fit')))
    net=CameraVolume().to(memory_format=torch.channels_last,device='cuda').eval().requires_grad_(False)
    net.load_state_dict(d['model'])
    return net
class VolumeFusion(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        # Segmentation, texture and rendered side information are read at local image coordinates.
        self.read=reduce(27+2+3,56)
        self.scene=reduce(3+1+12+1+3+2,56)
        self.mix=nn.Sequential(conv(112,80,3,2),stage(80,2))
        self.compact=nn.Sequential(conv(80,128,3,2),stage(128,3),lift(128,80))
        self.match=nn.Sequential(conv(160,96,1),stage(96,2),lift(96,64))
        self.predict=nn.Sequential(conv(64+56+56,96,1),stage(96,2),nn.Conv2d(96,4*9,3,padding=1),nn.PixelShuffle(2))
        self.decode=nn.Sequential(conv(64+56+56+4*23,96,1),stage(96,4),nn.Conv2d(96,4*10,3,padding=1),nn.PixelShuffle(2))
        for q in [self.decode[-2],self.predict[-2]]:
            q.weight.data.mul_(.04)
            nn.init.zeros_(q.bias)
        t=(torch.arange(128,dtype=torch.float)+.5)/64.-1.
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(t[None,:],t[:,None]),2)[None],persistent=False)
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
        return result,seg,warped,estimate,alpha,disp

