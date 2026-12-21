"""Learn an articulated appearance field on robot parts in their own coordinates.
Geometry and frame poses are forecasts obtained from the commanded arm and a
causal servo estimator. No target object asset or measured hand state is used.
"""
from video_patch_motion import cat,smooth,sharp,high,conv,stage,nn,F,torch
from temporal_material import tensor_transforms
import numpy as np
from servo_fields import FK
def bounds():
    # ONLY the shared arm meshes. The network has no data-set of scene assets.
    vertices=np.load(FK.parent/'tri.npy')
    extent=[]
    for j in range(20):
        u=vertices[vertices[:,15]==j,:9].reshape(-1,3)
        extent.append([u.min(0)-.002,u.max(0)+.002])
    return torch.tensor(np.array(extent),dtype=torch.float)
class LinkField(nn.Module):
    def __init__(self,use_grid=True):
        super().__init__()
        self.use_grid=use_grid
        self.register_buffer('extent',bounds())
        ii=torch.arange(128)
        self.register_buffer('uv',torch.stack(torch.broadcast_tensors(ii[None],ii[:,None]),-1).float())
        self.lookup=nn.Parameter(torch.randn(3,8,10*88,88)*.04)
        self.register_buffer('basis',torch.eye(10))
        self.transfer=nn.Sequential(conv(3*8+18+12+10+3,72,1),conv(72,56,1),conv(56,40,1))
        self.coat=nn.Sequential(conv(40,32,1),nn.Conv2d(32,3,1))
        self.vision=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(27+6+5+6+2),72,1),stage(72,2))
        self.self_model=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(40+3+1),80,1),stage(80,2))
        self.io=nn.Sequential(conv(152,96,1),stage(96,2),conv(96,128,3,2),stage(128,2))
        self.ambient=nn.Sequential(conv(128,144,3,2),stage(144,2),nn.Conv2d(144,128*4,3,padding=1),nn.PixelShuffle(2))
        self.up=nn.Sequential(conv(256,144,1),stage(144,2),nn.Conv2d(144,80*4,3,padding=1),nn.PixelShuffle(2))
        self.mix=nn.Sequential(conv(152+80,96,1),stage(96,2),nn.Conv2d(96,4*16,3,padding=1),nn.PixelShuffle(2))
        self.mix[-2].weight.data.mul_(.07);self.mix[-2].bias.data.zero_()
        self.mode='atlas' if use_grid else 'learned'
    def fields(self,raw,q,tf):
        with torch.autocast('cuda',enabled=False):
            cov=raw[:,3:4]
            depth=(raw[:,4]+raw[:,5]*256)*(255./32768.)
            approx=raw[:,6]*255./12.
            part=approx.round().long().clamp_(0,19)
            hand=part.remainder(10)
            valid=(approx-part).abs().lt(.015).float()
            frames=tensor_transforms(tf)[torch.arange(len(raw),device=q.device)[:,None,None],part]
            xy=self.uv+q[:,None,None]-q.new_tensor([159.5,119.5])
            ray=torch.cat([xy/358.64218,torch.ones_like(xy[...,:1])],3)
            point=ray*depth[...,None]
            loc=((point-frames[...,3])[...,None,:]@frames[...,:3])[...,0,:]
            normal=raw[:,:3].permute(0,2,3,1)*2.-1.
            local=(normal[...,None,:]@frames[...,:3])[...,0,:]
            box=self.extent[part];pos=2.*(loc-box[...,0,:])/(box[...,1,:]-box[...,0,:])-1.
            basis=self.basis[hand];inside=pos.abs().amax(3).le(1.15)
            pos=pos.clamp(-1.,1.)
            layer=torch.stack([pos[...,[0,1]],pos[...,[1,2]],pos[...,[2,0]]],0)
            layer=layer*.944
            layer[...,1]=((layer[...,1]+1.+hand[None]*2.)/10.-1.)
            texel=F.grid_sample(self.lookup,layer.flatten(1,2),align_corners=False,padding_mode='border')
            data=texel.unflatten(2,(len(raw),128)).permute(2,0,1,3,4).flatten(1,2)
            trust=inside.float()*valid
            data=data*trust[:,None]*float(self.use_grid)
            side=(part>=10).float()
            theta=loc*(2.*torch.pi/.04)
            state=torch.stack([valid,side,inside.float()],-1)
            physical=torch.cat([loc*6.,normal,local,point,pos,ray,theta.sin(),theta.cos(),(theta*3.).sin(),(theta*3.).cos(),basis,state],3)
            cond=cat(data,physical.permute(0,3,1,2))*cov
        signal=self.transfer(cond)
        return signal*cov,self.coat(signal).float().sigmoid()
    def forward(self,obs,uv,ref,origin,tf):
        src=obs[:,:3]
        raw=obs[:,8:16]
        cov=raw[:,3:4]
        ch,preview=self.fields(raw,origin,tf)
        surface=F.grid_sample(ref,(uv-63.5)/64.,align_corners=False,mode='bicubic').clamp(0.,1.)
        f=self.vision(cat(obs,high(src),surface,high(surface[:,:3]),self.uv.permute(2,0,1)[None].expand(len(src),-1,-1,-1)/64.-1.))
        k=self.self_model(cat(ch,cov*preview,cov))
        a=cat(f,k)
        b=self.io(a)
        c=self.up(cat(b,self.ambient(b)))
        v=self.mix(cat(a,c)).float()
        mask=obs[:,3:5]
        vicinity=F.max_pool2d(cov,13,1,6)
        visible=mask[:,:1]
        alpha=cov*(1.-visible)*torch.sigmoid(v[:,3:4]-2.)
        raw_arm=preview+.14*v[:,:3]
        y=src+.060*v[:,4:7]+sharp(src)*.6*v[:,7:10].tanh()
        donor=surface[:,:3]
        y=y+.58*visible*surface[:,3:4]*obs[:,19:20]*v[:,10:13].tanh()*sharp(donor)
        light=raw_arm+.04*v[:,13:]
        result=torch.lerp(y,light,alpha)
        weight=(1.-(self.uv-63.5).abs().amax(-1)/64.).mul(4.).clamp(0.,1.)
        zone=vicinity if self.mode=='light' else torch.maximum(vicinity,F.max_pool2d(mask[:,1:2],7,1,3))
        out=src+(result-src)*(zone[:,0]*weight)[:,None]
        return out,light,preview,alpha

