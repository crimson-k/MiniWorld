"""Decoder pyramid: a direct path from the forecast latents to the full-resolution scene.
The newest token is the exact one that produced the current four-frame block in C.
"""
from link_materials import LinkMaterials,conv,stage,stack,torch,nn,F
class StateEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix=nn.Sequential(conv(48*5,176,1),stage(176,3))
        def up(a,b):
            return nn.Sequential(conv(a,b*4,1),nn.PixelShuffle(2),stage(b,1))
        self.u8=up(176,96)
        self.u4=up(96,64)
        self.u2=up(64,48)
        self.mixins=nn.ModuleList([nn.Conv2d(a,b,1)for a,b in [(176,256),(96,144),(64,80),(48,48)]])
        for m in self.mixins:
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,z):
        stem,last,curr=z
        context=torch.cat([stem,last,curr,curr-last,curr-stem],1)
        f16=self.mix(context)
        f8=self.u8(f16)
        f4=self.u4(f8)
        f2=self.u2(f4)
        return [m(f)for m,f in zip(self.mixins,[f16,f8,f4,f2])]

class LatentLayers(LinkMaterials):
    def __init__(self):
        super().__init__(True)
        self.zpath=StateEncoder()
    def forward(self,x,first,cmd,prev,p0,pose,raw,tf,features):
        cov=raw[:,3:4]
        z=(raw[:,4:5]+raw[:,5:6]*256)*(255./32768.)
        depth=((z-.6)*3.).clamp(-1.,1.)*cov
        shade=(2.*raw[:,:3]-1)*cov
        gap=(pose[:,2,None,None,None]-z)*20.
        inputs=stack(shade,cov,depth,raw[:,6:],gap.clamp(-1.,1.)*cov)
        b=len(first)
        grid,feat=self.view_samples(first,p0,pose)
        # Generate a foreground/robot draft. The true location, a mesh of the target, and GT are never used.
        arm=self.lighting(raw,tf)
        xyz=(feat[:,:24]+1.).reshape(b,4,6,240,320)*.5
        q=xyz[:,3:4]
        density=q.mean(2)
        colour=(xyz[:,:3]*q).sum(2)/q.sum(2).clamp_min(.1)
        clear=F.avg_pool2d(p0,7,1,3).clamp(0.,1.)
        bg=first+clear*(.915-first)
        obj=bg+density*(colour-bg)
        approx=obj+cov*(arm-obj)
        if not self.video:
            x,prev=approx,approx
        t=x.new_zeros((b,1,1,1))
        p=(cmd[:,3:]!=0).float()
        code=torch.cat([t,t,t,1.-t],1).expand(-1,-1,*x.shape[-2:])
        ft=stack(x,first,cmd,prev,x,x*0.,(first-x)*3,(x-prev)*6,code,p,self.coords.expand(b,-1,-1,-1))
        prior=stack(approx,colour,density,arm*cov,clear,first-approx,raw[:,6:8])
        a=self.l0(ft)+self.guide(feat)+self.facing(inputs)+self.priors(prior)
        if features is not None:
            f16,f8,f4,f2=self.zpath(features)
            a=a+f2;low=self.l1(a)+f4;mid=self.l2(low)+f8;bottom=self.l3(mid)+f16
        else:
            low=self.l1(a);mid=self.l2(low);bottom=self.l3(mid)
        def up(f,g):return stack(F.interpolate(f,scale_factor=2,mode='nearest'),g)
        h=self.d0(up(self.d1(up(self.d2(up(bottom,mid)),low)),a))
        q=F.pixel_shuffle(self.read(h).float(),2)
        dist=F.avg_pool2d((x-first).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)
        keep=(q[:,3:4]+.25-22.*dist).sigmoid()
        update=(first-x)*keep+.083*q[:,:3]
        detail=F.pixel_unshuffle(stack(x,update,x*0.,prev-x,keep*(first-x)),2)
        delta=F.pixel_shuffle(self.detail(stack(h,detail)).float(),2)
        direct=x+update+.042*delta
        m=self.surface(stack(h,a)).float()
        # Interpolate estimated depths then learn a subpixel registration correction.
        base=(grid*m[:,:6].softmax(1)[...,None]).sum(1)
        off=11*m[:,6:8].tanh()
        uv=base+off.permute(0,2,3,1)/self.centre
        warp=F.grid_sample(stack(first,p0),uv,mode='bilinear',align_corners=False)
        warped=warp[:,:3]
        light=self.light(stack(h,F.pixel_unshuffle(stack(x,direct,warped,warp[:,3:],m[:,8:10]),2))).float()
        alpha=(light[:,3:]+m[:,9:10]-1.5).sigmoid()*q[:,4:5].sigmoid()*m[:,8:9].sigmoid()*warp[:,3:]
        out=direct+alpha*(warped-direct)+.055*light[:,:3]
        # The last residual is restricted to the robot neighbourhood. Foreground ordering remains learned.
        detail=stack(inputs,x,out,q[:,4:6].sigmoid())
        sh=self.shading(stack(h,F.pixel_unshuffle(detail,2))).float()
        near=F.max_pool2d(cov,11,1,5)
        relit=out+near*(.085*sh[:,:3]+.04*sh[:,3:4]*shade)
        seg=q[:,4:6]+sh[:,4:]*near
        vis=seg[:,0:1].sigmoid()
        signal=stack(relit,warp[:,:3],arm*cov,approx,cov,vis,seg[:,1:].sigmoid(),alpha,raw[:,7:])
        out=self.render_final(stack(h,F.pixel_unshuffle(signal,2))).float()
        lit=arm+.065*out[:,4:7]
        certainty=(out[:,3:4]-(2.2 if self.video else .8)).sigmoid()
        y=relit+.045*out[:,:3]+(lit-relit)*certainty*cov*(1.-vis)
        return y,seg,uv,off,m[:,8:9],warped,alpha,arm

