"""Causal, forecast-only correspondence for three different kinds of motion.
Track a tool element in the tool frame, a foreground texel in material coordinates,
or a fixed scene surface in the head-camera frame. No annotation input.
"""
from lit_robot_model import tensor_transforms,cat,sharp,high,torch,nn,conv,stage,F
from aligned_radiance import AlignedRadiance
def xyz(v,origin):
    return v[...,:2]/v[...,2:].clamp_min(.08)*358.64218+v.new_tensor([159.5,119.5])-origin[:,None,None]

@torch.no_grad()
def track_surface(grid,poses,tf,origin,aux,x):
    B,K=x.shape[0],x.shape[1]-1
    q=grid+origin[:,0,None,None]
    xy=(q-q.new_tensor([159.5,119.5]))/358.64218
    ray=torch.cat([xy,torch.ones_like(xy[...,:1])],3)
    # Robot points from the action-conditioned renderer.
    hand=x[:,0,8:16]
    depth=(hand[:,4]+hand[:,5]*256)*(255./32768.)
    part=(hand[:,6]*255./12.).round().long().clamp_(0,19)
    robot=tensor_transforms(tf.flatten(0,1)).unflatten(0,(B,K+1))
    mask_tool=(hand[:,3:4]>.515)&(depth[:,None]>.08)
    foreground=(x[:,0,3:4]>.5)|((x[:,0,4:5]>.37)&~mask_tool)
    select_tool=(mask_tool&~foreground).permute(0,2,3,1)
    select_obj=foreground.permute(0,2,3,1)
    # Approximate depth of a texel projected by the learned colour primitives.
    d0=poses[:,0,2,None,None,None]
    location=ray*(d0+aux[:,4:5].permute(0,2,3,1)/8.)
    R=poses[...,6:15].unflatten(-1,(3,3))
    material=(location.flatten(1,2)-poses[:,0,None,:3])@R[:,0]
    px=torch.arange(B,device=q.device)[:,None,None]
    current=robot[:,0][px,part]
    local=((ray*depth[...,None]-current[...,3])[...,None,:]@current[...,:3])[...,0,:]
    coords=[]
    for t in range(1,K+1):
        past=robot[:,t][px,part]
        fingertip=(past[...,:3]@local[...,None]).squeeze(-1)+past[...,3]
        surf=material@R[:,t].transpose(1,2)+poses[:,t,None,:3]
        obj=xyz(surf.view_as(ray),origin[:,t])
        finger=xyz(fingertip,origin[:,t])
        world=q-origin[:,t,None,None]
        uv=torch.where(select_obj,obj,torch.where(select_tool,finger,world))
        coords.append(uv)
    return torch.stack(coords,1),torch.cat([foreground.float(),select_tool.permute(0,3,1,2).float()],1)

def sample(x,grid):
    return F.grid_sample(x.float(),(grid-63.5)/64.,mode='bicubic',align_corners=False)
class Trail(AlignedRadiance):
    def __init__(self,k):
        super().__init__("context")
        self.motion=k
        self.stamps=(0,1,3,7)
        self.early=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(27+3+6+6+2),72,1),stage(72,2))
        # Compare each transported view against the current forecast.
        self.previous=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(8+3+3+2+1+2),48,1),stage(48,1))
        self.match=nn.Sequential(conv(48+72,64,1),stage(64,2),nn.Conv2d(64,4*4,3,padding=1),nn.PixelShuffle(2))
        self.accumulate=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(8+3+6+2+1+2),56,1),stage(56,2))
        self.learn=nn.Sequential(conv(72+56+56,112,1),stage(112,2),conv(112,120,3,2),stage(120,3),
                 nn.Conv2d(120,80*4,3,padding=1),nn.PixelShuffle(2))
        self.readout=nn.Sequential(conv(80+72+56,104,1),stage(104,2),nn.Conv2d(104,4*12,3,padding=1),nn.PixelShuffle(2))
        for m in (self.match,self.readout):
            m[-2].weight.data.mul_(.02);m[-2].bias.data.zero_()
    def roll(self,x,layer,mem,uv,ref,poses,tf,origin):
        coarse=super().forward(x[:,0],layer,mem,uv,ref)
        base=coarse[0]
        b,K=len(x),x.shape[1]-1
        def expand(z):return z[:,None].expand(-1,K,-1,-1,-1).flatten(0,1)
        with torch.autocast('cuda',enabled=False):
            q,labels=track_surface(self.grid,poses.float(),tf.float(),origin,mem,x)
            if self.motion=='screen':q=self.grid[:,None]+origin[:,:1,None,None]-origin[:,1:,None,None]
            now=x[:,0]
            past=x[:,1:,:8].flatten(0,1)
            q=q.flatten(0,1)
            cast=sample(past,q)
            if self.motion=='still':
                past=expand(x[:,0,:8]);q=self.grid.expand(len(q),-1,-1,-1);cast=past
            d=((q-self.grid)/24.).permute(0,3,1,2).clamp(-2.,2.)
            good=(q-self.grid.new_tensor([63.5,63.5])).abs().amax(-1).lt(62.).float()[:,None]
            g=cat(d,good,expand(labels))
            u=expand(base)
            matches=cat(cast,u,cast[:,:3]-u,g)
        keep=self.early(cat(now,base,mem[:,:6],high(base),labels))
        z=self.previous(matches)
        motion=self.match(cat(z,expand(keep))).float()
        with torch.autocast('cuda',enabled=False):
            adjust=2.35*motion[:,:2].tanh().permute(0,2,3,1)
            hist=sample(past,q+adjust).clamp(-.1,1.1)
            evidence=cat(hist,hist[:,:3]-u,high(hist[:,:3]),g)
            weight=(motion[:,2:3]+(good+.02).log()).view(b,K,1,128,128).softmax(1)
            confidence=(motion[:,3:4].sigmoid()*good).view(b,K,1,128,128)
            links=weight*confidence
        emb=self.accumulate(evidence).float().unflatten(0,(b,K))
        mass=F.avg_pool2d(links.flatten(0,1),2,2).unflatten(0,(b,K))
        avg=(emb*mass).sum(1)
        diff=((emb-avg[:,None]).abs()*mass).sum(1)
        rich=self.learn(cat(keep,avg,diff))
        d=self.readout(cat(rich,keep,avg)).float()
        old=(hist[:,:3].unflatten(0,(b,K))*links).sum(1)
        a=links.sum(1)
        update=.04*d[:,:3]+.52*d[:,3:6].tanh()*sharp(base)
        update=update+.53*d[:,6:9].tanh()*(old-a*base)+.60*d[:,9:12].tanh()*sharp(old)
        edge=(1.-(self.grid-63.5).abs().amax(-1)/64.).clamp_min(0.).mul(5.).clamp_max(1.)
        return (base+update*edge[:,None],*coarse[1:])

