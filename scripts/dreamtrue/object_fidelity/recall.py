"""Per-episode surface memory with causal keyframe selection and local 2-D registration.
The inputs are crops estimated from the initial camera, emitted frames and projected robot commands.
No external templates, 3-D object model, object label, task code, GT pose or future images.
"""
import torch
from torch.nn import functional as F

def blur(v,k=5):return F.avg_pool2d(v,k,1,k//2,count_include_pad=False)
def morph(x,k):return F.max_pool2d(x,k,1,k//2)
def shrink(x,k):return -morph(-x,k)
def grey(x):return x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:3]*.299
def grid(n,d):
    xx=torch.linspace(-1+1/n,1-1/n,n,device=d)
    gy,gx=torch.meshgrid(xx,xx,indexing='ij')
    return torch.stack([gx,gy],-1).reshape(1,n,n,2)
def sample(v,p,mode='bilinear'):
    return F.grid_sample(v,p,mode=mode,padding_mode='border',align_corners=False)
def quality(x):
    vis=x[:,3:4];full=x[:,4:5]
    count=full.sum((1,2,3)).clamp_min(1)
    coverage=vis.square().sum((1,2,3))/count
    inner=shrink(vis,5)
    hi=(grey(x)-blur(grey(x),3)).abs()
    clarity=((hi*inner).sum((1,2,3))/inner.sum((1,2,3)).clamp_min(5))
    return coverage,clarity,count

def select_bank(crops,stride=1):
    # Row 0 is the immutable observed anchor. Row t+1 is the current generated frame.
    n=len(crops)-1
    device=crops.device
    cov,sharp,area=quality(crops)
    score=.68*cov+.32*torch.tanh(34*sharp)
    # Keep a recent, a mid-term and a long-lived view. A frame cannot refer to itself.
    past=torch.arange(1,n+1,device=device)
    age=(past[:,None]-past[None,:])*stride
    usable=(area[1:]>90)&(cov[1:]>.62)
    keep=[torch.zeros_like(past)]
    for lo,hi in [(1,8),(9,36),(37,100000)]:
        allow=(age>=lo)&(age<=hi)&usable[None,:]
        value=score[1:][None,:]-.0003*age
        best=value.masked_fill(~allow,-2.).argmax(1)+1
        keep.append(torch.where(allow.any(1),best,0))
    return torch.stack(keep,1)

def structure(z,n):
    color=F.avg_pool2d(z[:,:3],128//n,128//n)
    v=F.avg_pool2d(z[:,3:4],128//n,128//n)
    b=F.avg_pool2d(z[:,4:5],128//n,128//n)
    return torch.cat([color,b,v],1)
def base_transform(frame):
    n=frame.shape[-1]
    uv=grid(n,frame.device)
    mask=frame[:,3:4].permute(0,2,3,1)
    mass=mask.sum((1,2),keepdim=True).clamp_min(.10)
    center=(mask*uv).sum((1,2),keepdim=True)/mass
    scale=torch.sqrt(mass)
    return center,scale
def move(grid0,a):
    return (grid0.flatten(1,2)@a[:,:,:2].transpose(1,2)+a[:,None,:,2]).view(len(a),grid0.shape[1],grid0.shape[2],2)
def coarse(x,y):
    # First fit by support and appearance, allowing large in-plane rotations.
    n=24
    current=F.interpolate(x[:,:5],size=(n,n),mode='area')
    ref=F.interpolate(y[:,:5],size=(n,n),mode='area')
    current=current[:,[0,1,2,4,3]]
    ref=ref[:,[0,1,2,4,3]]
    c1,s1=base_transform(current);c2,s2=base_transform(ref)
    sc=(s2/s1).clamp(.68,1.5).flatten()
    g=grid(n,x.device)
    angles=x.new_tensor([0,-3,3,-8,8,-15,15,-25,25,-38,38,-55,55,-75,75,-90,90,-120,120,-150,150,180])*(torch.pi/180)
    a,b=angles.cos(),angles.sin()
    rot=torch.stack([a,-b,b,a],1).reshape(-1,2,2)
    rot=rot[None]*sc[:,None,None,None]
    delta=c2.flatten(1)[:,None,:]-(rot@c1.flatten(1)[:,None,:,None]).squeeze(-1)
    mat=torch.cat([rot,delta[...,None]],3)
    coords=move(g,mat.flatten(0,1)).view(len(x),-1,n,2)
    war=sample(ref,coords).view(len(x),5,-1,n,n)
    valid=war[:,4:5]*current[:,4:5,None]
    ds=(war[:,3:4]-current[:,3:4,None]).abs()
    overlap=valid.sum((1,3,4))
    rgb=(war[:,:3]-current[:,:3,None]).abs().clamp_max(.35)
    pixel=(rgb*valid).sum((1,3,4))/(3*overlap+1)
    mask=ds.sum((1,3,4))/(s1.flatten()[:,None]**2+4)
    cost=pixel+.18*mask+.004*angles.abs()[None,:]+.012*(s1.flatten()[:,None]**2-overlap)/(s1.flatten()[:,None]**2+1)
    return mat[torch.arange(len(x),device=x.device),cost.argmin(1)]

def optimize(x,y,affine,n,count):
    a,b=structure(x,n),structure(y,n)
    # Forward-additive affine alignment. The last two channels are predicted supports, not annotations.
    if n<128:
        a=blur(a,3)
        b=blur(b,3)
    delta_x=F.pad((b[:,:4,:,2:]-b[:,:4,:,:-2])*.5,(1,1,0,0))
    delta_y=F.pad((b[:,:4,2:]-b[:,:4,:-2])*.5,(0,0,1,1))
    g=grid(n,x.device)
    # Parameters scale around the predicted center and are measured in pixels.
    xy=torch.cat([g*2,torch.ones_like(g[:,:,:,:1])],-1)
    design=xy.reshape(1,n*n,3)
    jets=torch.cat([b,delta_x,delta_y],1)
    eye=torch.eye(6,device=x.device)[None]
    for i in range(count):
        tr=move(g,affine)
        f,hx,hy=sample(jets,tr).split([5,4,4],1)
        obj=a[:,4:5]*f[:,4:5]
        # The silhouette residual also uses occlusion confidence, suppressing observed gripper edges.
        union=torch.maximum(a[:,3:4],f[:,3:4])
        valid=torch.cat([obj.expand(-1,3,-1,-1),union*.06],1)
        err=a[:,:4]-f[:,:4]
        w=valid/(1+(err/.095).square())
        # For six variables it is cheaper to reduce over channels before forming normal equations.
        mats=torch.stack(((hx*hx*w).sum(1),(hx*hy*w).sum(1),(hy*hy*w).sum(1)),1).flatten(2)
        val=torch.stack(((hx*err*w).sum(1),(hy*err*w).sum(1)),1).flatten(2)
        blocks=design[:,None].transpose(2,3)@(mats[:,:,:,None]*design[:,None])
        A=torch.cat([torch.cat([blocks[:,0],blocks[:,1]],2),torch.cat([blocks[:,1],blocks[:,2]],2)],1)
        bvec=(val@design).reshape(len(x),6,1)
        h=torch.linalg.solve_ex(A+eye*.028,bvec)[0].reshape(-1,2,3)
        inc=h.clamp(-1.3,1.3)*h.new_tensor([4.,4.,2.])/n
        affine=affine+inc*.78
    return affine

def warp_pairs(x,y):
    # Both views belong to the same rollout. Estimate only image-plane correspondence.
    with torch.autocast('cuda',enabled=False):
        a=coarse(x,y)
        a=optimize(x,y,a,32,4)
        a=optimize(x,y,a,64,4)
        a=optimize(x,y,a,128,3)
        g=grid(128,x.device)
        p=move(g,a)
        # Bicubic RGB retains detail; masks remain bilinear.
        rgb=sample(y[:,:3],p,'bicubic').clamp(0,1)
        label=sample(y[:,3:5],p)
        valid=(p.abs().amax(3)<.99)[:,None]
        valid=valid & ((a[:,0,0]*a[:,1,1]-a[:,0,1]*a[:,1,0])>.24)[:,None,None,None]
        return torch.cat([rgb,label*valid],1)

def recall(x,ref,warped):
    # For each target pixel gather high-frequency evidence only from compatible visible material.
    n,k=ref.shape[:2]
    z=warped.view(n,k,5,128,128)
    now=x[:,:3]
    vis=x[:,3:4]
    valid=vis[:,None]*z[:,:,3:4]
    gap=(z[:,:,:3]-now[:,None]).abs().mean(2,keepdim=True)
    support=(x[:,None,4:5]-z[:,:,4:5]).abs()
    def local(t):return blur(t.flatten(0,1),5).view(n,k,1,128,128)
    mismatch=local(gap*valid)/local(valid).clamp_min(.07)
    error=.45*gap+.55*mismatch
    # Preserve first view as a permanent reference. Dynamic alternatives must explain image changes better.
    prior=x.new_tensor([1.25]+[1.]*(k-1)).view(1,k,1,1,1)
    quality=valid*prior*torch.exp(-13.*error-2*local(support))
    denom=quality.sum(1).clamp_min(.001)
    mean=(quality*z[:,:,:3]).sum(1)/denom
    confidence=quality.amax(1).clamp(0,1)
    anchor=z[:,0,:3]
    return mean,confidence,anchor,quality[:,0].clamp(0,1),quality[:,1:].amax(1).clamp(0,1)

def enhance(x,matched,mode):
    now=x[:,:3]
    m=blur(x[:,3:4],3)
    mean,c,first,cf,cd=matched
    if mode=='none':return now
    if mode=='anchor':mean,c=first,cf
    detail=mean-blur(mean,5)
    current=now-blur(now,5)
    stable=(.20+.80*c)*m
    high=.6*c*(detail-current)
    confidence=(1.-(now-mean).abs().mean(1,keepdim=True)/.25).clamp(0,1)
    low=.28*c*(mean-now)
    extra=.20*current*stable
    if mode=='sharp':return (now+extra).clamp(0,1)
    if mode=='strong':low,high,extra=.68*c*(mean-now),.65*c*(detail-current),.4*current*stable
    return (now+confidence*(low+high)*m+extra).clamp(0,1)
