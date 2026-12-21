"""Photometric surface tracking. Correct a nominal physical trajectory with image moments,
a sparse angular search and robust damped least squares. This operation uses only a
first view, a native prediction, predicted silhouette and predicted robot coverage.
"""
from project_print_surface import *
def read(x,c,kind='bilinear'):
    return F.grid_sample(x,(c-63.5)/64.,mode=kind,align_corners=False,padding_mode='border')
def summarize(g,w):
    area=w.sum((1,2)).clamp_min(30.)
    ct=(w[...,None]*g).sum((1,2))/area[:,None]
    d=g-ct[:,None,None]
    ii,jj=d.unbind(-1)
    angle=.5*torch.atan2(2.*(ii*jj*w).sum((1,2)),((ii.square()-jj.square())*w).sum((1,2)))
    return ct,area,angle
def norm_angle(a):
    return torch.atan2((2.*a).sin(),(2.*a).cos())*.5
def orientation_seeds(obs,base,ref):
    b=len(obs)
    one=torch.arange(128,device=obs.device).float()
    grid=torch.stack(torch.broadcast_tensors(one[None],one[:,None]),-1)[None].expand(b,-1,-1,-1)
    target=obs[:,:5]
    surface=read(ref,base)
    w,p0,a=summarize(grid,target[:,4])
    v,p1,d=summarize(grid,surface[:,4])
    shift=(v-w).clamp(-28.,28.)
    theta=norm_angle(d-a).clamp(-.65,.65)
    angle=base.new_tensor([-.52,-.32,-.18,-.09,0.,.09,.18,.32,.52])[None].expand(b,-1)
    angle=torch.cat([angle,theta[:,None]],1)
    scale=(p1/p0).sqrt().clamp(.78,1.25)
    sc=torch.stack([scale,torch.ones_like(scale)],1)[:,:,None]
    sin=(sc*angle.sin()[:,None]).flatten(1)
    cos=(sc*angle.cos()[:,None]).flatten(1)
    off=shift[:,None].expand(-1,sin.shape[1],-1)
    a=torch.stack([cos,-sin,sin,cos],-1).unflatten(-1,(2,2))
    eye=torch.eye(2,device=a.device).expand(b,1,-1,-1)
    a=torch.cat([eye,a],1)
    off=torch.cat([torch.zeros_like(off[:,:1]),off],1)
    centered=grid[:,1::3,1::3]-w[:,None,None]
    points=(centered.flatten(1,2)[:,None]@a.transpose(2,3)).unflatten(-2,centered.shape[1:3])
    q=points+w[:,None,None,None]+off[:,:,None,None]
    z=read(surface,q.flatten(1,2)).unflatten(2,q.shape[1:3])
    gt=target[:,:,None,1::3,1::3]
    included=gt[:,3]*z[:,3]
    # Bias to render the surface in the forecast, not to move a new object into view.
    support=(gt[:,4]+z[:,4]).sum((2,3)).clamp_min(10.)
    colour=((z[:,:3]-gt[:,:3]).abs().clamp_max(.35).mean(1)*included).sum((2,3))/included.sum((2,3)).clamp_min(10.)
    err=(gt[:,4]-z[:,4]).abs().sum((2,3))/support+.83*colour
    reg=.018*(a-eye).square().sum((2,3))+.00006*off.square().sum(2)
    choice=(err+reg).argmin(1)
    pick=(torch.arange(b,device=a.device),choice)
    uv=((grid.flatten(1,2)-w[:,None])@a[pick].transpose(1,2)+w[:,None]+off[pick][:,None]).view_as(grid)
    # Linear continuation of the coordinate grid outside the source window.
    near=(base-grid).permute(0,3,1,2)
    c=uv+read(near,uv).permute(0,2,3,1)
    return c,w,err[pick]
def lm(obs,initial,c,w):
    b=len(obs)
    t=torch.arange(128,device=obs.device)
    u=(t[None,None,:]-w[:,0,None,None])/24.
    v=(t[None,:,None]-w[:,1,None,None])/24.
    u,v=torch.broadcast_tensors(u,v)
    U=torch.stack([u.clamp(-1.2,1.2),v.clamp(-1.2,1.2),torch.ones_like(v)],1)
    anchor=c
    bias=c.new_zeros((b,6,1))
    gate=F.max_pool2d(obs[:,4:5],9,1,4)
    image=torch.cat([obs[:,:3],.53*obs[:,4:5]],1)
    source=torch.cat([initial[:,:3],.53*initial[:,4:5]],1)
    visibility=torch.maximum(obs[:,3:4],1.-obs[:,11:12])
    include=gate*visibility
    weight=torch.cat([include.expand(-1,3,-1,-1),gate],1)
    diag=torch.diag(c.new_tensor([3.3,3.3,.19,3.3,3.3,.19]))
    for k in (7,5,3,3,1):
        a=pool(source,k)
        gx,gy=F.pad(.5*(a[:,:,:,2:]-a[:,:,:,:-2]),(1,1)),F.pad(.5*(a[:,:,2:]-a[:,:,:-2]),(0,0,1,1))
        war=read(torch.cat([a,gx,gy],1),c)
        p,dx,dy=war.chunk(3,1)
        e=pool(image,k)-p
        deriv=torch.stack([dx,dy],1)
        J=(deriv[:,:,None]*U[:,None,:,None]).reshape(b,6,-1)
        W=weight/(1.+(e/(.069+.014*k)).square())
        R=J*W.reshape(b,1,-1)
        H=R@J.transpose(1,2)+diag
        rhs=R@e.reshape(b,-1,1)-diag@bias
        dx=torch.linalg.solve_ex(H,rhs)[0].nan_to_num().clamp(-1.8,1.8)
        bias=(bias+dx).clamp(-5.,5.)
        delta=(bias.view(b,2,3)@U.flatten(2)).transpose(1,2).reshape_as(c)
        c=anchor+delta
    return c
def project(x,ref,top,orig,p):
    base,z,_=inplane(x,ref,top,orig,p)
    c,w,err=orientation_seeds(x,base,ref)
    return lm(x,ref,c,w)
def assess(x,ref,c):
    tex=read(ref,c,kind='bicubic').clamp(0.,1.)
    donor,fg,shape=tex[:,:3],tex[:,3:4],tex[:,4:5]
    lens=x[:,:3]
    f=x[:,4:5];m=x[:,3:4]
    joint=fg*m
    mean=lambda v,w:(v*w).sum((2,3),True)/w.sum((2,3),True).clamp_min(30.)
    iou=2.*(shape*f).sum((2,3),True)/(shape+f).sum((2,3),True).clamp_min(1.)
    base=(lens-donor).clamp(-.20,.20)
    off=mean(base,joint)
    local=pool((base-off)*joint,11)/pool(joint,11).clamp_min(.18)
    matte=(donor+off+.85*local).clamp(0.,1.)
    gap=(pool(matte,3)-pool(lens,3)).abs().mean(1,True)
    mad=mean(gap,joint)
    contrast=lambda a:(a-pool(a,5)).abs().mean(1,True)
    target=mean(contrast(lens),joint);memory=mean(contrast(donor),joint)
    diff=mean((contrast(lens)-contrast(donor)).abs(),joint)
    state=torch.cat([iou,mad,target,memory,diff],1)
    visible=(m*fg).clamp(0,1.)
    return matte,visible,state,gap
def compose_curve(x,data,mode):
    film,weight,state,gap=data
    iou,mad,target,memory,diff=state.split(1,1)
    f=x[:,:3]
    # Permit replacement only under strong projected shape and texture agreement.
    z=torch.sigmoid((iou-.798)*48.)*torch.sigmoid((.078-mad)*81.)
    inside=weight*torch.sigmoid((.119-pool(gap,7))*60.)
    on=z*inside
    k=(film-pool(film,3))
    if mode=='direct':return on*(film-f)
    if mode=='tight':
        certainty=torch.sigmoid(66.*(iou-.896))*torch.sigmoid((.051-mad)*100.)
        return on*certainty*(film-f+.24*k)
    if mode=='texture':
        detail=film-pool(film,7)+.27*k
        return on*(detail-.91*(f-pool(f,7))).clamp(-.18,.18)
    raise ValueError(mode)

