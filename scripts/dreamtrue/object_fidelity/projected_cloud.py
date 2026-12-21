"""Point reprojection plus illumination-aware registration on predicted frames only."""
from colour_cloud import *
from surface_patches import root
from rgb_io import rows,key
def load_points(tag,probe=False):
    st=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(st['keys'])<=set(map(key,rows('fit')))
    if not probe:assert len(st['keys'])==432
    net=ColourCloud(st['mode']).to(device='cuda',memory_format=torch.channels_last).requires_grad_(False).eval()
    net.load_state_dict(st['model'])
    return net
def rgbgray(x):return (x*x.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,True)
def local_axis(z):
    y=(torch.arange(128,device=z.device)+.5)/64.-1.
    return torch.stack(torch.broadcast_tensors(y[None,:],y[:,None]),dim=-1)[None]
def align_donor(draft,surf,coverage,iterations=7):
    n=len(draft)
    grid=local_axis(draft)
    one=torch.ones_like(grid[...,:1])
    design=torch.cat((one,grid*2.),3).flatten(1,2)
    coefficients=draft.new_zeros(n,3,2)
    vis=draft[:,3:4].clamp(0.,1.)
    full=draft[:,4:5].clamp(0.,1.)
    notarm=torch.maximum(1.-draft[:,11:12],vis)
    # Visible texture and silhouette have differing support, especially between the fingers.
    reference=rgbgray(surf[:,:3]).clamp(0.,1.)
    current=rgbgray(draft[:,:3])
    target=cat((current-avg(current,9))*.9,current*.65,full*.35)
    base=cat((reference-avg(reference,9))*.9,reference*.65,coverage*.35)
    eye=torch.eye(6,device=draft.device)
    for j in range(iterations):
        radius=5 if j<3 else (3 if j<5 else 1)
        source=avg(base,radius)
        at=grid+(design@coefficients).reshape(-1,128,128,2)/64.
        projected=project(source,at)
        diff=avg(target,radius)-projected
        strength=project(coverage,at)
        a=(vis*strength).sqrt()*notarm
        w=cat(a,a,(full+strength).clamp(max=1.)*.47)
        support=w/(1.+(diff/.087).square())
        padded=F.pad(projected,(1,1,1,1),mode='replicate')
        deriv_x=(padded[:,:,1:-1,2:]-padded[:,:,1:-1,:-2])*.5
        deriv_y=(padded[:,:,2:,1:-1]-padded[:,:,:-2,1:-1])*.5
        jac=torch.stack([deriv_x,deriv_y],dim=-1).reshape(n,3,-1,2)
        jac=(jac[:,:,:,None,:]*design[:,None,:,:,None]).reshape(n,-1,6)
        weighted=jac.transpose(1,2)*support.flatten(1)[:,None]
        penalty=draft.new_tensor([.009,.009,.057,.057,.057,.057])[None]
        h=weighted@jac+eye*.012+eye*penalty[:,:,None]
        b=weighted@diff.view(n,-1,1)-penalty[:,:,None]*coefficients.reshape(n,6,1)
        dx=torch.linalg.solve_ex(h,b)[0].view_as(coefficients)
        coefficients=(coefficients+dx.clamp(-1.5,1.5)).clamp(-6.,6.)
    at=grid+(design@coefficients).reshape(-1,128,128,2)/64.
    src=project(surf,at,'bicubic')
    cov=project(coverage,at)
    return src,cov,at,coefficients
def composite(x,surf,coverage,aggressive):
    frame=x[:,:3]
    donor=surf[:,:3].clamp(0.,1.)
    gate=x[:,3:4]*coverage
    # Keep the forecast when the view has changed, the arm covers it, or the observed colours disagree.
    shade=avg((frame-donor)*gate,11)/avg(gate,11).clamp_min(.2)
    adjusted=donor+shade.clamp(-.115,.115)
    difference=avg((adjusted-frame).abs().mean(1,True)*gate,5)/avg(gate,5).clamp_min(.11)
    useful=(1.+(difference/.088).square()).reciprocal()
    trust=gate*useful
    # Transfer fine reflectance structure only where that surface still fits.
    if aggressive:
        result=frame+trust*.88*(adjusted-frame)
    else:
        mid=(adjusted-frame)-avg((adjusted-frame)*gate,5)/avg(gate,5).clamp_min(.25)
        result=frame+trust*.56*mid
    return result

