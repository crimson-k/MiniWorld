"""Maintain a causal orientation for historical 2D foregrounds, independent of predicted RGB detail.
A descriptor of the *emitted* silhouette disambiguates half-turns when a graphic has been corrupted.
No object class, stored asset, segmentation label, future observation or dynamics input.
"""
import torch
from torch.nn import functional as F
from recall import blur,morph,shrink,grid,move,sample,grey

def reliability(a,lo,hi):
    t=((a-lo)/(hi-lo)).clamp(0,1)
    return t*t*(3-2*t)

def moments(crop):
    # Each descriptor is computed from one predicted support. Working in screen coordinates
    # keeps this independent of the object class, rendering metadata or physical pose.
    g=grid(128,crop.device)
    m=crop.permute(0,2,3,1).square()
    total=m.sum((1,2)).clamp_min(.01)
    w=m/total[:,None,None]
    center=(w*g).sum((1,2))
    x,y=(g-center[:,None,None]).unbind(3)
    d=w[...,0]
    xx=(x.square()*d).sum((1,2));yy=(y.square()*d).sum((1,2))
    xy=(x*y*d).sum((1,2))
    radius=torch.sqrt((xx-yy).square()+4*xy.square()+1e-12)
    phase=torch.atan2(2*xy,xx-yy)*.5
    sigma=torch.stack((xx+yy+radius,xx+yy-radius),1).clamp_min(.0002).sqrt()
    return center,sigma,phase

def axis(crop,static=False):
    # Keep the reduction shape fixed. Parallel reductions over variable-length sequences
    # otherwise differ slightly after appending frames, even if no old input pixel changes.
    z=crop[:,4:5]
    pieces=[]
    for piece in z.split(64):
        n=len(piece)
        block=torch.cat([piece,piece[-1:].expand(64-n,-1,-1,-1)]).contiguous()
        pieces.append(tuple(t[:n] for t in moments(block)))
    center,sigma,phase=[torch.cat(p) for p in zip(*pieces)]
    # Rotation of the dominant axis is defined modulo pi. Count whole crossings by
    # cumulative integer addition, unaffected by any extension of the video.
    reversal=((phase[:-1]-phase[1:])/torch.pi).round().long()
    half_turns=torch.cat((torch.zeros_like(reversal[:1]),reversal)).cumsum(0)
    absolute=phase+torch.pi*( ((phase[0]-phase)/torch.pi).round() if static else half_turns.float())
    absolute=torch.cat((absolute,absolute.new_zeros((-len(absolute))%64)))
    cos,sin=absolute.cos()[:len(z)],absolute.sin()[:len(z)]
    basis=torch.stack((cos,-sin,sin,cos),1).view(-1,2,2)
    return center,sigma,basis

def register(desc,xidx,yidx,ref,tighten=None):
    center,sigma,basis=desc
    x=xidx.flatten();y=yidx.flatten()
    scale=(sigma[y]/sigma[x]).clamp(.62,1.50)
    slope=(basis[y]*scale[:,None,:])@basis[x].transpose(1,2)
    offset=center[y]-(slope@center[x,:,None]).squeeze(2)
    affine=torch.cat((slope,offset[:,:,None]),-1)
    q=grid(128,x.device)
    appearance=ref.flatten(0,1)
    if tighten is not None:
        from recall import optimize
        # Align just the estimated silhouettes. The printed pattern can be wrong and should not
        # dictate registration. Preserve the anchor direction and bound excessive distortion.
        target=tighten[:,None].expand(-1,len(ref[0]),-1,-1,-1).flatten(0,1)
        def base(z):
            v=z[:,4:5].clamp(0,1)
            return torch.cat((v.expand(-1,3,-1,-1),z[:,3:4],v),1)
        a,b=base(target),base(appearance)
        fitted=optimize(a,b,affine,32,3)
        fitted=optimize(a,b,fitted,64,4)
        fitted=optimize(a,b,fitted,128,2)
        det=fitted[:,0,0]*fitted[:,1,1]-fitted[:,1,0]*fitted[:,0,1]
        # Constrain the registration's scale; an upside-down view does not fit the support.
        distance=(fitted-affine).abs().amax((1,2))
        weight=.84*reliability(det,.32,.57)*reliability(.48-distance,.02,.31)
        affine=torch.lerp(affine,fitted,weight[:,None,None])
    uv=move(q,affine)
    # Bicubic interpolation only for material; never extrapolate beyond the actual crop.
    color=sample(appearance[:,:3],uv,'bicubic').clamp(0,1)
    vis=sample(appearance[:,3:5],uv)*(uv.abs().amax(3)<.987)[:,None]
    return torch.cat((color,vis),1).unflatten(0,(len(xidx),-1))

def assess(current,refs,expanded=False):
    b,k=refs.shape[:2]
    q=refs.flatten(0,1)
    qrgb=q[:,:3];seen=q[:,3:4];shape=q[:,4:5]
    tiled=current[:,None].expand(-1,k,-1,-1,-1).flatten(0,1)
    rgb=tiled[:,:3]
    v=tiled[:,3:4]
    f=tiled[:,4:5]
    overlap=seen*v
    eroded=shrink(overlap,5)
    def total(y):return y.sum((2,3),keepdim=True)
    def mean(y):return total(y*eroded)/total(eroded).clamp_min(1.)
    coverage=total(overlap)/total(v).clamp_min(1)
    iou=total(torch.minimum(f,shape))/total(torch.maximum(f,shape)).clamp_min(1)
    reliability0=reliability(iou,.63,.85)*reliability(coverage,.58,.87)*reliability(total(eroded),34,152)
    src=grey(qrgb)
    dest=grey(rgb)
    detail=src-blur(src)
    target_detail=dest-blur(dest)
    src_energy=mean(detail.abs())
    dst_energy=mean(target_detail.abs())
    density=mean(reliability(detail.abs(),.024,.079))
    # Heavily printed materials provide useful high frequencies even if alignment is not
    # pixel-perfect. Smooth surfaces should fall back to the learned, conservative branch.
    texture=reliability(src_energy,.025,.061)*reliability(density,.195,.50)
    appearance=mean(qrgb-rgb).abs().mean(1,True)
    density_match=reliability(.195-appearance,.025,.153)
    same=mean((blur(qrgb,13)-blur(rgb,13)).abs().mean(1,True))
    if expanded:
        # Test subjects need not all carry a dense print. A small logo can still provide
        # a stable cue, provided the outline and dominant colour also agree.
        mark=reliability(src_energy,.012,.039)*reliability(density,.06,.242)
        quiet=reliability(.16-same,.02,.104)*reliability(iou,.76,.91)
        texture=torch.maximum(texture,mark*(.43+.57*quiet))
    material=texture*reliability0*density_match*reliability(.28-same,.05,.21)
    affinity=material*(.76+2.8*src_energy)+.001*iou
    memory=material*reliability(dst_energy,.009,.027)
    if expanded:
        changed=mean((qrgb-rgb).abs().mean(1,True))
        benefit=reliability(changed,.040,.140)
        faded=reliability(src_energy/(dst_energy+.004),1.04,1.47)
        memory=memory*torch.maximum(benefit,faded)
    # A clear anchor has higher provenance than a previously generated guess.
    rank=affinity.unflatten(0,(b,k))
    rank[:,0]*=1.9
    old=seen*reliability(blur(seen,3),.28,.88)
    gate=memory*old
    color_delta=mean(qrgb-rgb)
    proposal=qrgb-.32*color_delta+.08*(qrgb-blur(qrgb,3))
    if expanded:
        # Select old views with coherent shapes, independently of the rejected texture lookup.
        # Coherence modulates only edge contrast in the estimate already made by the decoder.
        exposure=(src-blur(src,9))-(dest-blur(dest,9))
        accept=torch.exp(-9.*blur(exposure.abs()*overlap,5))
        confidence=reliability(iou,.65,.91)*reliability(coverage,.60,.92)
        stable=confidence*overlap*accept*reliability(.24-same,.06,.20)
        # Large camera-facing prints survive some motion; sparse logos, curved surfaces
        # and badly registered edges are safer to handle with the local learned sampler.
        print_energy=reliability(src_energy,.048,.080)*reliability(density,.415,.590)
        dense=reliability(dst_energy,.031,.069)*print_energy
        gain=reliability(changed,.086,.175)
        flat=dense*gain*reliability(iou,.68,.87)
        safe=reliability(iou,.87,.965)*reliability(.10-same,.025,.083)
        compatible=reliability(src_energy/(dst_energy+.008),.96,1.36)
        gain0=reliability(.17-changed,.01,.070)*safe*compatible
        timeok=torch.maximum(flat,gain0*.32)
        # To overwrite a large region with an older material there must be evidence of a dense
        # graphic in BOTH images, not just a single sharp stripe or an occlusion boundary.
        printed=flat*reliability(src_energy,.055,.090)*reliability(dst_energy,.053,.086)
        printed=printed*reliability(density,.442,.655)*reliability(changed,.113,.201)
        supported=printed*reliability(iou,.705,.875)
        return (rank,proposal.unflatten(0,(b,k)),gate.unflatten(0,(b,k)),stable.unflatten(0,(b,k)),
                flat.unflatten(0,(b,k)),timeok.unflatten(0,(b,k)),printed.unflatten(0,(b,k)),supported.unflatten(0,(b,k)))
    return rank,proposal.unflatten(0,(b,k)),gate.unflatten(0,(b,k))

def fill(x,base,params,tag):
    rank,proposal,gate=params[:3]
    if tag.endswith('_fixed'):
        # Supplied with an independently estimated (two-image) orientation.
        rank,proposal,gate=(q[:,:1]for q in params[:3])
        tag=tag[:-6]
    ix=rank.argmax(1,True)
    def pick(t):return t.gather(1,ix.expand(-1,1,*t.shape[2:])).squeeze(1)
    a=pick(gate)
    color=pick(proposal)
    vis=x[:,3:4]
    full=x[:,4:5]
    boundary=(morph(full,7)-shrink(full,7)).clamp(0,1)
    coverage=reliability(blur(vis,3),.38,.90)*vis
    preserve=(1.-.74*boundary)
    amount=a*coverage*preserve
    if tag in ('atlas_focusink','atlas_focusline','atlas_focusdirect'):
        # No contrast change elsewhere. Keep newly revealed surfaces whenever uncertain.
        permit=pick(params[7 if tag=='atlas_focusline'else 6])
        gain=5.5 if tag=='atlas_focusdirect' else 2.85
        amount=(a*gain*permit).clamp(0,1)*coverage*(1.-.8*boundary)
    elif tag.startswith('atlas_focus'):
        support=params[3].amax(1)
        # Restore frequency response only on edges repeated across views. Limit each change to
        # the local colour range so a strong dark edge cannot grow a second halo.
        evidence=blur(support,3)
        crisp=(base-blur(base,3))+.15*(base-blur(base,5))
        amp=.46 if tag=='atlas_focus' else .85
        well_defined=evidence*(.74+.26*boundary)*amp
        correction=(crisp*well_defined).clamp(-.055,.055)
        base=torch.maximum(torch.minimum(base+correction,morph(base,3)),shrink(base,3))
        amount=(a*3.5).clamp(0,1)*coverage*(1.-.76*boundary)
        if tag in ('atlas_focusflat','atlas_focusstable','atlas_focusedge','atlas_focusprint'):
            # Reuse a print only if both source and destination exhibit fine material.
            if tag=='atlas_focusedge':
                amount=0.*amount
            else:
                flat=pick(params[4] if tag in ('atlas_focusflat','atlas_focusprint')else params[5])
                strength=1. if tag=='atlas_focusflat'else 1.8
                amount=amount*(strength*flat).clamp(0.,1.)
        if tag=='atlas_focusprint':
            base=base-.48*correction
        if tag in ('atlas_focusstable','atlas_focusedge'):
            base=base-.57*correction
    elif tag.startswith('atlas_rigid'):
        rate=3.4 if tag=='atlas_rigid'else 8.8
        amount=(a*rate).clamp(0,1)*coverage*(1.-.70*boundary)
    elif tag=='atlas':amount=amount*2.1
    elif tag=='atlas_crisp':amount=amount*6.7
    else:raise ValueError(tag)
    return torch.lerp(base,color,amount.clamp(0,1)).clamp(0,1)
