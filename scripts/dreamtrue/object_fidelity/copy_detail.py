"""Reference-guided causal surface transfer. Accept one patch per location to avoid double edges.
Only visible pixels, previously generated glimpses and the observed first image feed this path.
"""
import torch
from torch.nn import functional as F
from recall import blur,morph,grey,select_bank,warp_pairs,shrink
from memory_crops import indices,box

def known(first,cur,arm,model):
    merged=torch.cat((first,cur))
    arms=torch.cat((arm[:1],arm))
    out=[]
    for i in torch.arange(len(merged),device=cur.device).split(16):
        n=len(i)
        i=torch.cat((i,i[-1:].expand(16-n)))
        with torch.autocast('cuda',torch.bfloat16):
            logits=model(merged[i],first.expand(len(i),-1,-1,-1),arms[i])
        out.append(logits[:n].float().sigmoid())
    m=torch.cat(out)
    rect=box(m)
    crop=torch.cat((merged,m,arms[:,3:4]),1).permute(0,2,3,1)[indices(rect)].permute(0,3,1,2)
    return crop,rect

def stats(x,z):
    # For each surface candidate, assess foreground overlap, colour, and texture.
    now=x[:,None,:3]
    valid=x[:,None,3:4]
    full=x[:,None,4:5]
    ref=z[:,:,:3]
    ok=z[:,:,3:4]
    shape=z[:,:,4:5]
    overlap=valid*ok
    def avg(t,k):
        return blur(t.flatten(0,1),k).view_as(t)
    def total(t):
        return t.sum((3,4),keepdim=True)
    def relu(t,a,b):
        return ((t-a)/(b-a)).clamp(0,1)
    available=total(valid).clamp_min(1)
    shape_match=total(torch.minimum(shape,full))/total(torch.maximum(shape,full)).clamp_min(1)
    visible_match=total(overlap)/available
    # Ignore the part now hidden by the robot, even if the memory contains sharp pixels there.
    support=overlap*relu(avg(overlap,3),.08,.8)
    error=ref-now
    norm=avg(overlap,17).clamp_min(.08)
    residual=avg(overlap*error,17)/norm
    col=error.abs().mean(2,True)
    distance=total(col*overlap)/total(overlap).clamp_min(1)
    texture=ref-avg(ref,5)
    current=now-avg(now,5)
    def mag(t):
        return avg(t.abs().mean(2,True)*overlap,11)/avg(overlap,11).clamp_min(.1)
    rel=(mag(texture)+.008)/(mag(current)+.008)
    global_rel=(total(overlap*texture.abs().mean(2,True))+.018*available)/(total(overlap*current.abs().mean(2,True))+.018*available)
    local_error=avg(overlap*col,11)/avg(overlap,11).clamp_min(.06)
    # An anchor with matching geometry and sharp internal texture may replace washed-out detail
    # even though its direct photometric residual is high. Do not fill unverifiable surfaces.
    same=relu(shape_match,.55,.82)*relu(visible_match,.52,.86)*relu(.29-distance,0,.17)
    defined=relu(global_rel,.69,1.02)
    base=same*defined
    blur_reject=relu(rel,.5,1.03)
    texture_confidence=relu(1.-local_error, .66,.91)
    confidence=support*base*(.35+.65*blur_reject)*(.68+.32*texture_confidence)
    prior=ref.new_tensor([2.1,.62,.89,1.0]).view(1,4,1,1,1)
    affinity=confidence*prior*rel.clamp(.5,1.6).pow(.9)
    return confidence,affinity,ref,residual,texture

def mix(x,y,data,version):
    if version=='leave':return y
    conf,attention,refs,low,high=data
    if version=='anchor':
        conf,attention,refs,low,high=(v[:,:1]for v in (conf,attention,refs,low,high))
    full=x[:,4:5]
    vis=x[:,3:4]
    current=x[:,:3]
    scores=blur(attention.flatten(0,1),7).reshape_as(attention)
    best=scores.argmax(1,True)
    def select(t):return t.gather(1,best.expand(-1,1,t.shape[2],-1,-1)).squeeze(1)
    a=select(conf).clamp(0,1)
    source=select(refs)
    # Retain low frequencies from the rendered view when colour or exposure changes.
    low_band=select(low)
    detail=select(high)
    i=blur(vis,3)
    protected=vis*(.5+.5*i)
    gap=(current-y).abs().mean(1,True)
    agreement=torch.exp(-6*blur(gap,7))
    flat=blur(current,3)
    contours=(morph(full,5)-shrink(full,5))*protected
    intensity=1. if version in ('copy','anchor') else .68
    # Use a conservative fallback when the field and the current image disagree sharply at the edge.
    clean=y+.52*contours*(1.-agreement)*(current-y)
    strength=(a*1.7).clamp(0,1)*intensity*protected.sqrt()
    paste=source-.42*low_band+.08*detail
    rival=clean+.22*(current-flat)*protected*agreement
    result=torch.lerp(rival,paste,strength)
    return result.clamp(0,1)

def retrieve(detect,first,cur,arm,results,options,ranker=None):
    crop,rect=known(first,cur,arm,detect)
    bank=select_bank(crop,1)
    use_atlas=any(t.startswith('atlas')for t in options)
    if use_atlas:
        from visible_atlas import axis,register,assess,fill
        axes={'all':axis(crop)}
        if any(t.startswith('atlas') and t.endswith('_fixed')for t in options):
            axes['first']=axis(crop,True)
    assert (bank<=torch.arange(len(bank),device=bank.device)[:,None]).all()
    out={tag:results['first' if tag in ('anchor','slot0','firstslot','fixed','fixed_relief') or tag.endswith('_fixed') else 'all'].clone().permute(0,2,3,1)for tag in options}
    for i in torch.arange(1,len(cur),device=cur.device).split(16):
        n=len(i)
        q=torch.cat((i,i[-1:].expand(16-n)))
        x=crop[q+1]
        refs=crop[bank[q]]
        raw=x[:,None].expand_as(refs).flatten(0,1)
        aligned=warp_pairs(raw,refs.flatten(0,1)).unflatten(0,(len(q),4))
        if ranker is None:cache=stats(x,aligned)
        elif isinstance(ranker,dict):
            choices=set(('edge' if k.startswith(('contour','atlas'))else 'texture', 'first' if k.endswith('_fixed')else 'all') for k in options)
            with torch.autocast('cuda',torch.bfloat16):
                cache={(k,a):ranker[k](x,aligned,a)[0]for k,a in sorted(choices)}
        else:
            from tile_choice import blend
            with torch.autocast('cuda',torch.bfloat16):cache=ranker(x,aligned)
        if use_atlas:
            records={}
            for variant,features in axes.items():
                source=bank[q] if variant=='all' else bank[q,:1]
                # The original moment fit remains available for reproducibility.
                before=any(t.startswith('atlas')and not t.startswith(('atlas_focus','atlas_rigid'))for t in options)
                tuned=any(t.startswith(('atlas_rigid','atlas_focus')) for t in options)
                if before:
                    shape=register(features,(q+1)[:,None].expand_as(source),source,crop[source])
                    records[variant]=assess(x,shape)
                if tuned:
                    shape=register(features,(q+1)[:,None].expand_as(source),source,crop[source],x)
                    records[variant+'_refit']=assess(x,shape)
                    records[variant+'_focus']=assess(x,shape,True)
        _,row,col=indices(rect[q+1])
        coords=q[:,None,None],row,col
        dest=i[:,None,None],row[:n],col[:n]
        for tag,z in out.items():
            now=z[coords].permute(0,3,1,2)
            if isinstance(ranker,dict):
                ref=cache['edge' if tag.startswith(('contour','atlas'))else 'texture','first' if tag.endswith('_fixed')else 'all']
                y=combine(x,now,ref,'contour' if tag.startswith('atlas') else tag)
                if tag.startswith('atlas'):
                    label='first' if tag.endswith('_fixed')else 'all'
                    if tag.startswith('atlas_rigid'):label+='_refit'
                    if tag.startswith('atlas_focus'):label+='_focus'
                    y=fill(x,y,records[label],tag)
            else:y=mix(x,now,cache,tag) if ranker is None else blend(x,now,cache,tag)
            z[dest]=y[:n].permute(0,2,3,1)
    return {tag:v.permute(0,3,1,2) for tag,v in out.items()}


def combine(now,base,pred,variant):
    # The target alignment is never used here. Retrieve a low-frequency correction and/or
    # sharp material from the current model's own reference branch.
    foreground=now[:,3:4]
    shape=now[:,4:5]
    edge=(morph(shape,9)-shrink(shape,9)).clamp(0,1)
    raw=now[:,:3]
    strength=(foreground*1.25).clamp(0,1)
    mismatch=blur((base-raw).abs().mean(1,True),7)
    relief=(raw-base)*(.18+.72*(1-torch.exp(-11*mismatch)))*edge
    field=base+relief
    diff=pred-field
    low=blur(diff,5)
    if variant.startswith("detail"):
        gain=.56
    elif variant.startswith("contour"):
        gain=.41
    else:gain=.93
    edge_gain=.19 if variant.startswith('detail') else .10
    sharp=pred-blur(pred,3)
    pressure=(strength+.15*edge).clamp(0,1)
    x=field+pressure*((1.03*diff+(gain-1.03)*low)+edge_gain*sharp)
    return x.clamp(0,1)
