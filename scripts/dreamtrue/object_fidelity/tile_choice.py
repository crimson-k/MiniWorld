"""Choose the most trustworthy material patch at each visible point.
The same scorer handles the anchor, recent and retained views for every task.
No task IDs, object labels, physical pose or simulator appearances are inputs.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from recall import blur,morph,grey,shrink

def pool(x,k=5):return blur(x,k)
def power(t):
    x=grey(t)
    return torch.cat((x-pool(x,3),x-pool(x,7)),1)
def sharp(t):
    x=grey(t)
    return x-pool(x,5)

class MaterialSelector(nn.Module):
    def __init__(self):
        super().__init__()
        # Score a candidate in context of the same scene and contact zone.
        self.shallow=nn.Sequential(conv(26,32,5,2),stage(32,1))
        self.down=nn.Sequential(conv(32,64,3,2),stage(64,2))
        self.cue=nn.Sequential(conv(64,96,3,2),stage(96,3),conv(96,48,1))
        self.decide=nn.Sequential(conv(112,64,1),stage(64,1),nn.Conv2d(64,16*4,1),nn.PixelShuffle(4))
    def support(self,x,refs):
        b,t=refs.shape[:2]
        view=x[:,None].expand(-1,t,-1,-1,-1).flatten(0,1)
        ref=refs.flatten(0,1)
        a,m,f,d=view.split((3,1,1,1),1)
        q,v,g=ref.split((3,1,1),1)
        valid=m*v
        delta=q-a
        mean=pool(delta*valid,15)/pool(valid,15).clamp_min(.04)
        tone=mean.clamp(-.24,.24)
        candidate=(q-.32*tone).clamp(0,1)
        def color(t):return t.mean(1,True)
        key=view.new_zeros((b,t,1,1,1))
        key[:,0]=1.
        fmt=key.flatten(0,1).expand_as(m)
        interior=shrink(m,3)
        geom=pool((g-f).abs(),11)
        u=power(a)
        w=power(q)
        feat=torch.cat((a,q,delta*3,tone,m,f,v,g,d,fmt,u*5,w*5,
                        geom,valid,interior,color((q-a).abs())),1)
        assert feat.shape[1]==26
        h=self.down(self.shallow(feat.contiguous(memory_format=torch.channels_last)))
        s=torch.cat((h,F.interpolate(self.cue(h),scale_factor=2,mode='nearest')),1)
        approve,relative,sharpen,reject=self.decide(s).float().chunk(4,1)
        return [z.unflatten(0,(b,t))for z in (candidate,valid,approve,relative,sharpen,reject)]
    def forward(self,x,refs):
        values,valid,logits,order,detail,boundary=self.support(x,refs)
        return values,valid,logits,order,detail,boundary

def blend(x,prev,data,kind='dynamic'):
    if kind in ('fixed','fixed_relief','relief','safe','edgeonly'):return gate_current(x,prev,data,kind)
    # Keep the decoder in areas to which no earlier texture can be matched.
    cand,valid,approve,order,detail,edge=data
    if kind in ('firstslot','slot0'):cand,valid,approve,order,detail,edge=[v[:,:1]for v in data]
    curr=x[:,:3]
    vis=x[:,3:4]
    fg=x[:,4:5]
    outer=(morph(fg,7)-shrink(fg,7)).clamp(0,1)
    def avg(t,k=5):return pool(t.flatten(0,1),k).view_as(t)
    readiness=avg(approve)*.77+approve*.23
    permit=(valid*torch.sigmoid(readiness*1.45)).clamp(0,1)
    score=avg(order*.52+approve*.48,7)+1.2*torch.log(valid+.003)
    ix=score.argmax(1,True)
    def best(q):return q.gather(1,ix.expand(-1,1,q.shape[2],-1,-1)).squeeze(1)
    q=best(cand)
    fine=q-pool(q,3)
    native=curr-pool(curr,3)
    # Temporal variance near a silhouette should not erase a crisp contour.
    changed=pool((curr-prev).abs().mean(1,True),5)
    margin=outer*torch.sigmoid(23*changed-1.1)
    restore=vis*(.08+(.48 if kind=='strong' else .34)*outer)+margin*.38
    base=torch.lerp(prev,curr,restore.clamp(0,.82))+.13*vis*native
    if kind=='passthrough':return base.clamp(0,1)
    if kind in ('firstslot','dynamic'):
        amount=((best(permit)-.20)*2.1).clamp(0,1)
    elif kind in ('strong','slot0'):
        amount=((best(permit)-.08)*2.7).clamp(0,1)
    else:
        raise ValueError(kind)
    trust=best(torch.sigmoid(edge))
    amt=pool(amount,3)*vis*(1.-outer*(1.-trust)*.72)
    tone=q+.15*best(detail.sigmoid())*fine
    return torch.lerp(base,tone,amt).clamp(0,1)

def gate_current(x,y,data,kind):
    """Bound the correction at a contour where memories and the new observation disagree."""
    cand,valid,approve,order,boost,edges=data
    if kind in ('fixed','fixed_relief'):
        cand,valid,approve,order,boost,edges=(v[:,:1]for v in data)
    image=x[:,:3];visible=x[:,3:4];full=x[:,4:5]
    band=(morph(full,11)-shrink(full,9)).clamp(0,1)
    shadow=blur((image-y).abs().mean(1,True),7)
    # Avoid adding a new contour where the current edge and remembered edge disagree.
    def grad(z):
        g=grey(z)
        a=F.pad(g[:,:,:,2:]-g[:,:,:,:-2],(1,1,0,0))
        b=F.pad(g[:,:,2:]-g[:,:,:-2],(0,0,1,1))
        return torch.cat((a,b),1)
    ia,ya=grad(image),grad(y)
    discord=blur((ia-ya).abs().mean(1,True),5)
    loss=blur(F.relu(ia.abs().mean(1,True)-ya.abs().mean(1,True)),5)
    turn=1-torch.exp(-12*shadow-14*discord-21*loss)
    bold=kind in ('relief','fixed_relief')
    pressure=.95 if bold else .72
    keep=(pressure*turn*band+.24*turn*visible).clamp(0,1)
    correction=torch.lerp(y,image,keep)
    native=sharp(image)
    correction=correction+.18*visible*native*turn
    if kind=='edgeonly':return correction.clamp(0,1)
    def avg(q,k):return blur(q.flatten(0,1),k).view_as(q)
    valid2=valid*avg(valid,3)
    score=(.6*order+.4*approve).float()
    logit=avg(score,9)+1.45*valid2.clamp_min(.0001).log()
    ix=logit.argmax(1,True)
    def best(t):return t.gather(1,ix.expand(-1,1,t.shape[2],-1,-1)).squeeze(1)
    best_img=best(cand)
    conf=best(approve)*.36+best(avg(approve,7))*.64
    hard=best(valid2)
    # Suppress absent/past gripper edges as well as textureless material.
    structure=blur(grad(best_img).square().sum(1,True),7)
    texture=(structure/.023).clamp(0,1)
    # Photo dissimilarity is not enough to reject a changed graphic. Only write strong details
    # on a localized, high-confidence match rather than averaging two unrelated views.
    reliable=torch.sigmoid(3.6*(conf+(.19 if bold else -.04)))
    permit=best(edges).sigmoid()
    w=visible*hard*reliable*(.30+.7*texture)
    w=blur(w,3)*visible*(1.-band*(1.-permit)*.90)
    current_detail=best_img-blur(best_img,3)
    texture_ref=best_img+.13*current_detail
    return torch.lerp(correction,texture_ref,w.clamp(0,1)).clamp(0,1)
