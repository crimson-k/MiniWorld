"""Follow a rendered material location to its labelled mate in training frames.
The matched position, visibility and motion are only used by the objective.
"""
import torch
from torch.nn import functional as F
def transition(track,truth,origin,mem):
    # Given a point at the current rendered location, transform it into the
    # initial object's coordinate frame and then move by the fitted supervision.
    B,N=track.shape[:2];h=mem.shape[-1]
    X=torch.arange(h,device=track.device,dtype=torch.float)
    g=torch.stack(torch.broadcast_tensors(X[None,:],X[:,None]),-1)[None]
    loc=g+origin[:,None,None]
    xy=(loc-loc.new_tensor([159.5,119.5]))/358.64218
    d=track[:,2,None,None,None]+mem[:,4:5].permute(0,2,3,1)/8.
    point=d*torch.cat([xy,torch.ones_like(xy[...,:1])],3)
    turn=track[:,6:15].unflatten(1,(3,3))
    actual=truth[:,6:15].unflatten(1,(3,3))
    a=(point.flatten(1,2)-track[:,None,:3])@turn+track[:,None,3:6]
    v=(a-truth[:,None,3:6])@actual.transpose(1,2)+truth[:,None,:3]
    uv=358.64218*v[...,:2]/v[...,2:].clamp_min(.06)+v.new_tensor([159.5,119.5])
    pos=uv.view_as(loc)-origin[:,None,None]
    return pos,g-pos

def supervision(track,truth,origin,mem,pred,visible):
    with torch.autocast('cuda',enabled=False):
        pos,inv=transition(track.float(),truth.float(),origin.float(),mem.float())
        dst=(pos-63.5)/64.
        pred_dst=F.grid_sample(pred.float(),dst,align_corners=False)
        seen=F.grid_sample(visible.float(),dst,align_corners=False)
        # Suppress high-parallax disocclusions and points outside the flow search.
        size=inv.abs().amax(3)[:,None]
        alpha=mem[:,3:4].float()*(.3+.7*seen)*(1.-(size-3.6).clamp(0.,2.)*.5)
        loss=((pred_dst-inv.permute(0,3,1,2)).square()+.16**2).sqrt()-.16
        weighted=(loss.mean(1,True)*alpha).sum((1,2,3))/alpha.sum((1,2,3)).clamp_min(60.)
        return weighted.mean()

