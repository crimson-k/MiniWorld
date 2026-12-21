"""Image-formation prior. The correction uses only the response measured on training clips.
A slope limiter reduces ringing and retains each pixel's native tint.
"""
from fitting_camera_response import *
def recover(src,x,strength):
    l=grey(src)
    h,m,f=frequencies(l)
    p=x[:,3:4];full=x[:,4:5];arm=x[:,11:12]
    coarse=high(full,9)
    edge=coarse-low(p,5)
    body=1.-high(arm,7)*(.25+.12*edge)
    shaded=avg(coarse,3)+.72*avg(high(arm,5),3)*(1.-avg(coarse,3))
    # The measured high band attenuation is 11-13%, and the mid band 5-7% on edges.
    value=(.228*h+.026*m+.012*f)*strength
    # Soft-bound the oscillatory overshoot near silhouttes.
    q=avg(l,3)
    hi=high(q,3);lo=low(q,3)
    gain=(.006+.13*(hi-lo)).clamp_max(.070)
    cap=torch.minimum(gain,(high(l,3)-l).clamp(0.)+.006)
    floor=torch.minimum(gain,(l-low(l,3)).clamp(0.)+.006)
    taper=(1.-(torch.arange(128,device=l.device)-63.5).abs()/64.).mul(5.).clamp(0.,1.)
    value=torch.minimum(cap,torch.maximum(-floor,value))*body*shaded*taper[None,None,None]*taper[None,None,:,None]
    return (src+value).clamp_(0.,1.)

