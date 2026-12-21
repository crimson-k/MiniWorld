"""Learn which small regions from an emitted history still contain reliable texture.
The learnable model sees only a generated subject crop and its predicted support.
A consumer can recompute and keep the resulting 32x32 quality field at admission.
"""
from pathlib import Path as P
import os
import cv2,numpy as np
import torch
from torch import nn
from torch.nn import functional as F
cv2.setNumThreads(1)
home=P(os.environ['mem'])
def features(tile):
    img=tile[:,:,:3].copy()
    visible=tile[:,:,3].astype('f')/255.
    shape=np.maximum(tile[:,:,4].astype('f')/255.,visible)
    occluder=tile[:,:,5].astype('f')/255.
    mean=cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA).astype('f')/255.
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')/255.
    def blur(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def small(x):
        return cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA)
    f=[visible,shape,occluder,shape-visible]
    d1=np.abs(g-blur(g,.75))
    d2=np.abs(g-blur(g,1.6))
    d3=np.abs(g-blur(g,3.2))
    for d in [d1,d2,d3]:
        f.extend([(12*d).clip(0,1),np.minimum(1.,(7*d)**2)])
    f.append((d1/(.008+d3)).clip(0,1))
    f.append((d2/(.008+d3)).clip(0,1))
    return np.dstack((mean,*[small(z)for z in f])).astype('f')
def conv(a,b,d=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class ReliableRegion(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(conv(15,24),conv(24,24))
        self.wide=nn.Sequential(conv(24,32,2),conv(32,32,2),conv(32,24,4))
        self.classify=nn.Sequential(conv(48,24),nn.Conv2d(24,3,1))
    def forward(self,z):
        local=self.local(z)
        return self.classify(torch.cat((local,self.wide(local)),1))
def loader():
    item=torch.load(home/'readable_region.pt',weights_only=True,map_location='cpu')
    model=ReliableRegion()
    model.load_state_dict(item['state'])
    return model.eval().requires_grad_(False)
@torch.no_grad()
def predict(model,signal,first):
    values=[]
    for j in range(0,len(signal),20):
        frames=signal[j:j+20]
        packed=np.stack([features(f)for f in frames])
        z=torch.from_numpy(packed).permute(0,3,1,2).contiguous()
        pr=model(z).sigmoid()
        q=.54*pr[:,0]+.26*pr[:,1]+.20*pr[:,2]
        values.extend(F.interpolate(q[:,None],size=(128,128),mode='bilinear',align_corners=False)[:,0].numpy())
    values=np.stack(values)
    # The first image is observed directly. It still has to pass spatial visibility checks.
    if first:values[0].fill(1.)
    return values
