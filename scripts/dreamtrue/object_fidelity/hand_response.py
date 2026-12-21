"""Estimate motor following and interference at the fingers using only first RGB and issued targets.
The mapping from joint rotations to geometry uses the same command FK as MiniWorld.
"""
import os,sys,torch,math,numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from rgb_io import key,D,FK,sha,manifest,rows,length
from net import conv,stage
from surface_patches import root
from common import E,K
from command_motion import prev
AXES=np.eye(3,dtype='f')[[2,1,1,1,2,0]]
def commands(r):
    n=length(r)
    name=key(r)+'.npz'
    assert sha(D/r['action'])==manifest['actions'][key(r)+'.npy']
    q=np.stack(pq.read_table(D/r['action'],columns=['action'])['action'].to_pylist()).astype('f')[:n].reshape(n,2,7)
    with np.load(FK.parent/'fk'/name)as f:
        tr=f['xf'][:n]
        assert np.allclose(f['opening'][:n],q[:,:,6])
    return q,tr
def inputs(q,tr):
    hand=tr[:,:,6]
    centre=hand[...,3]+.12*hand[...,0]
    camera=centre@E[:,:3].T+E[:,3]
    rot=E[:,:3]@hand[...,:3]
    u=np.concatenate([q,camera,rot.reshape(len(q),2,9)],-1)
    return u.astype('f')

def jac(tr):
    # Derivative of current finger-centre projection wrt six joint angles, never a measured signal.
    c=tr[:,:,6,:,3]+.12*tr[:,:,6,:,0]
    axis=(tr[:,:,1:7,:,:3]@AXES[...,None])[...,0]
    delta=np.cross(axis,c[:,:,None,:]-tr[:,:,1:7,:,3])
    cam=c@E[:,:3].T+E[:,3]
    dir=delta@E[:,:3].T
    proj=(dir[...,:2]-(cam[:,:,:2]/cam[:,:,2:])[:,:,None,:]*dir[...,2:])*(358.64218/cam[:,:,None,2:])
    return proj.astype('f')

def tracked(tr,open_signal,correction):
    # Propagate residual joint response in the parent frame, including each jaw separately.
    # The axis order comes from the same kinematic chain as scripts/dreamtrue/fk.py.
    n=len(tr)
    rx=tr[...,:3].astype('d')
    tx=tr[...,3].astype('d')
    dr=Rotation.from_rotvec((correction[:,:,:6,None]*AXES).reshape(-1,3)).as_matrix().reshape(n,2,6,3,3)
    rr=rx.copy();tt=tx.copy()
    starts=(-.01+.055*open_signal).clip(0.,.04765)
    gap=(starts[...,None]+correction[:,:,6:]).clip(0.,.04765)
    for i in range(1,10):
        j=i-1 if i<7 else 6
        motion=rr[:,:,j]@rx[:,:,j].swapaxes(-1,-2)
        tt[:,:,i]=tt[:,:,j]+(motion@(tx[:,:,i]-tx[:,:,j])[...,None])[...,0]
        rr[:,:,i]=motion@rx[:,:,i]
        if i<=6:
            rr[:,:,i]=rr[:,:,i]@dr[:,:,i-1]
        elif i in (7,8):
            amount=(gap[...,i-7]-starts)*(1 if i==7 else -1)
            tt[:,:,i]+=amount[...,None]*rr[:,:,6,:,1]
    matrices=np.concatenate((rr,tt[...,None]),-1).astype('f')
    opening=np.clip((gap.mean(-1)+.01)/.055,0.,1.)
    return matrices,opening.astype('f')

class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.photo=nn.Sequential(conv(5,32,5,2),stage(32,2),conv(32,48,3,2),stage(48,2),
            conv(48,64,3,2),stage(64,1),conv(64,96,3,2),stage(96,1),nn.Flatten(),nn.Linear(16*96,80),nn.LayerNorm(80))
        self.embed=nn.Sequential(nn.Linear(19*3+80+2+3,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,144),nn.LayerNorm(144))
        self.filter=nn.GRU(144,160,2,batch_first=True)
        self.read=nn.Sequential(nn.Linear(304,160),nn.SiLU(),nn.Linear(160,10))
        nn.init.zeros_(self.read[-1].bias);nn.init.normal_(self.read[-1].weight,std=.001)
    def forward(self,first,top,x):
        b,t=x.shape[:2]
        h=self.photo((first*2-1).contiguous(memory_format=torch.channels_last)).float()
        x=x.transpose(1,2).reshape(b*2,t,19)
        v=x-prev(x,1)
        a=v-prev(v,1)
        def expand(z):return z[:,None,None].expand(-1,2,t,-1).flatten(0,1)
        px=x[...,7:9]/x[...,9:10].clamp_min(.1)*358.64218+x.new_tensor([160.,120.])
        disp=px-expand(top)-63.5
        scale=x.new_tensor([1.,1.,1.,1.,1.,1.,.3]+[2.]*3+[.5]*9)
        data=torch.cat([x,v*scale*24.,a*scale*24.,expand(h),expand(top)/192.,disp/96.,disp.norm(dim=2,keepdim=True)/96.],-1).clamp(-6.,6.)
        e=self.embed(data)
        y=self.filter(e)[0]
        pred=self.read(torch.cat([e,y],-1)).float().reshape(b,2,t,10).transpose(1,2)
        return torch.cat([pred[...,:6]*.006,pred[...,6:8]*.019],-1),pred[...,8:]
def read_response(tag,probe=False):
    chk=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert not set(chk['keys'])&set(map(key,rows('dev')+rows('test')))
    net=Response().cuda().eval()
    net.load_state_dict(chk['state'])
    return net,set(chk['keys'])

