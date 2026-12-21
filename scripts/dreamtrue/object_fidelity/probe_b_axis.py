"""Reconstruct the fixed B displacement readout from fit, never from validation examples."""
from probe_b_targets import *
import torch
torch.set_num_threads(1)
R=J/'steer16'
R.mkdir(exist_ok=True)
def read(r):
    with np.load(K/(key(r)+'.npz')) as d:return d['features'][3,0].copy()
a=np.load(J/'full_predictions.npz')
assert a['pick']==21 and a['labels'][21]=='L16_R1'
fit=sets['fit']
x=torch.tensor(np.concatenate([read(r) for r in fit]),dtype=torch.float)
y=torch.tensor(np.concatenate([gt(r)[0] for r in fit]))
s=x.std(0).clamp_min(.0001)
xm=x.mean(0);ym=y.mean(0)
x=(x-xm)/s
cov=x.T@x/len(y);rhs=x.T@(y-ym)/len(y)
reg=a['reg'][21,:3]
w=torch.zeros((len(s),3))
for j in set(reg):
    t=torch.linalg.solve(cov+torch.eye(len(s))*[.001,.01,.1,1.,10.,100.][j],rhs)
    for i,v in enumerate(reg):
        if v==j:w[:,i]=t[:,i]
W=(w/s[:,None]).T
proj=torch.linalg.qr(torch.randn((1152,32),generator=torch.Generator().manual_seed(133)))[0]
G=(W[:,:1152].reshape(3,1,1,1152)/300+(W[:,1152:].reshape(3,5,5,32)@proj.T).repeat_interleave(3,1).repeat_interleave(4,2)/12).flatten(1).double()
def steer(v):return G.T@torch.linalg.solve(G@G.T,v)
h=steer(G.new_tensor([.05,0,0]))
u=h.view(300,-1)[:,torch.randperm(1152,generator=torch.Generator().manual_seed(31139))].flatten()
u=u-steer(G@u)
u*=h.norm()/u.norm()
print('reg',reg,'x,rand',G@h,G@u,'norm',h.norm(),u.norm(),'rms,max',h.square().mean().sqrt(),h.abs().max())
err=[]
for i,r in enumerate(sets['test']):
    assert a['keys'][i]==key(r)
    z=(torch.tensor(read(r)).float()-xm)@W.T+ym[:3]
    err.extend((z.numpy()-a['pred'][21,a['groups']==i,:3]).flatten())
print('max reproduction err, mm',1000*np.max(np.abs(err)))
assert np.max(np.abs(err))<.001
np.savez(R/'axis.npz',G=G.float().numpy(),x=h.float().numpy(),rand=u.float().numpy(),reg=reg,max_err_mm=1000*np.max(np.abs(err)),W=W.numpy(),xmean=xm.numpy(),ymean=ym[:3].numpy())

