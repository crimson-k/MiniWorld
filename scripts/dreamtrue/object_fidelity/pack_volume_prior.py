"""Fit the distribution of resting orientations on the 432 training videos.
Save only neural field parameters, global resting orientations and residual statistics.
"""
from prepare_surface_labels import train_examples,key,root as data
from fit_causal_surface import root
from common import E
import numpy as np,sys,torch
def pack(tag,probe):
    obj=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert set(obj['keys'])==set(map(key,train_examples()))
    with np.load(data/'ray_labels.npz')as f:
        assert f['keys'].flatten().tolist()==obj['keys']
        idx=np.array([np.flatnonzero(f['group']==i)[0]for i in range(len(obj['mapping']))])
        p=f['P'][idx]
        r=f['R'][idx]
    ordinal=np.asarray(obj['mapping'])
    selected=range(len(obj['bounds']))
    bases=[];heights=[]
    for j in selected:
        orient=E[:,:3].T@r[ordinal==j]
        v=orient[:,2,:]
        fallback=np.argmin(np.linalg.norm(v-np.median(v,axis=0),axis=1))
        basis=orient[fallback]
        heights.append(np.median(((p[ordinal==j]-E[None,:,3])@E[:,:3])[:,2]))
        bases.append(basis)
    z={k:obj[k]for k in ('volume','bounds','steps')}
    z['base']=torch.from_numpy(np.stack(bases))
    z['height']=torch.tensor(heights)
    z['keys']=obj['keys']
    if probe:
        # Evaluate only the view that was optimised on the pilot.
        for k in ('volume','bounds','base','height'):z[k]=z[k][:1].expand(len(z['base']),*z[k].shape[1:]).clone()
    print('support heights',np.round(heights,4).tolist())
    out=root/(tag+'_prior.pt')
    with out.open('xb')as f:torch.save(z,f)
if __name__=='__main__':pack(sys.argv[1],'--probe'in sys.argv)

