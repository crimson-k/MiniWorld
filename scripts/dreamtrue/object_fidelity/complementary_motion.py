"""Offline validation runner for causal complementary filtering.
Only predicted visual poses and predicted local motion enter tracking.
GT is opened separately in audit_contact_transport.py.
"""
from pathlib import Path
import os,numpy as np
def so3(M):
    u,s,v=np.linalg.svd(M)
    u[...,:,-1]*=np.linalg.det(u@v)[...,None]
    return u@v
def blend(visual,local,A,k,gain=.18,robust=False):
    # Share the visual centre across the two trajectories.
    first=visual[0,3:6]
    U=local[:,6:15].reshape(-1,3,3)
    pv=local[:,:3]+(U@(first-local[:,3:6])[...,None])[...,0]
    W=visual[:,6:15].reshape(-1,3,3)
    candidates=np.concatenate([W,visual[:,:3,None]],axis=-1)
    phys=np.concatenate([U,pv[...,None]],axis=-1)
    ref=np.concatenate([np.eye(3),first[:,None]],axis=-1)
    z=[ref]
    identity=np.eye(3)
    for i in range(1,len(pv)):
        pred=A[i]@z[-1];pred[:,3]+=k[i]
        vision=candidates[i].copy()
        g=gain
        if robust:
            # A discrepant new view should not immediately rewrite the orientation.
            d=np.linalg.norm(pred[:,:3]-vision[:,:3])*.023 + np.linalg.norm(pred[:,3]-vision[:,3])
            g=gain*min(1.,.007/max(d,1e-7))
            pred=pred*.93+phys[i]*.07
        z.append(g*vision+(1.-g)*pred)
    z=np.stack(z)
    out=visual.copy()
    out[:,:3]=z[:,:,3];out[:,6:15]=so3(z[:,:,:3]).reshape(len(z),9)
    return out
def main():
    base=Path(os.environ['runroot']);inp=base/'measuredTrust_1600_dt4'
    loc=base/'slipFitphysical_4300_contact'
    paths=sorted(inp.glob('*.npy'))
    assert len(paths)==48
    opts=[('filterFwd',.20,False,False),('filterCor',.20,True,False),('filterMed',.08,True,False),('filterInc',.20,False,True)]
    for tag,*_ in opts:(base/tag).mkdir(exist_ok=False)
    for i,p in enumerate(paths):
        v=np.load(p);l=np.load(loc/p.name)
        with np.load(loc/(p.stem+'.npz'))as f:A,k=f['A'],f['k']
        for tag,g,r,step in opts:
            U=l[:,6:15].reshape(-1,3,3);j=np.maximum(np.arange(len(v))-1,0)
            L=U@U[j].transpose(0,2,1)if step else A
            b=l[:,:3]-(L@l[j,:3,None])[:,:,0]if step else k
            y=blend(v,l,L,b,g,r)
            if i==0:
                t=len(y)//2
                np.testing.assert_allclose(y[:t],blend(v[:t],l[:t],L[:t],b[:t],g,r))
            np.save(base/tag/p.name,y)
if __name__=='__main__':main()

