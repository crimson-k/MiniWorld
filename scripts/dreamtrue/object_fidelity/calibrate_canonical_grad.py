"""Per-effective-batch pre-clip gradient norms. Calibration and retest are scene disjoint."""
import pathlib,os,json,numpy as np
root=pathlib.Path(os.environ['run'])/'grad_calibration'
raw=[json.loads((root/f'batch_{i:02}.json').read_text()) for i in range(12)]
assert len({r['step'] for r in raw})==1
assert len({v[0] for r in raw for v in r['windows']})==192
assert all(r['role']==('calibration' if i<6 else 'validation')for i,r in enumerate(raw))
def matrices(tag):
    rows=[r['matrices'][tag] for r in raw]
    assert all(z['layers']==rows[0]['layers'] for z in rows)
    return np.array([z['gram']for z in rows])
g=matrices('common')
n=np.sqrt(g.diagonal(axis1=1,axis2=2))
cos=g/n[:,None,:]/n[:,:,None]
ratio=n[:,1:]/n[:,0:1]
assert np.isfinite(ratio).all()
base=np.median(ratio[:6],axis=0)
def stats(v):
    return dict(median=np.median(v,axis=0).tolist(),mean=v.mean(0).tolist(),
                min=v.min(0).tolist(),max=v.max(0).tolist())
out=dict(step=raw[0]['step'],shared=raw[0]['matrices']['common']['layers'],
         units='per GBS=16; 6 calibration updates + 6 scene-disjoint retest updates; both divided by flow on the exact same intersection',
         norms=stats(n),cosine=stats(cos[:,[0,0,1],[1,2,2]]),loss=stats(np.array([r['loss']for r in raw])),groups={})
for name,w in [('original',np.array([.01,.01]))]+[(str(x),x/100/base)for x in [10,20,5]]:
    split={}
    for part,ix in [('cal',slice(0,6)),('retest',slice(6,None))]:
        pair=ratio[ix]*w
        combined=np.sqrt(np.einsum('i,bij,j->b',w,g[ix,1:,1:],w))/n[ix,0]
        total=np.sqrt(np.einsum('i,bij,j->b',np.r_[1,w],g[ix],np.r_[1,w]))/n[ix,0]
        split[part]=stats(np.column_stack((pair,combined,total)))
    out['groups'][name]=dict(weights=w.tolist(),**split)
    print(name,w,'cal, retest (rec, corr, resultant, net)',split['cal']['median'],split['retest']['median'])
print('cosine',out['cosine'],'shared',out['shared'])
print('norm',out['norms'])
(root/'summary.json').write_text(json.dumps(out,indent=2))
