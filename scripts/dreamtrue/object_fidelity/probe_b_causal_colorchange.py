"""Secondary velocity check from independent uncompressed color components.
The first frame defines the object's hue. Visibility is common to all four signs.
Do not replace untracked frames. No prediction, adaptation, or shot selection.
"""
import json,numpy as np,sys
from probe_b_causal_all60 import sets,out,key,safe,Path
def med(x):return float(np.median(x))
def score(r,main,rand,periods=(.25,.35,.60,.70,.9,1.)):
    colors=[]
    for arm in [main,rand]:
        f=out/'color_check'/arm/(key(r)+'.json')
        if not f.exists():return None
        a=json.loads(f.read_text())
        x=np.array(a['x'],float)
        colors.append(x)
    assert np.allclose(colors[0][0],colors[1][0],equal_nan=True)
    X=np.concatenate((colors[0],colors[1][1:]),axis=0)
    t=X.shape[1]
    good=np.isfinite(X).all(0)
    d0,d1,d2,d3,d4,d5=[round(t*a) for a in periods]
    def band(i,j):
        ix=(np.arange(t)>=i)&(np.arange(t)<j)&good
        if ix.sum()<.5*(j-i):return None
        return np.median(X[:,ix],axis=1)
    start,active,end=band(d0,d1),band(d2,d3),band(d4,d5)
    if start is None or end is None:return None
    v=end-start
    st={'id':r['episode_index'],'dx':v.tolist(),'direct':float(v[1]-v[2]),'random':float(v[3]-v[4]),
        'paired':float(v[1]-v[2]-v[3]+v[4]),'measured':int(good.sum()),'n':t}
    if active is not None:
        st['ramp']=(active-start).tolist()
        st['later']=(end-active).tolist()
    # Whole video, velocity difference across 12 frames, without choosing the
    # highest-scoring interval. A diagnostic for propagation, not an output loss.
    ok12=good[:-12]&good[12:]&(np.arange(t-12)>=t*.35)
    dv=X[:,12:]-X[:,:-12]
    m=dv[:,ok12]
    if m.shape[1]:
        st['delta12']=np.mean(m,axis=1).tolist()
        st['p90_12px']=np.quantile(abs(m[1]-m[2]),.90).item()
        st['r90_12px']=np.quantile(abs(m[3]-m[4]),.90).item()
    return st
if __name__=='__main__':
    rows=[r for r in sets['test']if r['trajectory_kind']=='perturbed']
    records=[score(r,'live24','live24r')for r in rows]
    kept=[r for r in records if r]
    assert len(rows)==60
    stats={k:safe([v[k]for v in kept if k in v])for k in ['direct','random','paired','p90_12px','r90_12px']}
    print(len(kept),stats)
    print([(r['id'],np.round(r['dx'],1).tolist())for r in kept if r['id']in (920096,920041,920190,920091)])
    result=dict(rows=kept,summary=stats)
    path=out/'live24_color_displacement.json'
    text=json.dumps(result,indent=1,allow_nan=False)
    if '--save'in sys.argv:
        assert len(list((out/'live24rn').glob('*.npz')))==60
        if path.exists():assert path.read_text()==text
        else:path.write_text(text)

