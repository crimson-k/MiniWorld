"""Offline projection of the intervention onto the object's original direction.
Image measurements never enter the intervention. All four signed clips must have
a usable RGB track, and the baseline must have moved >=15 pixels since frame 0.
"""
import numpy as np, sys, os, json
from pathlib import Path
out=Path(os.environ['cause'])
def good(a):return np.round(a,3).tolist()
def avg(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else None
def series(t,name):
    f=out/t/(name+'.json')
    if not f.exists():return
    a=json.loads(f.read_text())
    pose=np.array(a['base']);d=pose-pose[0]
    scale=np.linalg.norm(d,axis=1);u=d/scale[:,None].clip(.1)
    p=np.array(a['area']);p0=np.array(a['area0'])
    m=(scale>15)&(p0>60)&(p>60)&(p0*.5<p)&(p<2*p0)
    tracks=np.array([[v if v else [np.nan]*5 for v in row]for row in a['tracks']])
    z=tracks[:,0,:2]
    axy=np.sum(u*z,1)
    cross=np.sum(u[:,::-1]*z*np.array([1.,-1.]),1)
    ok=m&np.isfinite(axy)
    reader=(np.array(a['readout'])-pose)*u
    return dict(along=axy,cross=cross,ok=ok,pose=reader.sum(1),motion=scale,arm=tracks[:,1,2],jaw=tracks[:,2,2],
                displacement=d,obs=pose,xy=z)
def compare(tag,name):
    methods=[tag+s for s in ('p','n','rp','rn')]
    q=[series(t,name) for t in methods]
    if any(x is None for x in q):return
    for z in q:assert np.allclose(q[0]['obs'],z['obs'])
    mask=np.logical_and.reduce([z['ok']for z in q])
    def delta(a,b,attr,absolute=False):
        v=(q[a][attr]-q[b][attr])[mask]
        return avg(np.abs(v)if absolute else v)
    d0=q[0]['motion']
    summary={'id':int(name.split('__')[-1]),'key':name,'usable':int(mask.sum()),'eligible':int((d0>15).sum()),
        'total':len(mask),'motion':avg(d0[mask]),'direction':delta(0,1,'along'),'control':delta(2,3,'along'),
        'cross':delta(0,1,'cross',True),'each':[avg(z['along'][mask]) for z in q],
        'jaw':avg(np.array([z['jaw']for z in q[:2]])[:,mask]),'arm':avg(np.array([z['arm']for z in q[:2]])[:,mask]),
        'readout':delta(0,1,'pose'),'readout_ctrl':delta(2,3,'pose')}
    for j in range(4):
        path=out/'reliability'/(tag+('r'if j>=2 else ''))/(name+'.json')
        obs=json.loads(path.read_text())['pn'[j%2]]
        for label in ('sim','shape'):
            a=np.array(obs[label],dtype=float)[mask]
            summary.setdefault(label,[]).append(avg(a))
        summary.setdefault('tracks',[]).append([round(float(x),3)if np.isfinite(x)and o else None for x,o in zip(q[j]['along'],mask)])
    return summary
if __name__=='__main__':
    ids=list(map(int,sys.argv[2:]))
    result=[]
    for eid in ids:
        f=next((out/'base').glob('*__'+str(eid)+'.npz'),None)
        if f is None:continue
        s=compare(sys.argv[1],f.stem)
        if not s:continue
        result.append(s)
        print(eid,s['usable'],s['eligible'],np.round([s[x] if s[x]!=None else np.nan for x in ['motion','direction','control','readout','arm','jaw','cross']],3),flush=True)
    if len(result)==len(ids):
        summary={}
        for k in ['motion','direction','control','readout','arm','jaw','cross']:
            summary[k]=avg([s[k]for s in result if s[k]!=None])
        print('avg',summary)
        f=out/(sys.argv[1]+'_along_'+str(len(ids))+'.json')
        body=json.dumps(dict(rows=result,summary=summary),allow_nan=False)
        if f.exists():assert f.read_text()==body
        else:f.write_text(body)
