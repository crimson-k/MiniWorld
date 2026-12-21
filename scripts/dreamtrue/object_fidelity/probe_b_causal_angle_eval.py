"""Paired visible hammer orientation from the conspicuously colored tip and shaft.
Commands, noise and input image are fixed. Matching reads generated images only.
GT below is for offline error diagnostics, never for intervention or selection.
"""
from probe_b_causal_hammer import record
from probe_b_causal_reliability import *
from probe_b_causal_all60 import safe
from probe_b_split import sets
def measure(r):
    k=key(r)
    tags=['base','turnH1p','turnH1n','turnH1rp','turnH1rn']
    files=[out/t/(k+'.npz')for t in tags]
    if not all(p.is_file() for p in files):return
    for tag,f in zip(tags[1:],files[1:]):
        with np.load(f)as z:
            a=json.loads(str(z['settings']))
            assert a['turn'] and a['layer']==18 and a['gain']==2 and a['start']==.25
            assert a['sign']==(1 if tag.endswith('p')else -1) and a['random']==tag.startswith('turnH1r')
    relfile=out/'reliability'/'turnH1'/(k+'.json')
    if not relfile.is_file():return
    rel=json.loads(relfile.read_text())
    d=np.array([record(r,t)for t in tags])
    n=d.shape[1]
    raw=record(r,'GT')[:n]
    assert len(raw)==n
    theta=d[:,:,2]-np.nanmedian(d[:,:8,2],1,keepdims=True)
    true=raw[:,2]-np.nanmedian(raw[:8,2])
    valid=np.isfinite(theta).all(0)
    ma=[]
    for f in files[:3]:
        with np.load(f)as z:ma.append(z['m'][:,0])
    def rigid(i,j):
        p,q=d[j,i],d[0,i]
        # theta is positive when lower end points right. CV warps use positive
        # CCW. Move the detected tip to where it was in B, then rotate the mask.
        T=cv2.getRotationMatrix2D(tuple(p[:2]),float(q[2]-p[2]),1.)
        T[:,2]+=q[:2]-p[:2]
        w=cv2.warpAffine(ma[j][i],T,(320,240),flags=cv2.INTER_NEAREST)>127
        a=ma[0][i]>127
        return (w&a).sum()/max(1,(w|a).sum())
    aligned=np.full((2,n),np.nan)
    for i in np.flatnonzero(valid):
        for j in [1,2]:aligned[j-1,i]=rigid(i,j)
    def band(begin,end):
        ix=(np.arange(n)>=begin)&(np.arange(n)<end);ok=valid&ix
        entry={'count':int(ok.sum()),'n':int(ix.sum())}
        if ok.sum()<.5*ix.sum():return entry
        angle=theta[:,ok].mean(1)
        gt_ok=ok&np.isfinite(true)
        pos=d[:,ok,0].mean(1)
        entry.update(angle=angle.tolist(),pos=pos.tolist(),control=float(angle[1]-angle[2]),
            random=float(angle[3]-angle[4]),increment=float(angle[1]-angle[2]-angle[3]+angle[4]),
            same_direction=bool(angle[1]>angle[0]>angle[2]),
            arm=safe([np.asarray(rel[s]['arm'],float)[ix] for s in 'pn']),
            jaw=safe([np.asarray(rel[s]['tip'],float)[ix] for s in 'pn']),
            rigid_iou=safe(aligned[:,ok]),translated_iou=safe([np.asarray(rel[s]['shape'],float)[ok]for s in 'pn']))
        if gt_ok.sum()>=.5*ix.sum():
            entry.update(gt=safe(true[gt_ok]),paired=theta[:,gt_ok].mean(1).tolist(),gt_frames=int(gt_ok.sum()))
        return entry
    o=dict(id=r['episode_index'],key=k,n=n,start=band(0,n*.20),contact=band(n*.47,n*.64),
        end=band(n*.65,n),track=[finite(a)for a in theta],target=finite(true))
    if o['id']==920190:o['known']=band(95,113)
    return o
def main_eval():
    dev='--dev'in sys.argv
    test=sets['dev'if dev else'test']
    test=[r for r in test if r['trajectory_kind']=='perturbed' and r['task']=='beat_block_hammer' and (not dev or r['episode_index'] in (920180,920175))]
    assert len(test)==(2 if dev else 10)
    results=[measure(r) for r in test]
    rows=[r for r in results if r]
    for r in rows:
        print(r['id'],[(k,r[k]['count'],r[k]['n'],np.round(np.asarray([r[k].get(a)for a in ('control','random','jaw','translated_iou','rigid_iou')],float),2))for k in ['contact','end']])
        if 'known'in r:print('F95:112',r['known'])
    summary={}
    for k in ('start','contact','end'):
        vals=[r[k]for r in rows if 'angle'in r[k]]
        if not vals:continue
        s={a:safe([r[a]for r in vals]) for a in ('control','random','jaw','arm','translated_iou','rigid_iou','increment')}
        s.update(eligible=len(vals),same=sum(r['same_direction']for r in vals))
        summary[k]=s;print(k,s)
    if '--save'in sys.argv:
        assert len(rows)==len(test)
        path=out/('hammer18_'+('dev' if dev else 'test')+'.json')
        s=json.dumps(dict(rows=rows,summary=summary),indent=1,allow_nan=False)
        if path.exists():assert path.read_text()==s
        else:path.write_text(s)
if __name__=='__main__':main_eval()
