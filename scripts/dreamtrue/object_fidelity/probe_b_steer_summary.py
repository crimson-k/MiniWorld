from probe_b_steer_pixel import *
def summary(id,phase):
    ms=[phase+m for m in 'RLPN']
    files=[R/m/(str(id)+'.tracks.json') for m in ms]
    if not all(p.is_file() for p in files):return
    d=[json.loads(p.read_text())for p in files]
    assert all(q['firstmax']==0 for q in d)
    ref=np.asarray(d[0]['reference'])
    n=len(ref)
    c=np.asarray([q['estimate']for q in d])
    coords=np.asarray([q['view_cm']for q in d])
    activ=[];norm=[];actual=[]
    for m in ms:
        a=np.load(R/m/(str(id)+'.npz'))
        activ.append(a['cm'].mean((0,1)).tolist())
        norm.append(float(a['norm'][...,1].mean()))
        actual.append(float(a['ctrl'].mean()))
    tr=np.array([[[v if v is not None else [np.nan]*5 for v in row]for row in q['tracks']]for q in d])
    def diff(a,b):
        dd=c[a]-c[b]
        dd-=dd[0]
        cm=coords[a]-coords[b]
        cm-=cm[0]
        mask=np.isfinite(tr[a,:,:,0])&np.isfinite(tr[b,:,:,0])
        mask[0]=False
        lkx=(tr[a,:,:,0]-tr[b,:,:,0])
        lkabs=(tr[a,:,:,2]+tr[b,:,:,2])*.5
        def over(v,fun):return [float(fun(v[:,j][mask[:,j]])) if mask[:,j].sum() else None for j in range(3)]
        return dict(horiz=float(dd[1:,0].mean()),end=float(dd[-8:,0].mean()),cm=float(cm[1:,0].mean()),endcm=float(cm[-8:,0].mean()),absolute=float(abs(dd[1:,0]).mean()),p95=float(np.percentile(abs(dd[1:,0]),95)),pair=over(lkx,np.mean),absPair=over(abs(lkx),np.mean),magnitude=over(lkabs,np.mean),p95mag=over(lkabs,lambda v:np.percentile(v,95)),counts=mask.sum(0).tolist(),right=float((c[a,-8:,0]-c[a,0,0]).mean()),left=float((c[b,-8:,0]-c[b,0,0]).mean()),xpos=(c[a,:,0]-c[a,0,0]).round(3).tolist(),xneg=(c[b,:,0]-c[b,0,0]).round(3).tolist())
    return dict(id=id,n=n,task=d[0]['task'],phase=phase,base=float((ref[-8:,0]-ref[0,0]).mean()),base_trace=(ref[:,0]-ref[0,0]).round(3).tolist(),direction=diff(0,1),random=diff(2,3),activation=activ,activation_norm=norm,randprojection=actual)
def aggregate(rs):
    print('ids',*[q['id']for q in rs])
    for group in ('direction','random'):
        v=[q[group]for q in rs]
        print(group,'direction/endpoint/cm/abs/95/lk/lkabs/mag/95th/support')
        for k in 'horiz end cm endcm absolute p95 pair absPair magnitude p95mag counts'.split():
            print(k,np.nanmean(np.array([t[k]for t in v],float),0).round(5))
    print('edit',np.mean([q['activation']for q in rs],0).round(5),np.mean([q['activation_norm']for q in rs],0))
    for q in rs:
        v=q['direction'];a=q['random']
        print(q['id'],np.round([q['base'],v['left'],v['right'],v['horiz'],a['horiz'],v['pair'][0],v['magnitude'][2],a['magnitude'][2]],3))
if __name__=='__main__':
    full=[]
    for phase in ('1','24'):
        active=[r for id in ids if (r:=summary(id,phase)) is not None]
        if active:aggregate(active);full.extend(active)
    if full:(R/'comparison.json').write_text(json.dumps(full,allow_nan=False))

