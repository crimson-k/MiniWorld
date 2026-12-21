"""Export video-level motion probe evidence, excluding raw activations."""
from probe_b_score import *
import hashlib
mode=sys.argv[1]
v=json.loads((J/(mode+'_report.json')).read_text())
r=json.loads((J/(mode+'_motion.json')).read_text())
assert r['n']==v['npert']
for k in ('test','pert','npert','pair_errors','n','calib_median'):
    if k in v:r[k if k!='n' else 'total']=v[k]
spl=json.loads((J/(mode+'_sets.json')).read_text())
r['split']=[len(spl[i]) for i in ['fit','dev','test']]
a=np.load(J/(mode+'_predictions.npz'))
table={key(u):u for u in sets['test']}
from scipy.spatial.transform import Rotation
rng=np.random.default_rng(4473)
def ci(x):
    x=np.array(x)
    return np.round([x.mean(),*np.quantile(x[rng.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])],4).tolist()
for t in r['samples']:
    j=v['ids'].index(t['id'])
    t['whole']=np.array(v['video'])[[r['trans'],r['rot'],56,57],j].round(4).tolist()
r['cases']={}
for kind,stat,pick,idx in [('position','pstat',r['trans'],0),('rotation','rstat',r['rot'],1)]:
    allx=[q for q in r['samples']if q[stat]]
    if not allx:continue
    entries=[]
    for t in allx:
        j=v['ids'].index(t['id'])
        sel=t[kind]
        a0=np.array(t[stat])
        target,gref,z,good,valid,hit,d,rb,dr=cal(table[a['keys'][j]])
        pred=a['pred'][:,a['groups']==j][:,sel]
        if idx==0:
            truth=z[sel]*100;gen=target[sel]*100;xh=pred[:,:,:3]*100
            err=norm(xh-truth)
            dist=norm(truth)
        else:
            truth=Rotation.from_matrix(dr[sel]).as_rotvec(degrees=True)
            gen=Rotation.from_matrix(rb[sel]).as_rotvec(degrees=True)
            xh=np.stack([Rotation.from_matrix(rot(p)).as_rotvec(degrees=True) for p in pred])
            err=np.stack([angle(rot(p),dr[sel])for p in pred])
            dist=norm(truth)
        side=norm(truth-gen)
        wins=err<dist[None]
        t['zero'+str(idx)]=round(float(dist.mean()),4)
        t['ahead'+str(idx)]=float(wins[pick].mean())
        entries.append([len(sel),t['id'],a0[pick,0],a0[56,0],a0[57,0],a0[pick,3],a0[pick,2],a0[pick,4],dist.mean(),wins[pick].mean()])
    e=np.asarray(entries)
    whole=np.array(v['video'])[:,np.array(v['ids'])>=920000,idx]
    ciobj={'count':len(entries),'groups':int(e[:,0].sum()),'dclean':ci(e[:,2]-e[:,3]),'dinput':ci(e[:,2]-e[:,4]),'dwhole':ci(whole[pick]-whole[56]),'zero':float(e[:,8].mean()),'beats0':float(e[:,9].mean()),'winclean':int((e[:,2]<e[:,3]).sum()),'wininput':int((e[:,2]<e[:,4]).sum())}
    r['cases'][kind]=ciobj
    print(kind,labels[pick],ciobj)
    print('largest by duration',e[np.argsort(-e[:,0])[:6]].round(3).tolist())
    print('overall',[(labels[k],np.round(v['pert'][k],3).tolist())for k in (pick,49+pick%7,56,57)])
print('paired differences',[(labels[k],np.round(v['pair_errors'][k],3).tolist())for k in (r['trans'],56,57)] if 'pair_errors' in v else None)
# On paired trajectories, only compare timestamps that exist on both sides.
# A probe that only reads start pose and does not change with the perturbation predicts a zero difference.
pairs={}; raw={}; diagnostic={}
for j,name in enumerate(a['keys']):
    row=table[name]
    group=row['pair']
    npert=row['source_episode_index']>=920000
    pair=pairs.setdefault(group,{})
    assert npert not in pair
    pair[npert]=j
    raw[j]=gt(row)
sums=[];pk0=r['trans'];pk1=r['rot']
for tag,p in pairs.items():
    jm,jc=p[True],p[False]
    y1,origin,_,r1=raw[jm];y2,origin2,_,r2=raw[jc]
    n=min(len(y1),len(y2))
    P=lambda k,j:a['pred'][k,a['groups']==j][:n]
    F=lambda v,w:v@w.transpose(0,2,1)
    dz=y1[:n,:3]-y2[:n,:3]
    dr=F(r1[:n],r2[:n])
    ed=[[norm(dz).mean()*100,angle(dr,np.eye(3)[None]).mean()]]
    for j0,j1 in [(pk0,pk1),(49+pk0%7,49+pk1%7),(56,56),(57,57)]:
        dd=P(j0,jm)[:,:3]-P(j0,jc)[:,:3]
        dR=F(rot(P(j1,jm)),rot(P(j1,jc)))
        ed.append([norm(dd-dz).mean()*100,angle(dR,dr).mean()])
    sums.append(ed)
r['paired_all']=np.mean(sums,axis=0).round(4).tolist()
print('paired changes vs GT',r['paired_all'])
# Keep all detector candidates, and show the smaller human-audited subset separately.
for code,d in [('position',0),('rotation',1)]:
    pick=r['rot' if d else 'trans']
    group=[s for s in r['samples']if s[code] and s['id']!=920094]
    if not group:continue
    ix=[pick,49+pick%7,56,57]
    desc='rstat' if d else 'pstat'
    result=np.mean([np.array(s[desc])[ix]for s in group],0)
    r['reviewed_'+code]=result.round(4).tolist()
    for s in group:
        s['review']=np.array(s[desc])[ix].tolist()
        print('screen',s['id'],s[code],np.round(s['review'],3).tolist())
    print('reviewed',code,result.round(3).tolist())
for s in r['samples']:
    if 'hammer' in s:
        idx=(np.asarray(s['frames'])>=88)&(np.asarray(s['frames'])<=128)
        qs=np.asarray(s['hammer'])[[0,1,2,3+pk1,3+49+pk1%7,59,60]][:,idx]
        print('handle sign',np.sum(qs<0,axis=1),qs.mean(axis=1))
        print('handle steps',qs.round(3).tolist())
for ix in [0,1]:
    xx=pk1 if ix else pk0
    print('controls',ix,[(labels[j],np.round(v['pert'][j][ix],3))for j in [xx,49+xx%7,56,57]])

verified=[];diff=[];unavailable=[]
for name in a['keys']:
    path=Path(os.environ['scene'])/'baseline_fields_4000'/(name+'.npz')
    with np.load(K/(name+'.npz')) as t:
        if not path.exists() or 'latent_hash' not in t.files:
            unavailable.append(name);continue
        with np.load(path)as d:
            eq=hashlib.sha256(d['latent'].astype('f2').tobytes()).hexdigest()==str(t['latent_hash'])
            (verified if eq else diff).append(name)
print('verified final latent',len(verified),len(diff),diff[:6],unavailable[:6])
r['verified']=[len(verified),len(diff),len(unavailable)]
for s in r['samples']:
    for k in ['pstat','rstat']:
        if s[k]:s[k]=[s[k][j]for j in (r['trans'] if k=='pstat' else r['rot'],56,57)]
    if 'hammer' in s:s['hammer']=[s['hammer'][k] for k in [0,1,2,3+r['rot'],59,60]]
(J/(mode+'_probe.js')).write_text('const R='+json.dumps(r,allow_nan=False,separators=(',',':'))+';\n')

