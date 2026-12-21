"""Decode rendered motion from the frozen B network. Fit on generated-video targets only.
Select layers using the 48 development movies, never the alternate-noise pass.
"""
from probe_b_score import *
import probe_b_score as src
from pathlib import Path
import hashlib
torch.set_num_threads(1)
base=Path(os.environ["new"])
def group_mean(x,g):
    return np.bincount(g,weights=x)/np.bincount(g)
def mag(x):return np.linalg.norm(x,axis=-1)*100
def delta(x,g):
    y=x.copy()
    y[1:]-=x[:-1]*(g[1:]==g[:-1])[:,None]
    return y
def perr(p,y,g):
    return np.stack([group_mean(mag(p-y),g),group_mean(mag(delta(p-y,g)),g),group_mean(abs(p[:,0]-y[:,0])*100,g)],1)
def track(r,tag):
    folder={'fit':'seed42','dev':'seed42','alt':'seed43'}.get(tag)
    k=key(r)
    path=(base/folder if folder else J/'observed')/(k+'.npz')
    with np.load(path) as f:
        p=f['video'][::4].astype('f')
        if tag in ('fit','dev'):
            with np.load(K/path.name) as cache:
                if 'latent_hash' in cache:assert f['latent_hash']==cache['latent_hash']
                else:assert k=='dump_bin_bigbin__305'  # replay verified all 49 activations directly
    assert len(p)==1+(r['raw_length']-1)//4 and np.isfinite(p).all()
    return p[1:]-p[0]
def pack(rr,alt):
    if alt:src.K=base/'seed43'
    try:return src.packets(rr)
    finally:src.K=K
def scan(pilot):
    data={k:list(v) for k,v in sets.items()}
    if pilot:
        for name in ['fit','dev']:
            data[name]=[r for r in data[name] if (base/'seed42'/(key(r)+'.npz')).exists()][:2]
        data['test']=[r for r in data['test'] if r['source_episode_index']>=920000][:2]
    else:
        assert len({r['pair']for v in data.values()for r in v})==300
        assert not (set(r['pair'] for r in data['test']) & set(r['pair']for v in ['fit','dev'] for r in data[v]))
    assert all(data.values())
    print('split', {k:len(v) for k,v in data.items()})
    v={t:np.concatenate([track(r,t) for r in rr]) for t,rr in data.items()}
    packs={t:pack(rr,False) for t,rr in data.items()}
    print('features ready')
    dev=[];pred=[];reg=[]
    for i,tag in enumerate(labels):
        xx={t:select(packs[t][0],i)for t in data}
        # Same estimator, development-chosen regularization as the GT probe.
        te,d,s=ridge((xx['fit'],v['fit']),(xx['dev'],v['dev']),(xx['test'],None),'cuda')
        assert np.isfinite(te).all()
        dev.append(perr(d,v['dev'],packs['dev'][1]).mean(0))
        pred.append(te);reg.append(s)
        if i%7==6:print(i,tag,dev[-1])
    dev=np.asarray(dev)
    pick=int(dev[:49,0].argmin())
    ids=[key(r)for r in data['test']]
    print('selected',labels[pick],dev[pick],'peak',torch.cuda.max_memory_reserved()/2**20)
    np.savez(base/('screen_pilot.npz' if pilot else 'screen.npz'),pred=np.stack(pred),target=v['test'],groups=packs['test'][1],dev=dev,reg=reg,pick=pick,labels=labels,keys=ids)
def paired():
    screen=np.load(base/'screen.npz')
    k=int(screen['pick'])
    idx=[i for i,r in enumerate(sets['test'])if r['source_episode_index']>=920000]
    rows=[sets['test'][i] for i in idx]
    assert len(rows)==60
    keep=np.isin(screen['groups'],idx)
    target=np.concatenate([track(r,'alt') for r in rows])
    alt,g=pack(rows,True)
    y=screen['target'][keep]
    # Refit precisely the same 49 linear maps, using the same training and development images.
    fit,dev=[pack(sets[s],False)[0] for s in ['fit','dev']]
    fit_y,dev_y=[np.concatenate([track(r,s)for r in sets[s]]) for s in ['fit','dev']]
    forecasts=[]
    for i in range(len(labels)):
        t,_,s=ridge((select(fit,i),fit_y),(select(dev,i),dev_y),(select(alt,i),None),'cuda')
        assert np.array_equal(s,screen['reg'][i])
        forecasts.append(t)
    first=screen['pred'][:,keep];other=np.asarray(forecasts)
    assert np.allclose(first[-1],other[-1],atol=1.e-4),float(abs(first[-1]-other[-1]).max())
    diff=target-y
    paired=np.asarray([perr(v,diff,g)for v in other-first])
    np.savez(base/'paired.npz',pred43=other,pred42=first,observed43=target,observed42=y,keys=screen['keys'][idx],groups=g,pick=k,errors=paired,labels=labels)
    print('paired error',labels[k],paired[k].mean(0),'constant',perr(np.zeros_like(diff),diff,g).mean(0))
if __name__=='__main__':
    if sys.argv[1]=='paired':paired()
    else:scan(sys.argv[1]=='pilot')

