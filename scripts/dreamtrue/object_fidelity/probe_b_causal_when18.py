"""B4000: edit each trajectory in an interval, free evolution afterwards.
No tracking outcomes are used to choose trajectories. Frames must be trackable
in all signs of all variants. Exact per-video timing and counts are retained.
"""
from probe_b_causal_score import *
from probe_b_split import sets
from probe_b_causal_all60 import safe
import argparse
def readpair(r,tag,mode):
    k=key(r)
    p=out/'reliability'/tag/(k+'.json')
    if not p.is_file():return None
    track=json.loads(p.read_text())
    before='native3'if mode=='transfer' else 'base'
    with np.load(out/before/(k+'.npz'))as fi:first=str(fi['first']);n=int(fi['n'])
    take=np.ones(n,dtype=bool)
    pair=[];arms=[];jaw=[];shape=[];sim=[];mass=[];center=[]
    for sign in 'pn':
        z=out/(tag+sign)/(k+'.npz')
        with np.load(z) as f:
            assert first==str(f['first']) and int(f['n'])==n
            cfg=json.loads(str(f['settings']))
            assert cfg['layer']==18 and cfg['axis']==2 and cfg['gain']==1 and cfg['sign']==(1 if sign=='p' else -1)
            assert cfg['predicted_support']=='xyloc18' and cfg['regressor']=='xyreg18'
            assert not cfg['turn'] and not cfg['opposite_half']
            if tag in ('gate','gater'):
                assert not cfg['random'] and cfg['gate']==('projected' if tag=='gate' else 'permuted')
            else:assert cfg['random']==tag.endswith('r')
            assert cfg['start']==.4 and cfg['stop']==(.65 if 'cut' in tag else 1.)
            if tag.startswith('xp'):assert cfg['lo']==8*int(tag[-1])-7 and cfg['hi']==8*int(tag[-1])
            else:assert cfg['lo']==1 and cfg['hi']==24
            if mode=='transfer':assert cfg['checkpoint']==3000 and cfg['controller']==4000
            a=f['track']
            if 'cut' in tag:
                assert np.all(a[np.arange(1,len(a)+1)*4>=n*.65,:,0]==0)
            mass.append(float(np.sum(a[...,0])))
        v=json.loads(z.with_suffix('.json').read_text())
        a=np.array(v['area0']);b=np.array(v['area'])
        tr=np.array([[u if u is not None else [None]*5 for u in line]for line in v['tracks']],float)
        take &= (a>60)&(b>60)&(b/a.clip(1)<2)&(b/a.clip(1)>.5)&np.isfinite(tr[:,0,0])
        pair.append(tr[:,0,0]);arms.append(tr[:,1,2]);jaw.append(tr[:,2,2])
        shape.append(np.asarray(track[sign]['shape'],float));sim.append(np.asarray(track[sign]['sim'],float))
        center.append(np.asarray(v['mask_x'])[:,0])
    return dict(ok=take,disp=pair[0]-pair[1],ctr=center[0]-center[1],arm=np.array(arms),jaw=np.array(jaw),iou=np.array(shape),texture=np.array(sim),budget=safe(mass))
def compare(r,tags,mode):
    rows={tag:readpair(r,tag,mode)for tag in tags}
    if any(v is None for v in rows.values()):return None
    ok=np.logical_and.reduce([v['ok']for v in rows.values()])
    n=len(ok);frame=np.arange(n)
    sets_={'early':(frame<.20*n),'on':(frame>=.48*n)&(frame<.65*n),'after12':(frame>=np.ceil(.65*n)+12),'after32':(frame>=np.ceil(.65*n)+32),'last':frame>=np.ceil(.65*n)}
    result=dict(id=r['episode_index'],task=r['task'],n=n)
    for name,s in sets_.items():
        take=ok&s
        q=result[name]=dict(frames=int(np.sum(s)),count=int(np.sum(take)))
        for tag,v in rows.items():
            q[tag]=dict(dx=safe(v['disp'][take]),center=safe(v['ctr'][take]),arm=safe(v['arm'][:,s]),jaw=safe(v['jaw'][:,s]),iou=safe(v['iou'][:,take]),texture=safe(v['texture'][:,take]),budget=v['budget'])
    return result
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['pulse','rounds','transfer'])
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    mode=args.mode
    tags={'pulse':['xh18cut','xh18cutr','xh18','xh18r'],'rounds':['xp1','xp2','xp3','xh18'],'transfer':['xt3','xt3r']}[mode]
    blind=[920192,920242,920041,920143,920090,920294,920096,920190,920196]
    ids=blind if mode=='pulse' else [920180,920030,920083]
    all_rows=sets['test' if mode=='pulse' else 'dev']
    data=[compare(r,tags,mode)for r in all_rows if r['episode_index']in ids]
    rows=[r for r in data if r]
    print(mode,tags,len(rows))
    if not rows:return
    def get(rs,name,tag,field='dx'):return safe([r[name][tag][field] for r in rs])
    for e in ['on','after12','after32']if mode=='pulse' else ['last']:
        for group in [ids[:6],ids[6:]]if mode=='pulse' else [ids]:
            g=[r for r in rows if r['id'] in group]
            for r in g:print(e,r['id'],r[e]['count'],np.round(np.asarray([r[e][tag]['dx']for tag in tags],float),3))
            if g:print('means',e,np.round(np.asarray([[get(g,e,tag,k)for k in ['dx','center','jaw','iou']]for tag in tags],float),3))
    if args.save:
        assert len(rows)==len(ids)==len(data)
        p=out/('layer18_'+mode+'.json')
        text=json.dumps(dict(experiment=mode,tags=tags,rows=rows),indent=1,allow_nan=False)
        if p.exists():assert p.read_text()==text
        else:p.write_text(text)
if __name__=='__main__':main()
