"""Put back the unedited layer-24 change only in the candidate 32-d subspace.
All motion comparisons use the *same* visible frames for each intervention.
No selection by outcome, no re-fitting from these videos.
"""
from probe_b_causal_when18 import *
def contents(r,rec):
    name=key(r);f=out/'gatep'/(name+'.npz')
    for tag in ['gate','gater']:
        num=den=0.
        for k in 'pn':
            with np.load(out/(tag+k)/(name+'.npz'))as fi:
                x=fi['transmission']
                den+=float(x[...,0].sum());num+=float(x[...,1].sum())
                assert num<=den*1.0001
        rec[tag+'_energy']=num/den if den else None
def describe(rows):
    avg={}
    for t in ('xh18','gate','gater'):
        avg[t]={k:safe([r['last'][t][k]for r in rows]) for k in ['dx','center','arm','jaw','iou','texture']}
    avg['cancelled']=avg['xh18']['dx']-avg['gate']['dx']
    avg['random_cancelled']=avg['xh18']['dx']-avg['gater']['dx']
    avg['share']=avg['cancelled']/avg['xh18']['dx'] if abs(avg['xh18']['dx'])>.1 else None
    avg['energy']=safe([r['gate_energy'] for r in rows])
    avg['count']=len(rows)
    return avg
if __name__=='__main__':
    dev='--dev'in sys.argv
    tags=['xh18','gate','gater']
    sample=[920083,920180,920030]if dev else [920192,920242,920041,920143,920090,920294,920096,920190,920196]
    pool=sets['dev'if dev else'test']
    rows=[]
    for i in sample:
        r=next(r for r in pool if r['episode_index']==i)
        v=compare(r,tags,'gate')
        if v is not None:
            contents(r,v);rows.append(v)
            print(i,v['last']['count'],v['last']['frames'],np.round([v['last'][t]['dx']for t in tags],3),round(v['gate_energy'],4))
    if len(rows)==len(sample):
        parts=[rows] if dev else [rows[:6],rows[6:]]
        summary=[describe(g)for g in parts]
        print(json.dumps(summary))
        if '--save'in sys.argv:
            path=out/('layer18_gate'+('dev'if dev else'test')+'.json')
            d=json.dumps(dict(tags=tags,rows=rows,summary=summary),indent=1,allow_nan=False)
            if path.exists():assert d==path.read_text()
            else:path.write_text(d)
