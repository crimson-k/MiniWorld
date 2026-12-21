from pathlib import Path
import os,json,sys
J=Path(os.environ['job']);K=Path(os.environ['calc']);D=Path(os.environ['data']); X=Path(os.environ['ex'])
def key(r):return r['task']+'__'+str(r['episode_index'])
def group(tag):
    f=D/'metadata_test.jsonl' if tag=='test' else X/(tag+'.jsonl')
    return list(map(json.loads,f.read_text().splitlines()))
sets={k:group(k)for k in ['fit','dev','test']}
assert [len(x) for x in sets.values()]==[432,48,120]
assert len({r['pair'] for vs in sets.values() for r in vs})==300
tasks=sorted(set(r['task'] for r in sets['test']))
def small(tag,n):
    a=[]
    for t in tasks:
        sub=[r for r in sets[tag] if r['task']==t]
        pairs=sorted(set(r['pair'] for r in sub))
        assert len(pairs)>=n
        a+=[r for r in sub if r['pair'] in pairs[:n]]
    return a
mini={k:small(k,n)for k,n in [('fit',5),('dev',1),('test',1)]}
def plan(tag,split,pool,n):
    ids=[[]for _ in range(n)];cost=[0]*n
    for r in sorted(pool,key=lambda r:-r['raw_length']):
        if (K/(key(r)+'.npz')).exists():continue
        j=cost.index(min(cost));ids[j].append(key(r));cost[j]+=r['raw_length']
    for j,l in enumerate(ids):
        (J/(tag+str(j)+'.json')).write_text(json.dumps(l))
    print(tag,split,list(map(len,ids)),cost)
if __name__=='__main__':
    n=int(sys.argv[1]);mode=sys.argv[2]
    sub=mini if mode=='early' else sets
    for split in ['test','train']:
        pool=sub[split] if split=='test' else sub['fit']+sub['dev']
        plan(mode+split,split,pool,n)
    (J/(mode+'_sets.json')).write_text(json.dumps({t:[key(r) for r in z]for t,z in sub.items()}))

