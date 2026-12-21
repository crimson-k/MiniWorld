"""Create the aligned ABC and GT input list for MiniWorld's 12.12 six-task experiments."""
import csv,json,os,hashlib
from pathlib import Path
from collections import Counter
def generate(out,root):
    rows=[json.loads(l) for l in (root/'metadata_test.jsonl').read_text().splitlines()]
    lookup={(r['task'],int(r['source_episode_index'])):r for r in rows}
    assert len(rows)==len(lookup)==120 and all(x['split']=='test' for x in rows)
    assert all(n==20 for n in Counter(k[0]for k in lookup).values())
    frames={}
    records=[]
    def add(tag,task,ep,p):
        assert p.is_file(),p
        r=lookup[task,ep]; n=frames[task,ep]
        assert r['raw_length']-n in range(4)
        records.append(dict(sample_id=f'{tag}__{task}__{ep}',task=task,episode=ep,tag=tag,
            source=str(p),frames=n,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            task_success=r['task_success'],trajectory_kind=r['trajectory_kind'],pair=r['pair']))
    for step in (4000,3000):
        for m in 'ABC':
            loc=out/f'{step}step'/m
            table=list(csv.DictReader((loc/'psnr_by_episode.csv').open()))
            assert len(table)==120 and {(r['task'],int(r['episode']))for r in table}==set(lookup)
            for rec in table:
                key=rec['task'],int(rec['episode'])
                nf=int(rec['aligned_frames'])
                assert frames.setdefault(key,nf)==nf
                add(m+str(step),*key,loc/'inference/pred'/key[0]/f'episode{key[1]}.mp4')
    for k,r in lookup.items():add('GT',*k,root/r['video'])
    assert len(records)==840
    assert len({x['source'] for x in records})==840
    return records
if __name__=='__main__':
    out=Path(os.environ['out']);root=Path(os.environ['data'])
    records=generate(out,root)
    p=Path(os.environ['dmout']);p.mkdir(exist_ok=True)
    raw=json.dumps(records,indent=2)+'\n';target=p/'holdout_inputs.json'
    if target.exists(): assert target.read_text()==raw
    else:target.write_text(raw)
    print(len(records), 'frames',sum(x['frames'] for x in records),'longest',max(x['frames']for x in records),'success and perturbation',Counter((x['trajectory_kind'],x['task_success'])for x in records if x['tag']=='GT'))

