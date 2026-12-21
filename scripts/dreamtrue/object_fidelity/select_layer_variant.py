"""Validate matched episodes, select one previously frozen method, report every comparison."""
from pathlib import Path
import os,json,math,sys
from collections import Counter
from rgb_io import key,length,sha,pred,rows,O,D
from statistics import fmean
root=Path(os.environ["runroot"])
local=Path(os.environ["localdir"])/'test'
freeze=root/'fixed_layer_comparison_v1.json'
def read(p):return json.loads(p.read_text())
lock=read(freeze)
split=sorted(rows('test'),key=length,reverse=True)
assert len(split)==len(set(map(key,split)))==120
tasks=sorted(set(r['task'] for r in split))
assert Counter(r['task'] for r in split)=={t:20 for t in tasks} and len(tasks)==6
steps=['3000','4000']
def getdir(tag,step):
    return root/(('locked_link_materials_' if tag=='C0' else 'final_layers_'+tag+'_')+step)
def verify(tag,step):
    d=getdir(tag,step);x=read(d/'summary.json');inp=read(d/'inputs.json')
    assert len(x)==len(inp)==len(list(d.glob('*.mp4')))==120
    for r,m,t in zip(split,inp,x):
        v=Path(t['source'])
        assert v==d/(key(r)+'.mp4') and t['tag']==d.name and sha(v)==t['sha256']
        assert all(t[k]==z for k,z in m.items())
        assert r['task']==t['task'] and r['source_episode_index']==t['episode'] and length(r)==t['frames']
        assert math.isfinite(t['psnr']) and math.isfinite(t['b_psnr']) and 0<t['kept']<=t['frames']
        for metric in [t['scores'],t['reference']]:
            assert abs(metric['subject_consistency']-.5*(metric['same_frame']+metric['adjacent']))<1e-12
        assert all(m>0 for m in (t['neighbors'],t['kept']))
    return x
def score(a):return a['scores']['subject_consistency']
def pack(table,orig):
    def summary(ids):
        t=[table[j]for j in ids]
        m=lambda k:fmean(r['scores'][k]for r in t)
        p=fmean(r['psnr']for r in t)
        b=fmean(r['reference']['subject_consistency']for r in t)
        q=fmean(r['b_psnr']for r in t)
        s=m('subject_consistency')
        return dict(n=len(t),score=s,same=m('same_frame'),adj=m('adjacent'),psnr=p,delta_db=p-q,
                    score4=m('subject_consistency_stride4'),gain=s/b-1,
                    above_B=sum(score(r)>r['reference']['subject_consistency']for r in t),
                    delta_C0=s-fmean(score(orig[j])for j in ids),
                    above_C0=sum(score(table[j])>score(orig[j])for j in ids),
                    meets_local=s>=b*1.05,meets_psnr=p>=q-.01)
    return dict(**summary(range(120)),tasks={t:summary([i for i,r in enumerate(split)if r['task']==t])for t in tasks})
def execute(dry):
    gt=[read(local/('GT__'+key(r)+'.json'))for r in split]
    d={};details={};summaries={}
    for step in steps:
        orig=verify('C0',step)
        for r,g,t in zip(split,gt,orig):
            assert t['gt_hash']==g['sha256']==sha(D/r['video'])
            assert all(t[z]==g[z]for z in ['task','episode','frames','kept','neighbors'])
            b=read(local/('B'+step+'__'+key(r)+'.json'))
            assert b['scores']==t['reference'] and b['sha256']==sha(pred(O/(step+'step')/'B/inference',r))
        b=[dict(t,scores=t['reference'],psnr=t['b_psnr'])for t in orig]
        d[step]=dict(B=pack(b,orig))
        summaries[step]={}
        for tag in ['C0',*lock['heads']]:
            folder=getdir(tag,step)
            if dry and not (folder/'summary.json').exists():continue
            y=orig if tag=='C0'else verify(tag,step)
            for a,t in zip(y,orig):
                assert all(a[k]==t[k]for k in ('gt_hash','task','episode','frames','kept','neighbors','b_psnr','reference'))
                if tag[0]=='C':assert t['raw_sha256']==a['raw_sha256']
            d[step][tag]=pack(y,orig)
            summaries[step][tag]=sha(folder/'summary.json')
    def mean(tag):return fmean(d[s][tag]['score']for s in steps)
    def valid(tag):return all(d[s][tag]['meets_psnr']for s in steps)
    ranking=sorted(set(d[steps[0]])&set(d[steps[1]])-{'B'},key=lambda t:(valid(t),mean(t)),reverse=True)
    winner=ranking[0]
    assert valid(winner)
    gt_stats=dict(score=fmean(map(score,gt)),adj=fmean(i['scores']['adjacent'] for i in gt),
                  same=fmean(i['scores']['same_frame'] for i in gt),n=120,
                  frames=sum(i['frames']for i in gt),kept=sum(i['kept']for i in gt),neighbors=sum(i['neighbors']for i in gt))
    if dry:
        print(gt_stats,ranking,[(s,[(k,round(a['score'],6))for k,a in d[s].items()])for s in steps])
        return
    assert len(ranking)==11
    assert all(sha(Path(p+'.py'))==h for p,h in lock['code'].items())
    assert all(sha(root/(p+'.pt'))==h for p,h in {**lock['weights'],**lock['upstream']['parents']}.items())
    selected={}
    for step in steps:
        launch=O/(step+'step')/winner[0]/'launch.json'
        args=read(launch)['args']
        checkpoint=Path(args[args.index('--checkpoint')+1])
        assert checkpoint.exists()and checkpoint.name.endswith('_step_'+step.zfill(8)+'.pt')
        selected[step]=dict(forecast=str(checkpoint),launch=str(launch),videos=str(getdir(winner,step)))
    keys=['surface_4800','motorFull_3200','motion_first_5100','actorVideo_2500']
    if winner!='C0':keys+=['litArmatlas_4200',lock['heads'][winner]]
    if winner not in ('C0','Carm'):keys+=['slipFitphysical_4300']
    if winner not in ('C0','Carm')and not winner.startswith('Cburst'):
        keys+=['pointFine_14600','softPhotos_prior','followPhoto_2100']
    if winner.startswith('Ctouch'):keys.append('contactObserved_4400')
    if winner=='Bpaint':keys.append('viewcolourplane_6400')
    params={str(root/(v+'.pt')):sha(root/(v+'.pt'))for v in keys}
    result=dict(selection_set='120 matched trajectories used to rank fixed variants; not a second independent test',
      locked=str(freeze),lock_sha256=sha(freeze),rule=lock['rules'],ranking=ranking,method=winner,
      renderer=params,steps=selected,averages={t:mean(t)for t in ranking+['B']},
      primary_step=max(steps,key=lambda s:d[s][winner]['score']),
      both_thresholds_met=all(d[s][winner]['meets_local'] and d[s][winner]['meets_psnr'] for s in steps),
      gt=gt_stats,results=d,checksums=summaries)
    dest=root/'final_layer_selection.json'
    if not dest.exists():
        with dest.open('x')as f:json.dump(result,f,indent=1,allow_nan=False)
    assert result==read(dest)
    print(dest,winner,mean(winner),result['both_thresholds_met'])
if __name__=='__main__':execute('--check'in sys.argv)

