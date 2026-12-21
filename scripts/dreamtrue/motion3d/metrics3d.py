import json,numpy as np, os
from pathlib import Path
T=Path(os.environ['dtmp'])
def norm(x):return np.linalg.norm(x,axis=-1)
def median(vals):return float(np.median(vals)) if len(vals) else None
def angle(a,b):
    return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)).clip(1e-10))
def compute(d,p,u,m):
    g=d['world']; pix=d['px']
    pos=m[:,0]; grip=m[:,1]; both=pos&grip
    err=lambda x,y,w:(x[w]-x[w][0])-(y[w]-y[w][0])
    travel=lambda x:float(norm((x[pos]-x[pos][0])).max()*100)
    delta=lambda a:a[pos]-a[pos][0]
    active=pos[1:]&pos[:-1]
    true_step=np.diff(g[:,0],axis=0)
    est_step=np.diff(p[:,0],axis=0)
    mm=active&(norm(true_step)>.002)
    tr=err(p[:,0],g[:,0],pos)
    valid=both[1:]&both[:-1]
    rel_d=np.diff((p[:,0]-p[:,1])-(g[:,0]-g[:,1]),axis=0)
    return dict(travel=travel(p[:,0]),actual=travel(g[:,0]),object=median(norm(tr))*100,object_max=float(norm(tr).max()*100),joint_2d=median(norm(err(u[:,1],pix[:,1],grip))),
         hand_p90=float(np.percentile(norm(err(u[:,1],pix[:,1],grip)),90)),depth=median(abs(tr[:,2]))*100,
         relative=median(norm(err(p[:,0]-p[:,1],g[:,0]-g[:,1],both)))*100,cos=angle(delta(p[:,0]),delta(g[:,0])),
         relative_step=median(norm(rel_d[valid])*100),obj_step=median(norm((est_step-true_step)[active])*100),move_step=median(norm((est_step-true_step)[mm])*100),
         n_moving=int(mm.sum()),step_cos=angle(est_step[mm],true_step[mm]) if mm.any() else None,
         support=int(active.sum()),support_relative=int(valid.sum()))
def run():
    reports=[]
    for i,(row,s) in enumerate(json.load(open(T/'audit2_episodes.json'))):
        d=np.load(T/f'audit_{i}.npz')
        x=np.load(T/(os.getenv('FUSION','recover')+str(i)+'.npz'))
        b=[0,int(x['j'])+1]
        p=x['p'][:,b];u=x['uv'][:,b]
        v=d['mask']&x['ok'][:,b]
        assert np.isfinite(p).all() and np.isfinite(u).all()
        b0=np.median(d['xyz'][...,:3].reshape(32,2,9,3),axis=2)
        b0*=d['world'][0,0,2]/b0[0,0,2]
        u0=np.median(d['uvz'][...,:2].reshape(32,2,9,2),axis=2)
        n=compute(d,p,u,v)
        q=compute(d,b0,u0,v)
        rec=dict(index=i,task=row['task'],episode=row['source_episode_index'],start=s,visible=d['mask'].sum(0).tolist(),retained=v.sum(0).tolist(),
                 accepted_outside=((~d['mask'])&x['ok'][:,b]).sum(0).tolist(),original=q,corrected=n,
                 point_fraction=[float(x['alpha'][v[:,j],b[j]].mean())for j in (0,1)])
        reports.append(rec)
        print(i,*[round(n[k],3)if n[k]!=None else '-' for k in ('actual','travel','object','object_max','joint_2d','relative','step_cos','move_step')])
    print('true and estimated peak cm / obj cm / max / grip px / rel cm / active cos / step cm')
    for sub in [reports,reports[::2],reports[1::2]]:
        for model in ['original','corrected']:
            print(len(sub),model,*((round(float(np.median(vals)),4) if (vals:=[r[model][k] for r in sub if r[model][k] is not None]) else 'n/a') for k in ('travel','object','joint_2d','hand_p90','depth','relative','relative_step','obj_step','move_step','cos','step_cos')))
    print('coverage',*[np.sum([r[k]for r in reports],0)for k in ('visible','retained','accepted_outside')],'point fraction',np.mean([r['point_fraction']for r in reports],0))
    fname=T/(os.environ.get('FUSION','recover')+'_diagnostics.json')
    fname.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
