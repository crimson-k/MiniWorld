"""Post-hoc motion analysis. The CAD-free command model does not import this scorer."""
from infer_command_motion import *
from infer_motion_observer import packet,load_model,load_filter,sources,correct
from audit_visible_view import errors,area,read_rows,nframes
import json,sys,time
def audit(names,dry):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    idx={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    available={key(r):r for r in read_rows('dev')}
    selection=sorted((r for r in rows('dev')if(r['task'],r['source_episode_index'])in idx),key=length,reverse=True)
    assert len(selection)==8
    camera=reader()
    forecaster=load_cmd('motion_first_5100');visual=load_model('multi_axes_7200')
    models={tag:load_filter(tag,dry)for tag in names}
    scores={tag:{}for tag in names}
    t=time.monotonic()
    for j,r in enumerate(selection[:1 if dry else 8]):
        obs=packet(r,camera);inputs=sources(obs,forecaster,visual)
        sealed={tag:correct(net,inputs)for tag,net in models.items()}
        if j==0:
            prefix=len(obs[0])//2
            def flip(z):
                v=z.clone();v[prefix:]=z[prefix:].flip(0);return v
            poisoned=flip(obs[0]),obs[1],flip(obs[2]),obs[3],flip(obs[4])
            altered=sources(poisoned,forecaster,visual)
            for tag,net in models.items():
                modified=correct(net,altered)
                err=max(float((a[:prefix]-b[:prefix]).abs().max())for a,b in zip(modified,sealed[tag]))
                assert err==0,(tag,err)
                print('future input swapped, max change',tag,prefix,err)
        for tag,out in sealed.items():
            scores[tag][key(r)]=errors(available[key(r)],out)
    for tag,data in scores.items():
        x=np.concatenate(list(data.values()))
        for occ in [0,1]:
            a=x[(x[:,5]==occ)&(x[:,6]==1)]
            print(tag,'moved',occ,len(a),'median',np.median(a,axis=0)[:4].round(3),
                  'joint',round(float(((a[:,0]<4)&(a[:,1]<10)).mean()),4),'center>10px',round(float((a[:,0]>10).mean()),4))
        if not dry:
            with (root/(tag+'_view_errors.npz')).open('xb')as fp:np.savez(fp,**data)
    print('elapsed',time.monotonic()-t)
if __name__=='__main__':audit([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

