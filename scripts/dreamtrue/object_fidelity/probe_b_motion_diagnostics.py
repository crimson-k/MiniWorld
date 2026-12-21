"""Paired offline motion diagnostics for head-view MiniWorld generations.
All simulator observations are read only *after* inference, in this script.
The reference readout on GT controls observability. No condition on whether
a specific method got a pose right is used when selecting common frames.
"""
from probe_b_targets import *
import argparse
import hashlib
def finite(x):
    x=np.array(x,dtype=float);x=x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else None
def degrees(R):
    return np.rad2deg(np.arccos(((np.trace(R,axis1=-2,axis2=-1)-1)/2.).clip(-1,1)))
def uv(x):return x[:,:2]/x[:,2:].clip(.08)*358.64218
def stats(r,names):
    y,origin,vis,R=gt(r)
    zero=np.zeros(3)
    z=y[:,:3]
    labels=D/r['reward']
    with np.load(labels)as f:
        assert np.max(abs(f['E']-E))<1e-5
        hold=f['gripper_holds'][4::4,0,:].max(1)>0
        contacts=f['gripper_contact_count'][4::4,0,:].max(1)>0
        # Account for brief contact between frames by including intermediate
        # frames when identifying intervals with no physical contact.
        touch=f['gripper_contact_count'][1:1+4*len(hold),0,:].reshape(-1,4,2).max(axis=(1,2))>0
    clip=dict(task=r['task'],id=int(r['episode_index']),kind=r['trajectory_kind'],pair=r['pair'],n=len(hold))
    obs={}
    def observe(tag,p,rot):
        assert p.shape==(len(z)+1,3) and rot.shape==(len(z)+1,3,3)
        assert np.isfinite(p).all()and np.isfinite(rot).all()
        obs[tag]=p[1:]-p[0],rot[1:]@rot[0].T
    with np.load(J/'observed'/(key(r)+'.npz'))as f:
        observe('B4000',f['video'][::4],f['rot'][::4])
        observe('GT_readout',f['reference'][::4],f['refrot'][::4])
    for tag,path in names.items():
        with np.load(path/(key(r)+'.npz'))as f:observe(tag,f['video'][::4],f['rot'][::4])
    valid=vis&(norm(obs['GT_readout'][0]-z)<.025)
    rw=valid & (degrees(obs['GT_readout'][1]@R.transpose(0,2,1))<15)
    held=np.maximum.accumulate(hold)
    idle=(~np.maximum.accumulate(touch))&(norm(z)<.02)
    state={'all':valid,'visible':vis,'uncontacted':valid&idle,'held':valid&hold,'moving':valid&(norm(z)>=.05),
           'after':valid&held&~hold,'finish':valid&(np.arange(len(z))>=.8*len(z))}
    agg={}
    clip['valid']=int(valid.sum());clip['reliable_rotation']=int(rw.sum())
    for tag,(p,T)in obs.items():
        delta=p-z
        err=norm(delta)
        pix=norm(uv(p+origin)-uv(z+origin))
        height=(delta@E[:,:3])[:,2]
        start=np.zeros_like(err,dtype=bool)
        large=valid&(err>.045)&(pix>20)
        consecutive=large&(np.r_[False,large[:-1]]|np.r_[large[1:],False])
        armfree=(norm(p)>.05)&state['uncontacted']
        reversed_=(np.sum(p*z,axis=-1)<0)&(norm(p)>=.02)&state['moving']
        degrees_err=degrees(T@R.transpose(0,2,1))
        rot_wrong=(degrees_err>30)&rw
        # Every item below is a measurement, not used to steer or train a model.
        agg[tag]={'n_large':int(consecutive.sum()),'n_uncontacted5cm':int(armfree.sum()),
                  'n_reversed':int(reversed_.sum()),'n_angle30':int(rot_wrong.sum())}
        for s,select in state.items():
            m=agg[tag][s]=dict(frames=int(select.sum()),rot_frames=int((select&rw).sum()))
            if m['frames']:
                m.update(pixels=finite(pix[select]),cm=finite(100*err[select]),height_cm=finite(100*abs(height[select])),
                         wrong_way=finite(reversed_[select]),deg=finite(degrees_err[select&rw]),object_cm=finite(100*norm(p)[select]),gt_cm=finite(100*norm(z)[select]))
    clip['values']=agg
    return clip
def integrate(rows):
    summary={}
    for k in rows[0]['values']:
        active=[r['values'][k]for r in rows]
        info=summary[k]={}
        for typ in ('n_large','n_uncontacted5cm','n_reversed','n_angle30'):
            info[typ]=dict(groups=sum(r[typ]for r in active),clips=sum(bool(r[typ])for r in active))
        for s in ('all','visible','uncontacted','held','moving','after','finish'):
            eligible=[r[s]for r in active if r[s]['frames']]
            metrics=info[s]=dict(clips=len(eligible),frames=sum(r['frames']for r in eligible),rot_clips=sum(r['rot_frames']>0 for r in eligible))
            if eligible:
                for col in ('cm','pixels','deg','height_cm','wrong_way','object_cm','gt_cm'):metrics[col]=finite([r[col]for r in eligible])
    return summary
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extra',nargs=2,action='append',default=[])
    p.add_argument('--save',type=Path)
    a=p.parse_args()
    methods={k:Path(v)for k,v in a.extra}; assert not {'B4000','GT_readout'}&methods.keys()
    rows=[stats(r,methods)for r in sets['test']]
    assert len(rows)==120
    groups={'all':rows,'perturbed':[r for r in rows if r['kind']=='perturbed']}
    assert len(groups['perturbed'])==60
    results={'rows':rows,'groups':{k:integrate(v)for k,v in groups.items()}}
    for group,v in results['groups'].items():
        print(group)
        for name,row in v.items():
            print(name,[(s,row[s]['clips'],row[s]['frames'],round(row[s]['cm'],3),round(row[s]['pixels'],3),round(row[s]['deg'],2) if row[s]['deg']!=None else None)for s in ('all','uncontacted','held','moving','after','finish')])
            print('counts',[(t,row[t]['clips'],row[t]['groups'])for t in row if t.startswith('n_')])
    if a.save:
        body=json.dumps(results,allow_nan=False,ensure_ascii=False,indent=1)
        if a.save.exists():assert a.save.read_text()==body
        else:
            a.save.parent.mkdir(parents=True,exist_ok=True)
            with a.save.open('x')as f:f.write(body)
if __name__=='__main__':main()
