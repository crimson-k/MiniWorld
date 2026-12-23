"""D1.5: compare internal physical states with GT, outside denoising and rendering."""
import json,sys,os,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rgb_io import rows,key,length

def measure(row,path,off,ck,root,asset):
    k=key(row);n=length(row)
    with np.load(path/'inference/physical_states'/(k+'.npz'))as f:
        assert bool(f['disabled'])==off and Path(str(f['checkpoint'])).resolve()==ck.resolve()
        x=f['state']
    assert x.shape==(n,18) and np.isfinite(x).all()
    R=Rotation.from_matrix(x[:,3:12].reshape(-1,3,3).astype(float))
    pos=x[:,:3]-R.apply(asset[:3])
    with np.load(root/row['reward'])as z:
        gt=z['object_pose'][:n,0]
    T=Rotation.from_quat(gt[:,[4,5,6,3]])
    cm=np.linalg.norm(pos-gt[:,:3],axis=1)*100
    deg=(R*T.inv()).magnitude()*180/np.pi
    if off:
        with np.load(Path(os.environ['PHYSX_FORECAST'])/(k+'.npz'))as z:P=z['pose'][:n]
        drift=np.linalg.norm(pos-P[:,:3],axis=1)*100
        angle=np.degrees((R*Rotation.from_quat(P[:,[4,5,6,3]]).inv()).magnitude())
        assert drift.max()<.001 and angle.max()<.01,(k,drift.max(),angle.max())
    return dict(position_cm=cm.mean(),rotation_deg=deg.mean(),max_cm=cm.max(),max_deg=deg.max(),end_cm=cm[-1])
def main(step):
    out=Path(os.environ['out'])/(step+'step')
    tag='D1.5_Native_CrossSuppression' if float(os.environ.get('D15_NEGATIVE',0)) else 'D1.5_Native'
    on=out/tag
    off=out/(tag+'_NoCorrection')
    ck,=Path(os.environ['dwork']).glob('epoch_*_step_%08d.pt'%int(step))
    settings=[json.loads((p/'launch.json').read_text()) for p in (on,off)]
    for k in ('step','checkpoint','seed','heldout','metadata_sha256','action_stat_sha256','forecast'):
        assert settings[0][k]==settings[1][k]
    assert settings[0]['heldout']==120
    gt=Path(os.environ['D15_GT'])
    gtrows={key(r):r for r in map(json.loads,(gt/'metadata_test.jsonl').read_text().splitlines())}
    idx=json.loads(Path(os.environ['D15_SCENES']).read_text())
    with np.load(os.environ['D15_ASSETS'])as f: bank=dict(f)
    report=[]
    for r in rows('test'):
        k=key(r); rec=gtrows[k]
        assert rec['raw_length']==r['raw_length']
        a=bank[idx[k]['asset']]
        left=measure(rec,off,True,ck,gt,a);right=measure(rec,on,False,ck,gt,a)
        report.append(dict(key=k,n=length(r),task=r['task'],off=left,on=right,
            delta={k:right[k]-left[k]for k in left}))
    def summary(items):
        return {side:{k:float(np.mean([x[side][k]for x in items]))for k in items[0][side]} for side in ('off','on','delta')}
    assert len(report)==120
    obj=dict(step=int(step),checkpoint=str(ck),episodes=120,frames=sum(x['n']for x in report),
        note='Internal states vs GT on the native generated frame range. Object frame origin. On minus off. Lower is better. Not tracking decoded pixels.',
        mean=summary(report),by_task={k:summary([x for x in report if x['task']==k])for k in sorted({x['task']for x in report})},
        focus=[x for x in report if x['key'].endswith(('920040','920044','920190','920196','920199'))],rows=report)
    for folder in (Path('.'),Path('C_restored')):
        entries=[json.loads((p/folder/'summary.json').read_text()) for p in (off,on)]
        assert all(e['complete_episodes']==120 and Path(e['checkpoint']).resolve()==ck.resolve()for e in entries)
        obj['video_restored' if folder.name else 'video_native']={s:e['mean'] for s,e in zip(('off','on'),entries)}
    dest=on/'state_ablation.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(dest)
    print('D1.5 on/off vs GT:',step,obj['mean'],flush=True)
if __name__=='__main__':main(sys.argv[1])
