"""Export action-only RoboTwin control sequences, without any real joint qpos."""
from pathlib import Path
import json,os
import h5py,numpy as np
from collections import Counter

def get_command(r):
    if r.get("action_type") == "robotwin_joint_commands_v2":
        raise ValueError("Replayed trajectories already contain their commands. Read action directly.")
    if r['task_success']:
        source=Path(os.environ['src'])/r['task']/'aloha-agilex_clean_50'/'data'/('episode%d.hdf5'%r['source_episode_index'])
        with h5py.File(source,'r') as f:
            ja=f['joint_action']
            x=np.column_stack([ja[side+'_'+part][:] for side in ('left','right') for part in ('arm','gripper')])
            np.testing.assert_allclose(x,ja['vector'][:],atol=1e-6)
            assert x.shape[0]==len(f['observation/head_camera/rgb'])
    else:
        with np.load(root/r['reward']) as f:
            drive=f['joint_drive_target']
            command=f['gripper_command']
            assert drive.shape==(r['raw_length'],2,8)
            assert command.shape==(r['raw_length'],2)
            assert np.all(np.diff(f['frame_ticks'])>0)
            x=np.concatenate((drive[:,:,:6],command[:,:,None]),axis=-1).reshape(-1,14)
    assert x.shape==(r['raw_length'],14) and np.isfinite(x).all()
    return x.astype(np.float32)

if __name__=='__main__':
    root=Path(os.environ['data'])
    dest=Path(os.environ['cmds'])
    dest.mkdir(exist_ok=True,parents=True)
    seen=set()
    for split in ('train','test'):
        rows=[json.loads(line) for line in (root/('metadata_'+split+'.jsonl')).read_text().splitlines()]
        c=Counter()
        samples=[]
        for r in rows:
            name=r['task']+'__'+str(r['episode_index'])
            assert name not in seen and r['split']==split
            seen.add(name)
            x=get_command(r)
            np.save(dest/(name+'.npy'),x)
            c[(r['task'],r['task_success'])]+=1
            samples.append(x)
        assert len(c)==12 and set(c.values())==({40} if split=='train' else {10})
        a=np.concatenate(samples)
        print(split,len(rows),len(a),a.min(0),a.max(0))
        if split=='train':
            p01,p99=np.quantile(a,[.01,.99],axis=0)
            assert (p99-p01>1.e-6).all()
            (dest/'stat.json').write_text(json.dumps(dict(action_type='robotwin_joint_commands_v1',
                training_episodes=len(rows),training_frames=len(a),order='L1..6,L_open,R1..6,R_open',
                state_pose=dict(p01=p01.tolist(),p99=p99.tolist(),shape=[14])),indent=2))
