"""D1.5 input boundary: commands, asset geometry, start state. No GT in test."""
import json,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .physics_condition import sha
from .dual_physics import DualPhysics

SCENE_SHA='6995ce920c26d338ae144603f6ea5a91a742602ffac697df4577a348e48eb24f'
ASSET_SHA='2f17ed54bf3d072939555eac689001a067b29b69652689697a8d169579088479'
def key(r):return r['task']+'__'+str(r['episode_index'])
def matrix(x):
    return Rotation.from_quat(x[:,[4,5,6,3]]).as_matrix().astype('f')

def training_states(root,row,record):
    assert record['split']==row['split']=='train'
    assert row['raw_length']==record['raw_length'] and row['reward']==record['reward']
    assert record['physics_dt_s']==.048 and sha(root/record['velocity'])==record['velocity_sha256']
    with np.load(root/record['velocity']) as motion,np.load(root/row['reward']) as data:
        assert np.array_equal(motion['frame_ticks'],data['frame_ticks'])
        assert np.all(np.diff(data['frame_ticks'])==12)
        pose=data['object_pose'][:,0]
        states=np.concatenate((motion['object_com_position'][:,0],matrix(pose).reshape(len(pose),9),
                               motion['object_linear_velocity'][:,0],motion['object_angular_velocity'][:,0]),axis=1)
    assert states.shape==(row['raw_length'],18) and np.isfinite(states).all()
    return states.astype('f')

def tips(xf):
    # URDF links 7/8 in both arms. Capsules approximate the distal pads.
    centers=np.array([[[x,s*.016,0.,1.] for x in (.036,.050,.062)] for s in (-1,1)],dtype='f')
    return np.einsum('nfkij,ksj->nfksi',xf[:,:,7:9],centers).reshape(len(xf),4,3,3)

class D15Data:
    def __init__(self,net,ds,device,split,meta=None):
        test=split=='test'
        assert ds.commands and split in ('train','test') and len(net.blocks)==28
        self.weight=float(meta['state_weight'] if test else os.environ['D15_LOSS'])
        self.bias=float(meta['physical_bias'] if test else os.environ['D15_BIAS'])
        self.negative_bias=float(meta.get("negative_bias",0.) if test else os.environ.get("D15_NEGATIVE",0.))
        self.device=device
        if test:
            assert all(meta[k]==v for k,v in self.signature().items())
        else:
            root=Path(os.environ['D15_GT'])
            truth={key(r):r for r in map(json.loads,(root/'metadata_velocity.jsonl').read_text().splitlines()) if r['split']=='train'}
            assert len(truth)==480
        mesh=Path(os.environ['D15_ASSETS'])
        assert sha(mesh)==ASSET_SHA
        with np.load(mesh) as f:bank=dict(f)
        src=Path(os.environ['D15_SCENES'])
        assert sha(src)==SCENE_SHA
        index=json.loads(src.read_text())
        folder=Path(ds.render_root).parent/'fk'
        fk=json.loads((folder/'commands.json').read_text())
        assert fk==json.loads((Path(ds.render_root)/'commands.json').read_text())
        assert ds.action_digest==fk['stats']
        self.rows={}
        for r in ds.episodes:
            k=key(r)
            row=index[k]
            assert row['split']==r['split']==split and row['cmd_sha']==fk['actions'][k+'.npy']
            assert len(row['cmd'])==r['raw_length']
            a=bank[row['asset']]
            with np.load(folder/(k+'.npz')) as f:
                fingers=tips(f['xf'])
            assert len(fingers)==r['raw_length']
            states=None if test else training_states(root,r,truth[k])
            self.rows[k]=fingers,a,states
        net.dual=DualPhysics(1152,self.bias,self.negative_bias).to(device).train(not test)
        net.dual.disable_correction=test and os.environ.get("D15_DISABLE_CORRECTION")=="1"
        net.dual.probe=bool(os.getenv('D15_PROBE'))

    def signature(self):
        settings=dict(variant='dual_physics',physx_version='d15-native-postsolve-v2',physx_digest=SCENE_SHA,
                    residual_limits=[.01,.1,.1,1.],state_feedback='last_corrected_detached',
                    physx_input='single0_only+asset+fk14',asset_templates=ASSET_SHA,
                    state_weight=self.weight,physical_bias=self.bias,rigid_dt=.048,
                    rigid_substeps=12,physics_width=128,physics_after_block=16,
                    biased_blocks=list(range(17,29)),state_gradient_frames=4)
        if self.negative_bias:
            settings.update(negative_bias=self.negative_bias,negative_rule="earlier_visible128_buffer1_pad3cm_v1")
        return settings
    def apply(self,net,keys,starts,guide,mask):
        n=guide.shape[2]*4-3
        batch=[];seeds=[]
        for k,s in zip(keys,starts,strict=True):
            tips_,body,states=self.rows[k]
            idx=s+np.arange(n)
            valid=idx<len(tips_)
            idx=np.minimum(idx,len(tips_)-1)
            assert 0<=s<len(tips_)
            seeds.append(states[s].tolist() if net.training else None)
            batch.append((tips_[idx],body,states[idx] if net.training else np.zeros((1,18),'f'),valid))
        initial=net.dual.engine.reset(keys,starts,seeds,self.device)
        args=[torch.as_tensor(np.stack(v),device=self.device) for v in zip(*batch)]
        net.vace.condition(guide,mask)
        net.dual.prepare(*args,mask,initial)
    def train_context(self,net,batch,frames,guide,mask):
        paths=[Path(w[0]) for w in batch['windows']]
        self.apply(net,[p.parent.name.rsplit('_',1)[0] for p in paths],[int(p.stem) for p in paths],guide,mask)
    def report(self,net):
        return torch.stack([net.dual.correction.weight.detach().float().norm(),net.dual.write.weight.detach().float().norm()])
