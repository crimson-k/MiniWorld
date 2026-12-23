"""D1.5 native 4 ms contact solver, identical to robotwin_physx before the post-solve state correction."""
import os,sys
import numpy as np
from scipy.spatial.transform import Rotation
if os.getenv("D15_SAPIEN"):
    sys.path.append(os.environ['D15_SAPIEN'])
from robotwin_physx import (sapien, scene_base, add_table, load_arm, asset,
                            controls, drive_start, STEPS, DT)
from robotwin_substep import interpolate
assert STEPS==12 and DT==.004

def rot(p):
    return Rotation.from_quat(p.q[[1,2,3,0]]).as_matrix()

class Rollout:
    def __init__(self,r,*,level=3,quick=False):
        self.r=r
        cmd=np.asarray(r['cmd'],dtype=float)
        scene=self.scene=scene_base()
        add_table(scene,True)
        arm,joints,idx=load_arm(scene)
        self.arm=arm
        self.drives=[joints[i] for i in idx]
        scene.step()
        if not quick:
            drive_start(scene,arm,idx,cmd[0])
            for _ in range(2476):scene.step()
        self.obj,self.rigid=asset(scene,r['asset'],sapien.Pose(r['init'][:3],r['init'][3:]))
        self.rigid.mass=.001 if r['asset'].startswith('020_hammer/') else .01
        if level>=3:
            for h,p in r['boxes']:
                geom=scene.create_actor_builder()
                geom.add_box_collision(half_size=h)
                geom.initial_pose=sapien.Pose(p[:3],p[3:])
                geom.build_static(name='image_box')
        if not quick:
            for _ in range(24):scene.step()
        tf=self.rigid.cmass_local_pose
        self.com=tf.p
        self.frame=0
        self.q,self.v=(interpolate(cmd) if level>=2 else controls(cmd))
        self.q=self.q.reshape(-1,16)
        self.v=self.v.reshape(-1,16)
        self.n=len(cmd)
        self.hold=level==0
        if self.hold:
            self.q[:]=self.q[0]
            self.v[:]=0

    def state(self):
        p=self.obj.get_pose()
        R=rot(p)
        return np.concatenate((p.p+R@self.com,R.ravel(),self.rigid.linear_velocity,self.rigid.angular_velocity))

    def init_window(self,i,s):
        # Training only. Reconstruct the arm from the command prefix, seed just
        # this window's object COM, orientation and velocities from its first frame.
        while self.frame<i:self.drive()
        self.set_state(s)

    def set_state(self,s):
        assert np.isfinite(s).all()
        R=s[3:12].reshape(3,3)
        quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
        self.obj.set_pose(sapien.Pose(s[:3]-R@self.com,quat))
        self.rigid.set_linear_velocity(s[12:15])
        self.rigid.set_angular_velocity(s[15:18])
        self.rigid.wake_up()

    def drive(self):
        if self.frame>=self.n-1:return
        start=self.frame*STEPS
        a=self.arm
        for z in range(start,start+STEPS):
            a.set_qf(a.compute_passive_force(gravity=True,coriolis_and_centrifugal=True))
            for joint,u,v in zip(self.drives,self.q[z],self.v[z]):
                joint.set_drive_target(float(u))
                joint.set_drive_velocity_target(float(v))
            self.scene.step()
        self.frame+=1

    def block(self):
        frames=[]
        for _ in range(4):
            self.drive()
            frames.append(self.state())
        return np.stack(frames)

class Window:
    def __init__(self,r,start,seed):
        self.live=Rollout(r)
        self.train=seed is not None
        if self.train:
            assert r['split']=='train'
            self.live.init_window(start,np.asarray(seed))
        else:
            assert r['split']=='test' and start==0
            self.preview=Rollout(r,quick=True)
        self.pending=None
        self.offset=start
        self.cursor=0

    def step(self,mode,offset,previous):
        # In-flight windows repeatedly denoise the same frames. Their first
        # uncorrected group is identical; keep that exact contact manifold in live.
        if mode!='more':
            assert self.cursor==offset,(self.cursor,offset)
            self.commit=mode=='commit'
            if self.pending is None:
                self.pending=self.live.block()
            if self.commit:
                self.active=self.live
                self.cursor+=4
            else:
                self.active=self.preview
                self.active.scene.physx_system.unpack(self.live.scene.physx_system.pack())
                self.active.frame=self.live.frame
            self.last=self.pending
            if self.commit:self.pending=None
            return self.last
        self.update(previous)
        self.last=self.active.block()
        if self.commit:self.cursor+=4
        return self.last

    def update(self,corrected):
        value=np.asarray(corrected,dtype=np.float32)
        # Re-setting an unchanged pose wakes the body and can alter contacts.
        if not np.array_equal(self.last[-1].astype('f'),value):
            self.active.set_state(value.astype(float))

if __name__=='__main__':
    import json
    from pathlib import Path
    # Isolate the exact SAPIEN interpreter from the PyTorch interpreter.
    reply=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    rows=json.loads(Path(os.environ['D15_SCENES']).read_text())
    for line in sys.stdin:
        command,*args=json.loads(line)
        if command=='reset':
            k,i,seed=args
            sim=Window(rows[k],i,seed)
            out=sim.live.state().tolist()
        elif command=='finish':
            sim.update(args[0])
            out=None
        else:
            out=sim.step(command,*args).tolist()
        print(json.dumps(out,allow_nan=False,separators=(',',':')),file=reply)
