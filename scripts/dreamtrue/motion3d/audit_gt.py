"""Replay the twelve diagnostic training clips. Privileged labels are only for the raw baseline and scoring."""
import os,json,cv2,numpy as np,torch
from pathlib import Path
from track_full import trans,track,depth
from reward_calibrated import stack
import visual_probes as reader
from fusion import infer
from calibrated2 import wrist_fk

def material(root, row, ids):
    assert row['split']=='train'
    p=np.load(root/row['reward'])
    K,E=p['K'],p['E']
    wrist=p['wrist_pose'][ids,:,:3]
    tcp=p['tcp_xyz'][ids]
    grip=.72*wrist + .28*tcp
    pos=np.concatenate([p['object_pose'][ids,:1,:3],grip],1)
    cam=pos@E[:,:3].T+E[:,3]
    pix=cam@K.T
    uv=pix[...,:2]/pix[...,2:]
    pixcount=np.column_stack([p['object_pixels'][ids,0],p['visible_finger_pixels'][ids]])
    visible=(pixcount>0)&(uv.min(-1)>5)&(uv[...,0]<315)&(uv[...,1]<235)&(cam[...,2]>0)
    # Pick one query frame per subject. For either gripper we need it to be inside the image.
    subjects=[]
    qs=[]
    for j in range(3):
        ix=np.flatnonzero(visible[:,j])
        if len(ix)<2:continue
        if j==0:
            t=int(ix[0])
        else:
            dist=np.linalg.norm(uv[:,j]-uv[:,0],axis=-1)
            t=ix[np.argmax(np.minimum(dist[ix],45)+.02*np.minimum(pixcount[ix,j],700)-.5*ix)]
        offsets=np.array([[0,0],[1.,0],[0.,1],[-1.,0],[0.,-1],[.65,.65],[-.65,.65],[.65,-.65],[-.65,-.65]])
        radius=min(5,max(2,float(np.sqrt(pixcount[t,j]/np.pi)*.38)))
        qs.extend([[t,*point]for point in uv[t,j]+offsets*radius])
        subjects.append(j)
    assert subjects[0]==0 and len(subjects)>1
    cap=cv2.VideoCapture(str(root/row['video']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    gt=[];k=-1
    for i in ids:
        while k<i:
            assert cap.grab()
            k+=1
        ok,img=cap.retrieve();assert ok and img.shape==(240,320,3)
        gt.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    cap.release()
    print('queries',row['task'],row['source_episode_index'],subjects,np.round(qs[::9],1).tolist(), 'training frames',ids[[0,-1]])
    return (trans(np.stack(gt)).permute(0,3,1,2).contiguous()/255.,trans(K),trans(qs),
            trans(visible[:,subjects]).bool(),trans(cam[:,subjects]),trans(uv[:,subjects]))

@torch.no_grad()
def audit():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows=json.loads((reader.T/'audit2_episodes.json').read_text())
    assert len(rows)==12
    net,front,surface=stack()
    for i,(row,start) in enumerate(rows):
        # Label-seeded points and initial GT depth apply only to the old tracker comparator.
        rgb,K,queries,mask,world,px=material(reader.D,row,start+np.arange(0,125,4))
        z=depth(front,rgb)
        raw=track(net,rgb,z,K,queries)
        bgr,first,fk,xf=reader.loadcase(row,start)
        assert torch.equal(rgb,reader.img(bgr[::4,:,:,::-1].copy()))
        fk=reader.img(fk)
        m=reader.masks(surface,reader.img(bgr),reader.img(first),fk)[::4].half().float()
        fk=fk[::4]; xf=trans(xf[::4])
        # The camera is fixed. Both wrists are measured before selecting a side for evaluation.
        E=trans([[1.,0.,0.,.032],[0.,-.8,-.6,.45],[0.,.6,-.8,1.35]])
        x=infer(net,rgb,z,fk[:,3]*1.5,m,K,E,xf)
        valid=mask[:,1]
        j=int((world[valid,1,None]-wrist_fk(xf,E)[valid]).norm(dim=-1).mean(0).argmin())
        np.savez_compressed(reader.T/f'audit_{i}.npz',xyz=raw[0].cpu().numpy(),
            uvz=raw[1].cpu().numpy(),world=world.cpu().numpy(),px=px.cpu().numpy(),mask=mask.cpu().numpy())
        np.savez_compressed(reader.T/f'recover{i}.npz',j=j,**{k:x[k].cpu().numpy() for k in ['uv','p','ok','alpha','support']})
        print('measured',i,row['task'],row['source_episode_index'],start,flush=True)
if __name__=='__main__':
    audit()
