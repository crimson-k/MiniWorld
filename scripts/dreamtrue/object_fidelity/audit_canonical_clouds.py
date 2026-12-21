"""Offline audit only, never import from sampling. Match each archived point cloud to its source label."""
from common import *
from scipy.spatial.transform import Rotation
import sys,base64,hashlib,resource,time
R=O/'4000step/CanonicalMemory_G10'
C=P(os.environ['mw'])/'outputs/cache/canonical_memory_fk14_20261212_v1/labels'
target=R/'cloud_audit.js'
def bcode(b):return base64.b64encode(b).decode()
def jpg(im):return bcode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95])[1])
def rows(k):
    z=list(map(json.loads,(D/f'metadata_{k}.jsonl').read_text().splitlines()))
    for r in z:
        r['asset']=json.loads((D/r['annotation']).read_text())['source']['asset_ids'][0]
    return z
def run(pilot=False):
    t=time.monotonic()
    lookup={};pairs={}
    for r in rows('train'):pairs.setdefault(r['pair'],[]).append(r)
    for r in rows('test'):lookup[r['task']+'__'+str(r['source_episode_index'])]=r['asset']
    mem=json.loads((R/'pointcloud.js').read_text().split('=',1)[-1][:-2])
    order=sorted(pairs,key=lambda x:-max(q['raw_length'] for q in pairs[x]))
    indexes={k:i for i,k in enumerate(mem['pairs'])}
    result=dict(test=lookup,train={})
    if pilot:order=order[:1]
    for i,pair in enumerate(order):
        j=indexes[pair];bank=mem['bank'][j]
        assert len(set(r['asset'] for r in pairs[pair]))==1
        pc={};frames=[]
        for view in bank:
            arr=base64.b64decode(view[-1])
            xyz=np.frombuffer(arr[:3072],dtype='<i2').reshape(512,3)*.00001
            pc[view[0]]=xyz
        data={'asset':pairs[pair][0]['asset'],'audit':{}}
        for r in sorted(pairs[pair],key=lambda r:r['trajectory_kind']!='clean'):
            k=key(r)
            with np.load(C/(k+'.npz'))as f:
                assert int(f['scene'])==j
                labs=f['points'];idx=f['frame']//4
            with np.load(S/'gt'/(k+'.npz'))as f:
                poses=f['pose'][idx];x=f['x'][idx]
            rotations=E[:,:3]@Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
            centers=poses[:,:3]@E[:,:3].T+E[:,3]
            mask=x[...,8]>0
            if r['trajectory_kind']=='clean':
                data.update(im=jpg(x[0,:,:,:3]),rot=rotations[0].round(7).tolist(),center=centers[0].astype(float).round(7).tolist())
                yv,xv=np.where(mask[0])
                data['box']=[int(xv.min()),int(yv.min()),int(xv.max()),int(yv.max())]
            for slot,points in pc.items():
                cam=points[None]@rotations.transpose(0,2,1)+centers[:,None]
                uv=np.rint(cam[:,:,:2]/cam[:,:,2:]*358.64218+[159.5,119.5]).astype('i')
                u,v=uv.transpose(2,0,1)
                on=(u>=0)&(u<320)&(v>=0)&(v<240)
                hits=mask[np.arange(len(mask))[:,None],v.clip(0,239),u.clip(0,319)]
                source=np.flatnonzero((np.abs(labs[...,:3].astype('f')*.176-points[None])<.00001).all((1,2)))
                if len(source):
                    h=int(source[0])
                    x1=uv[h]
                    data['audit'][slot]=[k,int(idx[h])*4,round(float((hits[h]&on[h]).mean()),4)]
                fractions=(hits&on).sum(1)/on.sum(1).clip(1)
                valid=(on.sum(1)>=400)&(mask.sum((1,2))>100)
                frames.extend(fractions[valid].tolist())
        assert len(data['audit'])==len(bank)
        data['consistency']=round(float(np.mean(frames)),4)if frames else None
        result['train'][pair]=data
        if i%60==0:print('audit',i,round(time.monotonic()-t,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    raw=[u[2] for z in result['train'].values() for u in z['audit'].values()]
    print('source',len(raw),round(float(np.mean(raw)),5),'cross',np.mean([z['consistency']for z in result['train'].values()if z['consistency']is not None]))
    if not pilot:
        body=('window.CLOUD_AUDIT='+json.dumps(result,allow_nan=False,separators=(',',':'))+';\n').encode()
        f=target.with_suffix('.partial')
        f.write_bytes(body);f.replace(target)
        print(len(body),hashlib.sha256(body).hexdigest())
if __name__=='__main__':run('pilot' in sys.argv)

