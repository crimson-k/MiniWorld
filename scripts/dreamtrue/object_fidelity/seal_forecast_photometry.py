"""Frozen inputs for a subsequent single, preregistered comparison.
Only read time-0, supplied commands and the SHA-matched native B prediction.
No scoring data or future observations are opened by this process.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from transfer_from_render import objects,forecast
from render_lit_robot import capture
from sample_actor_view import base_model,suite
from rgb_io import O,D,FK,rows,length,key,sha,pred
from seal_command_input import save
from clip_material_buffer import root
from pathlib import Path
import tempfile,json,sys,torch,numpy as np,time,shutil
work=Path(os.environ["localdir"])/"work"
seal=work/"command_forecast_v1"
parents=['surface_4800','motorFull_3200','motion_first_5100','actorVideo_2500',
         'softPhotos_prior','followPhoto_2100','slipFitphysical_4300']
modules=['seal_forecast_photometry','seal_command_input','verify_command_rgb','rgb_io','transfer_from_render',
       'sample_actor_view','render_lit_robot','emit_actor_layers','command_motion','link_materials',
       'hand_response','infer_hand_response','servo_fields','frame_memory_inputs','pose_correspondences',
       'detect_photo_shape','predict_render_pose','render_burst_motion','predict_grip_trajectory',
       'grip_observer','contact_physics','moving_prior_inputs','infer_command_motion','surface_patches',
       'particle_observations','register_forecast','texel_canonical']
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
def signature():
    train=set(map(key,rows('fit')))
    assert len(train)==432 and len(rows('dev'))==48 and len(rows('test'))==120
    assert set(r['pair']for r in rows('fit')+rows('dev')).isdisjoint(r['pair']for r in rows('test'))
    assert set(r['pair']for r in rows('fit')).isdisjoint(r['pair']for r in rows('dev'))
    for t in parents:
        state=torch.load(root/(t+'.pt'),weights_only=False,map_location='cpu')
        assert set(state['keys'])==train,t
    return {'parents':{k:sha(root/(k+'.pt'))for k in parents},
            'code':{k:sha(Path(k+'.py'))for k in modules},
            'arm':{p.name:sha(p)for p in (root/'servo_fields.so',FK.parent/'renderer.so',FK/'commands.json')},
            'manifest':sha(D/'metadata_test.jsonl'),'fit':sorted(train)}
def basePath(step,r):
    return Path(os.environ["scene"])/("baseline_fields_"+step)/(key(r)+'.npz')
def target(step,r):return seal/step/(key(r)+'.npz')
def rawB(step,r):
    native=basePath(step,r)
    official=O/(step+'step')/'B/inference'
    meta=json.loads(native.with_suffix('.json').read_text())
    assert sha(native)==meta['raw']and sha(pred(official,r))==meta['reference']
    with np.load(native)as z:
        assert str(z['task'])==r['task']and int(z['episode'])==r['source_episode_index']
        assert str(z['step'])==meta['checkpoint'] and str(z['step']).endswith('_step_'+step.zfill(8)+'.pt')
        x=z['bgr']
    assert x.shape==(length(r),240,320,3)
    return x,meta
def read(file):
    with np.load(file)as f:
        assert len(f.files)==15
        a=[torch.from_numpy(f['arr_'+str(i)]).cuda()for i in range(15)]
    return (a[0],tuple(a[1:11])),tuple(a[11:])
def encode(pack,r,x):
    deterministic()
    y,p=capture(pack[0],r,x)
    trace=forecast(r,(y,p),pack[1])
    assert len(y)==len(trace[0])==len(x)
    return [y,*p,*trace]
def emit(step,r,models,f,probe):
    x,meta=rawB(step,r)
    tensors=encode(models,r,x)
    if probe:
        again=encode(models,r,x)
        for i,(a,b)in enumerate(zip(tensors,again)):
            if not torch.equal(a,b):
                print('REPEAT ERROR',i,a.shape,(a.float()-b.float()).abs().max().item())
                raise ValueError('non-reproducible image projection')
        del again
    assert all(torch.isfinite(a).all()for a in tensors)
    assert not f.exists()
    save([a.cpu().numpy()for a in tensors],f)
    if probe:
        (y,p),tr=read(f)
        assert all(torch.equal(a,b) for a,b in zip(tensors,[y,*p,*tr]))
    with f.with_suffix('.json').open('x')as z:
        json.dump(dict(meta,bytes=f.stat().st_size,frames=len(x),sha256=sha(f)),z)
def run(step,k,n,probe):
    assert step in ('3000','4000')and 0<=k<n
    deterministic()
    start=time.monotonic();sig=signature()
    (seal/step).mkdir(parents=True,exist_ok=True)
    pool=sorted(rows('test'),key=length,reverse=True)[k::n]
    assert all(r['split']=='test'for r in pool)
    models=(base_model(),suite()),objects()
    if probe:
        with tempfile.TemporaryDirectory(dir=work)as d:
            f=Path(d)/'out.npz'
            emit(step,pool[0],models,f,True)
            print('verified',len(pool),key(pool[0]),length(pool[0]),f.stat().st_size,round(time.monotonic()-start,3),torch.cuda.max_memory_reserved()//1048576)
        return
    assert shutil.disk_usage(work).free>95000000000
    record=seal/step/('model_'+str(k)+'of'+str(n)+'.json')
    if record.exists():assert json.loads(record.read_text())==sig
    else:
        with record.open('x')as f:json.dump(sig,f,indent=1)
    for i,r in enumerate(pool):
        file=target(step,r)
        if file.is_file():
            assert sha(file)==json.loads(file.with_suffix('.json').read_text())['sha256'];continue
        emit(step,r,models,file,False)
        if i%5==0:print(step,k,i+1,'of',len(pool),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    print('sealed',step,k,len(pool),round(time.monotonic()-start,3))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

