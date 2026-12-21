"""Independent evaluation of one predeclared renderer on each complete set of 120 unseen episodes.
All generation and rendering finishes before the offline evaluator is started. No per-case selection.
"""
from emit_actor_layers import inputs_for,render_actor,load_actor,reader,load_cmd,read_response,ArmRenderer,Fields
from rgb_io import rows,length,key,sha,pred,O,X,D
from common import video_write,S
from pathlib import Path
import sys,torch,numpy as np,time,os,json,tempfile
root=Path(os.environ['runroot'])
area=Path(os.environ['localdir'])
chosen="actorVideo_2500"
weights=[chosen,'motorFull_3200','motion_first_5100','surface_4800']
code=['emit_actor_layers.py','frame_memory_inputs.py','rgb_io.py','link_materials.py','servo_fields.py','hand_response.py','command_motion.py','contact_physics.py','score_object_region.py','offline_subject_boxes.py','score_paired_subject.py','emit_surface.py','render_link_checkpoints.py','score_link_checkpoints.py']
def lock():
    train=set(map(key,rows('fit')))
    assert len(train)==432 and not train.intersection(map(key,rows('dev')+rows('test')))
    assert not set(x['pair']for x in rows('test')).intersection(x['pair']for x in rows('fit')+rows('dev'))
    for tag in weights:
        state=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
        assert set(state['keys'])==train
    return dict(head=chosen,steps=[3000,4000],criterion='arithmetic mean per video >= 1.05 * B; mean full-frame PSNR >= B - 0.01 dB',
                model_hash={n:sha(root/(n+'.pt'))for n in weights},code_hash={src:sha(Path(src))for src in code},
                source_index=sha(root/'C_prediction_provenance.json'),fit_keys=sorted(train),unseen=sorted(map(key,rows('test'))))
def make(step,dest,cases):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    folder=O/(step+'step')/'C/inference'
    input_table={q['key']:q for q in json.loads((root/'C_prediction_provenance.json').read_text())if q['step']==step}
    assert len(input_table)==120
    system=(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
    model=load_actor(chosen,False)
    items=[]
    for i,r in enumerate(cases):
        row=input_table[key(r)]
        native=S/('guideFinal'+step)/'raw'/(key(r)+'.npz')
        assert row['binary_match'] and row['raw']==str(native) and sha(native)==row['raw_sha256']
        assert row['reference_sha256']==sha(pred(folder,r))
        with np.load(native)as x:
            assert x['task']==r['task']and int(x['episode'])==r['source_episode_index']
            assert str(x['step']).endswith('_step_'+step.zfill(8)+'.pt')
            frame=x['bgr']
        assert len(frame)==length(r)==row['frames']
        info=inputs_for(r,system)
        prediction=render_actor(model,info,frame)
        assert np.isfinite(prediction).all() and prediction.shape==frame.shape
        path=dest/(key(r)+'.mp4')
        video_write(path,prediction)
        items.append(dict(task=r['task'],episode=r['source_episode_index'],tag=dest.name,source=str(path),sha256=sha(path),frames=length(r),raw_sha256=row['raw_sha256']))
        del info,prediction,frame
        if i%10==0:print('sealed',i+1,len(cases))
    with (dest/'inputs.json').open('x')as f:json.dump(items,f,indent=1)
    return items
def run(step,probe):
    assert step in ('3000','4000')
    pool=sorted(rows('test'),key=length,reverse=True)
    assert len(pool)==120
    params=lock()
    file=root/'fixed_link_materials_1.json'
    if probe:
        if not file.exists():
            with file.open('x')as fp:json.dump(params,fp,indent=1)
    assert file.read_text() and json.loads(file.read_text())==params
    start=time.monotonic()
    if probe:
        with tempfile.TemporaryDirectory(dir=area/'work')as p:
            make(step,Path(p),pool[:1])
            from score_link_checkpoints import audit
            audit(step,Path(p),True)
        return
    dest=root/('locked_link_materials_'+step)
    dest.mkdir(exist_ok=False)
    make(step,dest,pool)
    assert len(list(dest.glob('*.mp4')))==120
    print('all videos sealed',round(time.monotonic()-start,1))
    from score_link_checkpoints import audit
    audit(step,dest,False)
    print('finished',round(time.monotonic()-start,1))
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

