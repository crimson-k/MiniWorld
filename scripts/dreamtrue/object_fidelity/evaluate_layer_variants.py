"""Fixed comparison on the same two complete sets of video forecasts.
The command- and image-based networks here have already been trained. No tuning.
Use sealed forecasts first. Start the existing, separate scorer after the last export.
"""
import os,sys,json,time,subprocess,tempfile
from pathlib import Path
from seal_forecast_photometry import signature,deterministic,work,seal,read,root
from rgb_io import rows,key,sha,pred,length,O
from common import video_write
from render_lit_robot import emit as emit_arm
from render_aligned_radiance import canvas,restore,pointModel,emit
from neural_point_paint import load as paint
import render_burst_motion as burst
from read_contact_motion import model as coupling,observe,estimate,FingerField
import torch,numpy as np

candidates={
    "Bgram":"associagram_3200", "Bpaint":"exposureLearndisturbed_5200", "Blight":"exposureLearndisturbed_5200",
    "Ctouch":"exposureLearndisturbed_2600","Ctouchrgb":"movingReadcontext_2700",
    "Clight":"exposureLearndisturbed_5200","Csurface":"movingReadcontext_2700",
    "Cburst24":"burstSyncsmooth_2400","Cburst48":"burstSyncsmooth_4800","Carm":"litArmatlas_4200"}
extras=['litArmatlas_4200','pointFine_14600','viewcolourplane_6400','contactObserved_4400']
files=['seal_c_stream','seal_forecast_photometry','render_lit_robot','render_aligned_radiance','clip_material_buffer','moving_radiance',
       'neural_point_paint','render_moving_radiance','render_burst_motion','burst_reconstruction','grip_contact_motion','read_contact_motion',
       'aligned_radiance','lit_robot_model','score_paired_subject','score_memento','offline_subject_boxes','score_link_checkpoints',
       'score_object_region','common','emit_surface','evaluate_layer_variants']
record=root/'fixed_layer_comparison_v1.json'
def freeze():
    sig=signature()
    paths=sorted(set(candidates.values())|set(extras))
    keys=set(sig['fit'])
    for tag in paths:
        d=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
        assert set(d['keys'])==keys,tag
        if tag=='viewcolourplane_6400':assert d['pretrained']=='pointFine_14600'
    mark=dict(upstream=sig,heads=candidates,weights={t:sha(root/(t+'.pt'))for t in paths},
              code={s:sha(Path(s+'.py')) for s in files},
              source_C=sha(root/'C_prediction_provenance.json'),
              reference='locked_link_materials',steps=[3000,4000],
              rules='Highest mean local score across both 120-video runs subject to PSNR >= matched B - 0.01 dB at each step. Report attainment separately: each >= 1.05 times matched B. Include previous C + layers.')
    if not record.exists():
        with record.open('x')as f:json.dump(mark,f,indent=1)
    assert json.loads(record.read_text())==mark
    print('frozen',sha(record),len(keys),len(candidates))
def verify(tag,step,probe):
    meta=json.loads(record.read_text())
    assert signature()==meta['upstream'] and candidates==meta['heads']
    assert all(sha(Path(k+'.py'))==z for k,z in meta['code'].items())
    assert all(sha(root/(k+'.pt'))==z for k,z in meta['weights'].items())
    assert sha(root/'C_prediction_provenance.json')==meta['source_C']
    base=seal if tag[0]=='B' else work/'command_forecast_C'
    folder=base/step
    marks=list(folder.glob('model_*of*.json'))
    assert len(marks)==(3 if tag[0]=='B'else 5)
    assert all(json.loads(p.read_text())==meta['upstream']for p in marks)
    pool=sorted(rows('test'),key=length,reverse=True)
    assert len(set(map(key,pool)))==len(pool)==120
    if not probe:assert {p.stem for p in folder.glob('*.npz')}==set(map(key,pool))
    return folder,pool[:1]if probe else pool

def models(tag):
    shared=canvas('litArmatlas_4200')
    if tag=='Carm':return lambda packet,trace:emit_arm(shared,packet)
    if tag.startswith('Cburst'):
        net=burst.restore(candidates[tag]);grip=burst.track('slipFitphysical_4300')
        return lambda packet,trace:burst.emit(net,packet,shared,burst.prepare(packet[1],grip))
    net=restore(candidates[tag])
    color=paint('viewcolourplane_6400')if tag=='Bpaint'else pointModel('pointFine_14600')
    touch=tag.startswith('Ctouch')
    if touch:
        grip=burst.track('slipFitphysical_4300');field=FingerField().cuda().eval();fix=coupling('contactObserved_4400')
    @torch.no_grad()
    def forward(packet,trace):
        if touch:
            motion=burst.prepare(packet[1],grip)
            torch.set_float32_matmul_precision('highest')
            pose=estimate(fix,observe(packet[1],trace,motion,field))[0]
            torch.set_float32_matmul_precision('high')
            trace=(pose,*trace[1:])
        return emit(net,packet,shared,trace,color)
    return forward

def make(tag,step,folder,pool,dest,probe):
    deterministic()
    net=models(tag)
    entries=[]
    t=time.monotonic()
    for j,r in enumerate(pool):
        path=folder/(key(r)+'.npz')
        sealrow=json.loads(path.with_suffix('.json').read_text())
        assert sealrow['reference']==sha(pred(O/(step+'step')/(tag[0]+'/inference'),r))
        assert sealrow['frames']==length(r)and sealrow['checkpoint'].endswith('_step_'+step.zfill(8)+'.pt')
        assert path.stat().st_size==sealrow['bytes'] and sha(path)==sealrow['sha256']
        packet,trace=read(path)
        data=net(packet,trace)
        if probe:assert np.array_equal(data,net(packet,trace))
        assert data.dtype==np.uint8 and data.shape==(length(r),240,320,3)
        f=dest/(key(r)+'.mp4')
        if not f.exists():video_write(f,data)
        else:raise FileExistsError(str(f))
        entries.append(dict(task=r['task'],episode=r['source_episode_index'],tag=dest.name,source=str(f),sha256=sha(f),
                            frames=len(data),raw_sha256=sealrow['raw'],field_sha256=sealrow['sha256']))
        del data,packet,trace
        if j%10==0:print(tag,step,'sealed',j+1,len(pool),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    assert len(list(dest.glob('*.mp4')))==len(entries)
    with (dest/'inputs.json').open('x')as f:json.dump(entries,f,indent=1)

def run(tag,step,probe):
    assert step in ('3000','4000') and tag in candidates
    start=time.monotonic()
    folder,pool=verify(tag,step,probe)
    if probe:
        trial=tempfile.TemporaryDirectory(dir=work)
        dest=Path(trial.name)
    else:
        dest=root/('final_layers_'+tag+'_'+step)
        dest.mkdir(exist_ok=False)
    make(tag,step,folder,pool,dest,probe)
    print(tag,step,'exports complete',len(pool),round(time.monotonic()-start,2))
    torch.cuda.empty_cache()
    env=os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG",None)
    subprocess.run([sys.executable,'-c','from score_link_checkpoints import audit; from pathlib import Path; import sys; audit(sys.argv[1],Path(sys.argv[2]),sys.argv[3]=="1")',step,str(dest),str(int(probe))],check=True,env=env)
    if probe:trial.cleanup()
    print(tag,step,'finished',len(pool),round(time.monotonic()-start,2))
if __name__=='__main__':
    if sys.argv[1]=='lock':freeze()
    else:run(sys.argv[1],sys.argv[2],'--probe'in sys.argv)

