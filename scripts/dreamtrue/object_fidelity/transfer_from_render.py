"""Predict a moving appearance surface without reading saved trajectories.
Independent of checkpoint. Input = commanded FK, first RGB and the current model stream.
This file imports neither ground-truth motion nor precomputed benchmark crops.
"""
from render_aligned_radiance import restore,canvas,pointModel,emit
from render_burst_motion import prepare,track
from predict_render_pose import VisualPrior,load as visual_sensor,solve_pose,center,commands,response_motion,predict
from moving_prior_inputs import update
from sample_actor_view import *
from clip_material_buffer import root
from sealed_camera_stream import read
from common import video_write
import sys,time,json
def objects():
    return reader(),read_response("motorFull_3200")[0],visual_sensor('followPhoto_2100'),VisualPrior('softPhotos'),track('slipFitphysical_4300')
@torch.no_grad()
def forecast(r,packet,system):
    locator,srv,camera,field,walker=system
    y,pack=packet;x,uv,g,ref,origin,pose,top,tf,start,size=pack
    observed=batchval(read_video(D/r['video'],[0]))
    image,offset=anchor(locator,observed,batchval(robot(r,[0])))
    assert torch.equal(offset.float(),top)
    physical=prepare(pack,walker)
    torch.set_float32_matmul_precision("highest")
    code,q,b,_,error=field.match(image,offset,pose[0,3:6])
    tau=(.53-error).clamp(0.,.23)/.23
    calibrated=center(pose,pose[:,3:6]*(1.-tau)+q[None]*tau)
    torch.set_float32_matmul_precision("high")
    correction=predict(srv,r,image,offset)[0]
    signal,fk=commands(r)
    arm=torch.from_numpy(response_motion(signal,fk,correction)).cuda()
    first=(code.expand(len(pose)),b.expand(len(pose),3,3),error.expand(len(pose)))
    inp=(y,x,uv,origin,calibrated,image,offset)
    view=solve_pose(camera,field,(inp,first,arm))[0][-1]
    z=update(view[::4],physical)
    return z,code.reshape(1),b.reshape(1,3,3),error.reshape(1)
def run(step,tags,probe):
    from score_development_full import run as score
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    system=objects()
    m=canvas("litArmatlas_4200");point=pointModel("pointFine_14600")
    pool=sorted(rows("dev"),key=length,reverse=True)
    assert len(pool)==48
    from collect_command_palette import store as sources,src
    from rgb_io import pred,sha
    from render_lit_robot import capture
    base=base_model(),suite()
    directory=sources(step)
    suffix='_rawB'+step+'_dev48'+('_probe'if probe else '')
    models={tag+suffix:restore(tag) for tag in tags}
    for n in models:(root/n).mkdir(exist_ok=False)
    t=time.monotonic()
    for i,r in enumerate(pool[:1 if probe else len(pool)]):
        p=directory/(key(r)+'.npz')
        meta=json.loads(p.with_suffix('.json').read_text())
        assert meta['reference']==sha(pred(src(step),r)) and meta['observed']==sha(p)
        with np.load(p)as f:packet=capture(base,r,f['bgr'])
        trace=forecast(r,packet,system)
        for n,net in models.items():
            v=emit(net,packet,m,trace,point)
            video_write(root/n/(key(r)+'.mp4'),v)
        if i%4==0:print('sealed',i,key(r),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    del system,m,models,point
    for tag in tags:
        name=tag+suffix
        print(name);score(name,probe)
if __name__=='__main__':run(sys.argv[1],[a for a in sys.argv[2:]if a!='--probe'],'--probe'in sys.argv)

