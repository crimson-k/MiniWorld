import torch, sys, os, json, time, numpy as np
from pathlib import Path
from miniworld.sample import parse_args,load_wan22_vae,vae_encode,read_checkpoint,load_weights,resolve_conditioning,build_dataset,build_denoiser
from miniworld.dreamtrue import attach,encode_render
from miniworld.object_memory import attach_memory
from miniworld.object_edges import decode_training
from stream_grad import rollout
def now():
 torch.cuda.synchronize();return time.monotonic()
def report(name,t):
 print(name,'seconds',round(now()-t,3),'alloc_MiB',round(torch.cuda.memory_allocated()/2**20),'peak_MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
root=Path(os.environ['data']);out=Path(os.environ['dtmp']); L=int(os.getenv('LAT',32));F=4*L-3
config=json.loads((Path(os.environ['edge'])/'control4030/launch.json').read_text())[3:]
config[config.index('--dataset_metadata_path')+1]=str(root/'metadata_train.jsonl')
config[config.index('--checkpoint')+1]=str(next(Path(os.environ['C']).glob('*_step_00004000.pt')))
if not Path(config[config.index('--vae_checkpoint')+1]).exists():
 config[config.index('--vae_checkpoint')+1]=str(next(Path(os.environ['mroot']).glob('models--Wan-AI--Wan2.2-TI2V-5B/snapshots/*/Wan2.2_VAE.pth')))
sys.argv=['bench',*config[:config.index('--robotwin_work_queue')]]
args=parse_args()
torch.manual_seed(42);torch.set_num_threads(2)
t=now(); ds=build_dataset(args);resolve_conditioning(args,ds);ds.render_root=args.dreamtrue_frames
row=ds.episodes[0];assert row['split']=='train'
ds.randomize=False
sample=ds[0];args.latent_frames=32
assert row['task']=='beat_block_hammer' and int(row['source_episode_index'])==0 and F==125
assert len(sample['render'])>=125
weights,meta=read_checkpoint(args.checkpoint)
den=build_denoiser(args).to('cuda')
attach(den.net,meta['dreamtrue']);attach_memory(den.net)
load_weights(weights,den);del weights;den.eval()
vae=load_wan22_vae(args);vae.dtype=torch.bfloat16;vae.model.to(dtype=vae.dtype)
torch.nn.utils.convert_conv3d_weight_memory_format(vae.model,torch.channels_last_3d)
with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
 first=vae_encode(vae,sample['videos'][:1].permute(3,0,1,2)[None].contiguous().cuda())
 rgbd,mask=encode_render(vae,sample['render'][None,:F].cuda(),chunk_frames=8)
 noise=first.new_empty(1,48,L,15,20).normal_()
 den.net.vace.condition(rgbd,mask)
report('load',t);t=now()
from reward_calibrated import conditioning,gradient,stack
from torch.utils.checkpoint import checkpoint
import gc
t=now()
models=stack()
report('load reward',t)
gc.collect();torch.cuda.empty_cache()
t0=t=now()
# The targets are only read by the scoring path, after generation.
with torch.autocast('cuda',dtype=torch.bfloat16):
 z,info=rollout(den,first,rgbd,mask,noise,True)
report('generate',t)
t=now()
def render(z):
 return decode_training(vae,z)[0,:,::4].permute(1,0,2,3).contiguous().add(1).div(2)
x=checkpoint(render,z,use_reentrant=True,preserve_rng_state=False)
report('decode',t)
gt,cond=conditioning(row)
assert torch.equal(sample['render'][:F:4],(cond[1].permute(0,2,3,1)*255).round().byte().cpu())
print('rendered',tuple(x.shape),'first',float((gt[0]-x.detach()[0]).abs().mean()),'step calls',info.count,info.commits)
grad=gradient(models,x,gt,cond,'both')
gc.collect(); torch.cuda.empty_cache()
t=now()
# Exact chain rule at the RGB boundary. Keep every step and both caches in autograd.
x.backward(grad)
report('generator backward',t);report('D extra full path',t0)
sv=torch.stack([info.records[i] for i in range(info.count)])
print('grad',len(info.records),float(sv.min()),float(sv[0]),float(sv[-1]),float(den.net.vace.patch.weight.grad.norm()),float(den.net.object_memory.refresh.in_proj_weight.grad.norm()))
assert sv.isfinite().all() and sv.min()>0
print('no_optimizer_step')
