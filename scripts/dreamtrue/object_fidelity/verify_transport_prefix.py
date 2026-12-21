"""Train-development only. Check future-invariance of the deployed causal memory readout at a nonbatch boundary."""
from common import *
from rgb_io import robot
import os,sys,time,io
import torch
from emit_history_bank import predict as patch_predict
from emit_causal_patches import predict as short_predict
from history_patch_bank import PatchBank
from read_causal_patches import PatchReader
root=P(os.environ['runroot'])
models=[('bank_900',PatchBank,patch_predict,'bank'),('reader_850',PatchReader,short_predict,'reader')]
def packet(x):
 f=io.BytesIO()
 np.savez(f,bgr=x)
 f.seek(0)
 return f
torch.set_num_threads(1)
torch.backends.cudnn.benchmark=False
rows=read_rows('dev')
r=next(r for r in rows if r['source_episode_index']==920125)
a=np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))['bgr']
obs=bgr(D/r['video'],[0])
n=len(a)
arm=robot(r,range(n))
for label,factory,forward,mode in models:
 mod=factory().eval().to('cuda',memory_format=torch.channels_last)
 mod.load_state_dict(torch.load(root/(label+'.pt'),map_location='cpu',weights_only=False)['model'])
 y=forward(mod,packet(a),obs,arm,mode)
 changed=a.copy();cmd=arm.copy()
 # Frames 0..92 are identical. The replacement cuts a 16-frame minibatch in two.
 changed[93:]=a[93:][::-1]
 cmd[93:]=arm[93:][::-1]
 z=forward(mod,packet(changed),obs,cmd,mode)
 print(label,'prefix_changed_pixels',int((y[:93]!=z[:93]).any(-1).sum()),'suffix_changed_pixels',int((y[93:]!=z[93:]).any(-1).sum()),flush=True)
 assert np.array_equal(y[:93],z[:93]) and (y[93:]!=z[93:]).any()
 del mod

