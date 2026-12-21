from miniworld.canonical_memory import *
import os
torch.manual_seed(43)
torch.set_num_threads(1)
m=CanonicalMemory(1152).cuda()
p=Packets.__new__(Packets)
p.root=Path(os.environ['MW_BANK_INPUTS']);p.cache={};p.table={};p.split="train"
files=sorted((p.root/'labels').glob('*.npz'))
names=[f.stem for f in files]
for name in names:
 f=p.root/'train'/(name+'.npz')
 p.table[name]=[len(np.load(f)['pose']),digest(f)]
t=32
x=torch.randn((2,48,t,15,20),device="cuda")
ctx=torch.randn((2,t,300,1152),device="cuda")
arm=torch.zeros((2,1,125,240,320),device='cuda',dtype=torch.bool)
for j in range(3):
 keys=names[j*2:j*2+2]
 inputs=p.inputs(keys,[0,0],t,'cuda')
 target=p.supervision(keys,[0,0],j+1,'cuda')
 with torch.autocast('cuda',dtype=torch.bfloat16):
  m.prepare(inputs,arm,target,x)
  assert not ((m.indices==target[0][:,None])&m.selected).any()
  out=m.inject(ctx)
  a,b=m.aux
  print(keys,'active',m.alpha.sum().item(),m.selected.sum().item(),'loss',a.item(),b.item(),flush=True)
 loss=(out.float()-ctx).abs().mean()+a+b
 loss.backward()
 assert all(q.grad is not None and q.grad.isfinite().all() for q in m.parameters())
 m.publish()
 print('writes',m.writes.item())
m.eval()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 old=m.clouds.clone()
 m.prepare(inputs,arm)
 m.complete(x[:,:,:8])
 head=m.inject(ctx[:,:16]).clone()
 m.complete(torch.cat([x[:,:,:8],-x[:,:,8:]],2))
 torch.testing.assert_close(m.inject(ctx[:,:16]),head,rtol=0.,atol=0.)
 other=inputs[1].clone(); other[:,16:]=0
 m.prepare((inputs[0],other),arm)
 m.complete(x)
 torch.testing.assert_close(m.inject(ctx[:,:16]),head,rtol=0.,atol=0.)
 assert torch.equal(old,m.clouds)
 print('verified prefix and freeze',torch.cuda.max_memory_reserved()/1048576)
