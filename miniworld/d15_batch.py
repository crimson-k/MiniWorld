"""One CPU PhysX scene per sample. Only completed video chunks advance its state."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
import torch

class NativeBatch:
    def __init__(self):
        self.workers=[]

    def reset(self,keys,starts,seeds,device):
        if not self.workers:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONWARNINGS='ignore')
            path=Path(__file__).with_name('d15_native.py')
            self.workers=[subprocess.Popen([env['pysp'],'-u',str(path)],stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,text=True,bufsize=1,env=env)for _ in keys]
        self.device=device
        self.send([['reset',k,int(i),seed]for k,i,seed in zip(keys,starts,seeds,strict=True)])
        return self.read()

    def send(self,items):
        for p,msg in zip(self.workers,items,strict=True):
            p.stdin.write(json.dumps(msg,allow_nan=False,separators=(',',':'))+'\n')

    def read(self,ack=False):
        values=[json.loads(p.stdout.readline())for p in self.workers]
        if not ack:return torch.tensor(values,device=self.device,dtype=torch.float32)

    def step(self,mode,offset,state):
        prev=state.detach().tolist() if mode=='more' else [None]*len(self.workers)
        self.send([[mode,offset,s]for s in prev])
        return self.read()

    def finish(self,state):
        self.send([['finish',s]for s in state.detach().tolist()])
        self.read(True)

    def close(self):
        for p in self.workers:
            p.stdin.close()
            p.wait()
        self.workers.clear()
