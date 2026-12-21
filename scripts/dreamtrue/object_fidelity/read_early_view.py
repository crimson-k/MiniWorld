"""Stress test. Only the first four 8-frame history updates remain available."""
from encode_surface_views import PoseReader,question
from rank_surface_views import criteria,selection,modelroot,torch
from material_windows import *
class SparseMemory(PoseReader):
    def query(self,photos,mask,idx):
        # Only the prefix ending at NOW reaches query().
        n=len(photos)-1
        views=[]
        direct=[]
        for i in idx:
            tile=compose(photos,mask,[i,n],['OLD','NOW'])
            prob,confidence=self.read(tile,criteria)
            views.append([*prob.tolist(),confidence])
        # Balanced position permutations detect unstable choices.
        for cycle in range(4):
            order=np.roll(np.arange(4),cycle)
            panel=compose(photos,mask,[0,n]+[idx[j]for j in order],['INIT','NOW','A','B','C','D'])
            prob,confidence=self.read(panel,selection)
            direct.append([*prob[np.argsort(order)].tolist(),float(prob[-1]),confidence])
        return dict(frames=[4*i for i in idx],pose=views,votes=direct)

def main():
    probe=sys.argv[1]=='probe'
    torch.set_num_threads(1);t=time.monotonic()
    model=SparseMemory()
    print('loaded',round(time.monotonic()-t,1),flush=True)
    chosen=cases if not probe else {'move_playingcard_away__920125':[124],'dump_bin_bigbin__920234':[184]}
    saved={}
    def init():return dict(model=str(modelroot),code=sha(Path(__file__)),index=sha(Path('material_windows.py')),question=question,results=[])
    asked,encoded=init(),init()
    suffix='_probe'if probe else ''
    for r,f,imgs,sig,rect in videos(chosen):
        idx=[0,2,4,6]
        assert f//4>max(idx)
        for j in idx+[f//4]:
            uid=key(r),j
            if uid not in saved:saved[uid]=model.frame(imgs[j],sig[j])
        relative=model.query(imgs,sig[:,:,:,3],idx)
        code=model.compare(saved[key(r),f//4],[saved[key(r),j]for j in idx])
        for name,each,result in [('early_pose',encoded,code),('early_asked',asked,relative)]:
            result.update(episode=key(r),query=f,frames=[4*j for j in idx])
            each['results'].append(result)
            (p/('cosmos_'+name+suffix+'.json')).write_text(json.dumps(each,indent=2))
        print('query',key(r),f,round(time.monotonic()-t,1),np.round(code['texture'],3),flush=True)
    assert len(asked['results'])==(2 if probe else 24)
    print('calls',model.calls,'seconds',round(time.monotonic()-t,2),'gpu_MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
