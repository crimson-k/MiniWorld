"""Select a matching past subject surface using local Cosmos-Reason1-7B.
No label, GT position, simulation identity, video name or task is visible to the VLM.
"""
from material_windows import *
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from PIL import Image
import torch
modelroot=Path('/data1/fangxuebin/models/models--nvidia--Cosmos-Reason1-7B/snapshots/3210bec0495fdc7a8d3dbb8d58da5711eab4b423')
criteria="""There are two camera views of the same small object, labeled OLD and NOW. The target is bright; the robot gripper and background are usually dimmed. Compare ONLY the physical surface of the target facing the camera. Do not compare the robot or the background. Decide whether texture details such as printed patterns, stripes, a rim or a lid on OLD would be valid references for NOW. They can be rotated and resized.
A: same face and almost the same orientation.
B: same face but noticeably turned in the image plane, rotation needed.
C: substantial tilt exposing a different surface, or a distinct side of the object.
D: flipped to the opposite face or edge-on, OLD texture would be wrong.
X: object too occluded, missing or identity unclear in at least one view.
Answer with a single letter A, B, C, D or X."""
selection="""This camera records a small object being manipulated by a robot. The mosaic has six panels. INIT, the first view, identifies the object. NOW is the query. A, B, C, D are candidate earlier views of this same object. Concentrate on the bright object and ignore the dim surroundings and black or gray grippers. Choose the best reference for the object's CURRENT visible face and orientation, for restoring texture. For a cup match the opening direction and visible wall. For a card match the printed side, not its back. For a shoe distinguish side and top. Require a clearly visible matching surface. In-plane rotation is allowed. Choose X if no reference shows it or if NOW is too occluded to tell. Answer with a single letter A, B, C, D or X."""
letters='ABCDX'
class SurfaceReader:
    def __init__(self):
        self.processor=AutoProcessor.from_pretrained(modelroot,local_files_only=True,use_fast=True)
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
            modelroot,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True,attn_implementation='sdpa').eval()
        self.model.requires_grad_(False)
        self.calls=0
        self.tokens=[]
    @torch.inference_mode()
    def read(self,frame,prompt):
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        messages=[{'role':'system','content':'You are a precise visual inspector. Select one option. Use only the pictured target object.'},
                  {'role':'user','content':[{'type':'image'}, {'type':'text','text':prompt}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+'Answer:'
        data=self.processor(text=[text],images=[image],return_tensors='pt').to('cuda')
        data['pixel_values']=data['pixel_values'].bfloat16()
        result=self.model(**data,use_cache=False,return_dict=True)
        logits=result.logits[0,-1].float()
        tokenizer=self.processor.tokenizer
        def value(s):
            ids=tokenizer(s,add_special_tokens=False).input_ids
            assert len(ids)==1
            return logits[ids[0]]
        scores=torch.stack([torch.logaddexp(value(t),value(' '+t)) for t in letters])
        self.calls+=1
        self.tokens.append(int(data.input_ids.numel()))
        return scores.softmax(-1).cpu().numpy(),float((scores.logsumexp(0)-logits.logsumexp(0)).exp().cpu())
    def query(self,photos,mask):
        # Only the prefix ending at NOW reaches query().
        n=len(photos)-1
        idx=choose_frames(photos)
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
    torch.set_num_threads(1)
    t=time.monotonic()
    model=SurfaceReader()
    print('loaded',round(time.monotonic()-t,1),flush=True)
    chosen=cases if not probe else {'move_playingcard_away__920125':[124],'dump_bin_bigbin__920234':[184]}
    data=dict(model=str(modelroot),reader=sha(Path(__file__)),index=sha(Path('material_windows.py')),criteria=criteria,selection=selection,results=[])
    file=p/('cosmos_surface_views'+('_probe'if probe else '')+'.json')
    for r,f,imgs,sig,rect in videos(chosen):
        assert len(imgs)==f//4+1
        result=model.query(imgs,sig[:,:,:,3])
        assert all(0<=v<f for v in result['frames'])
        result.update(episode=key(r),query=f)
        data['results'].append(result)
        print('query',key(r),f,'elapsed',round(time.monotonic()-t,1),'posture',np.array(result['pose']).round(2).tolist(),'votes',np.array(result['votes']).mean(0).round(3),flush=True)
        file.write_text(json.dumps(data,indent=2))
    assert len(data['results'])==(2 if probe else 24)
    print('calls',model.calls,'max_tokens',max(model.tokens),'seconds',round(time.monotonic()-t,2),'gpu_MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
