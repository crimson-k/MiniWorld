"""Collect per-patch affinities of the five actual VLM views. No GT, future, identity, or cross-episode banks."""
from material_windows import *
from encode_surface_views import PoseReader,question
from rank_surface_views import torch,Image
def zoom(frame,sig):
    occ=sig[:,:,3].astype('f')/255.;whole=sig[:,:,4].astype('f')/255.
    m=np.maximum(whole,occ)
    keep=(m>.42).astype('uint8')
    x,y,w,h=cv2.boundingRect(keep)
    if w*h==0:x,y,w,h=0,0,128,128
    span=max(22,min(125,int(1.30*max(w,h))))
    x0=max(0,min(128-span,x+w//2-span//2))
    y0=max(0,min(128-span,y+h//2-span//2))
    def get(a):return cv2.resize(a[y0:y0+span,x0:x0+span],(336,336),interpolation=cv2.INTER_CUBIC)
    edge=cv2.GaussianBlur(cv2.dilate(occ,np.ones((3,3),np.uint8)),(5,5),1.)
    a=.11+.89*np.clip(get(edge),0,1)
    image=np.clip(a[:,:,None]*get(frame)+(1-a[:,:,None])*128,0,255).astype('uint8')
    return image,(x0,y0,span)
class Feature(PoseReader):
    @torch.inference_mode()
    def frame(self,photo,signal):
        frame,location=zoom(photo,signal)
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        messages=[{'role':'system','content':'You are an accurate visual analyst.'},
                  {'role':'user','content':[{'type':'image'}, {'type':'text','text':question}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+'Answer:'
        data=self.processor(text=[text],images=[image],return_tensors='pt').to('cuda')
        data['pixel_values']=data['pixel_values'].bfloat16()
        output=self.model(**data,use_cache=False,output_hidden_states=True,return_dict=True)
        mask=data.input_ids[0]==self.model.config.image_token_id
        assert int(mask.sum())==144
        unit=lambda i:torch.nn.functional.normalize(output.hidden_states[i][0,mask].float(),dim=1)
        self.calls+=1
        return unit(0),unit(7),location

@torch.inference_mode()
def main():
    probe=sys.argv[1]=='probe'
    torch.set_num_threads(1)
    t=time.monotonic()
    model=Feature()
    print('loaded',round(time.monotonic()-t,2))
    chosen=cases if not probe else {'move_playingcard_away__920125':[124],'dump_bin_bigbin__920234':[184]}
    saved={};output={}
    for r,f,imgs,sig,rect in videos(chosen):
        idx=choose_frames(imgs)
        assert f//4>max(idx)
        for j in idx+[f//4]:
            key0=key(r),j
            if key0 not in saved:saved[key0]=model.frame(imgs[j],sig[j])
        now=saved[key(r),f//4]
        early=[saved[key(r),j]for j in idx]
        vals=[]
        for layer in (0,1):
            h=torch.stack([z[layer]for z in early])
            score=now[layer]@h.transpose(1,2)
            assert score.shape==(4,144,144)
            vals.append(score)
        stem=key(r)+'__'+str(f)
        output[stem+'_similarities']=torch.stack(vals).half().cpu().numpy()
        output[stem+'_zoom']=np.array([now[-1]]+[z[-1]for z in early])
        output[stem+'_frames']=4*np.array(idx)
        print(stem,round(time.monotonic()-t,2),flush=True)
    assert len(output)==(6 if probe else 72)
    np.savez_compressed(p/('cosmos_material_features'+('_probe'if probe else '')+'.npz'),**output)
    print('calls',model.calls,'sec',round(time.monotonic()-t,2),'gpu',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
