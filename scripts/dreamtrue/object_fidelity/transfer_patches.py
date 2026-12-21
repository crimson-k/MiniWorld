"""Select only previously emitted views when reading the patch bank."""
import torch
from copy_detail import known,combine
from memory_crops import indices
from recall import warp_pairs,select_bank,blur
from visible_atlas import axis,register,assess,fill

def retrieve(detect,first,cur,arm,results,options,ranker):
    edge,module=ranker
    crop,rect=known(first,cur,arm,detect)
    bank=select_bank(crop,1)
    features=axis(crop)
    assert (bank<=torch.arange(len(bank),device=bank.device)[:,None]).all()
    out={t:results['all'].clone().permute(0,2,3,1)for t in options}
    for i in torch.arange(1,len(cur),device=cur.device).split(8):
        n=len(i)
        q=torch.cat((i,i[-1:].expand(8-n)))
        x=crop[q+1]
        refs=crop[bank[q]]
        raw=x[:,None].expand_as(refs).flatten(0,1)
        aligned=warp_pairs(raw,refs.flatten(0,1)).unflatten(0,(len(q),4))
        with torch.autocast('cuda',torch.bfloat16):
            body=edge(x,aligned,'all')[0]
            learned=module(x,aligned,body,'all')[0]
            anchored=module(x,aligned,body,'first')[0] if 'oneview' in out else None
        shape=register(features,(q+1)[:,None].expand_as(bank[q]),bank[q],refs,x)
        params=assess(x,shape,True)
        _,row,col=indices(rect[q+1])
        coords=q[:,None,None],row,col
        dest=i[:,None,None],row[:n],col[:n]
        for tag,z in out.items():
            now=z[coords].permute(0,3,1,2)
            vis=x[:,3:4]
            if tag in ('pattern','oneview'):
                ref=learned if tag=='pattern' else anchored
                y=combine(x,now,ref,'contour')
            elif tag=='refine':
                y=combine(x,now,body,'contour')
                d=learned-body
                y=y+vis*(d-.9*blur(d,5))
            elif tag=='select':
                y=combine(x,now,body,'contour')+1.25*vis*(learned-body)
            else:raise KeyError(tag)
            y=fill(x,y,params,'atlas_focusink')
            z[dest]=y[:n].permute(0,2,3,1)
    return {tag:v.permute(0,3,1,2)for tag,v in out.items()}
