"""Offline diagnostics only. Read the stored outputs and report errors by foreground and phase."""
from common import *
import math,sys,time
from audit_preview_limit import phases
dev=P(os.environ['localdir'])
folder=P(os.environ['runroot'])
method_names=['B','C','pixel_direct_2400_1','close_detail_1200_1','triplane_8000_motion_first_5100_rigid','triplane_8000_layered']
def luminance(x):
    return x.astype('f')@np.array([.114,.587,.299],dtype='f')
def component(d):
    x=luminance(d)
    f=np.stack([cv2.GaussianBlur(q,(5,5),1.25)for q in x])
    return x,x-f
def go(probe):
    table={(x['task'],x['episode'],x['tag']):x for x in json.loads((dev/'development_inputs.json').read_text())}
    selected=[r for r in read_rows('dev') if (r['task'],r['source_episode_index'],'GT')in table]
    assert len(selected)==8
    records={}
    for r in sorted(selected,key=nframes,reverse=True)[:1 if probe else 8]:
        tag=(r['task'],r['source_episode_index'])
        item=key(r)
        with np.load(S/'gt'/(item+'.npz'))as z:labels=z['x']
        mask=labels[...,7]>128
        ind=np.arange(0,nframes(r),4)
        gt=bgr(table[(*tag,'GT')]['source'],ind)
        with np.load(dev/'dev'/(item+'.npz'))as f:boxes=f['crops'][ind];ok=f['valid'][ind]
        a,_=np.mgrid[0:240,0:320];b=np.arange(320)[None,:]
        left,top,w,h=boxes.T[:,:,None,None]
        roi=(a>=top)&(a<top+h)&(b>=left)&(b<left+w)&ok[:,None,None]
        info=phases(r)
        moved=(info['moved_clear']|info['moved_obscured'])[ind]
        eroded=np.stack([cv2.erode(m.astype('uint8'),np.ones((5,5),'uint8'))for m in mask]).astype(bool)
        rim=np.stack([cv2.dilate(m.astype('uint8'),np.ones((5,5),'uint8'))for m in mask]).astype(bool)
        space={'object':mask,'body':eroded,'boundary':rim&~eroded,'context':~rim}
        records[item]={}
        y,high=component(gt)
        for name in method_names:
            src=table[(*tag,name)]['source']if (*tag,name)in table else folder/name/(item+'.mp4')
            z=bgr(src,ind)
            l,detail=component(z)
            per=(gt.astype('f')-z)**2
            mse=per.mean(-1)
            vals={}
            for label,m in space.items():
                for step,p in [('moved',moved),('home',~moved)]:
                    v=roi&m&p[:,None,None]
                    total=int(v.sum())
                    if total<20:continue
                    orig=high[v];pred=detail[v]
                    vals[label+'_'+step]=[total,(mse[v]).sum(dtype='d'),(orig**2).sum(dtype='d'),(pred**2).sum(dtype='d'),(orig*pred).sum(dtype='d')]
            records[item][name]=vals
    for name in method_names:
        print(name,end=' ')
        for k in ['body_moved','boundary_moved','context_moved','object_home']:
            n,m,t,p,r=np.array([z[name][k]for z in records.values() if k in z[name]]).sum(0)
            print(k,[round(10*math.log10(255**2*n/m),2),round(math.sqrt(p/t),3),round(r/math.sqrt(p*t),3)],end=' ')
        print()
    if not probe:
        with (folder/'visible_object_detail_breakdown.json').open('x')as fp:json.dump(records,fp)
if __name__=='__main__':go('--probe'in sys.argv)
