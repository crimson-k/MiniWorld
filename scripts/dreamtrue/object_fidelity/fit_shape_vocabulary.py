"""Fit an unsupervised visual dictionary with training photographs and mask supervision."""
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from prepare_surface_labels import root
def partition(n=19):
    with np.load(root/'shape_signature.npz',allow_pickle=False)as f:
        x=f['shape'].reshape(len(f['tone']),-1).astype('f')
        t=f['tone']
        k=f['keys'];v=f['tile'];box=f['box']
    m=x@x.T;r=(x*x).sum(1)
    geometry=1.-2.*m/(r[:,None]+r[None,:]+1.e-6)
    e=1.-t@t.T
    with np.load(root/'colour_descriptor.npz',allow_pickle=False)as f:
        assert np.array_equal(f["keys"],k)
        desc=f["features"];v=f["tile"]
    s=.68*desc[:,:2].mean(1)+.32*desc.mean(1)
    s-=s.mean(0,keepdims=True); s/=np.linalg.norm(s,axis=1,keepdims=True).clip(1.e-7)
    appearance=1.-s@s.T
    cost=np.maximum(.11*geometry+.36*e+appearance,0.)
    C=linkage(squareform(cost,checks=False),method='average',optimal_ordering=True)
    group=cut_tree(C,n_clusters=n).flatten()
    return group,k,v,box,cost,C

