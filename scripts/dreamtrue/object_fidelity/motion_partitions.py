"""Split by paired source scenes throughout, using only the fitting split."""
import hashlib
from prepare_surface_labels import train_examples
def split(row):
    return int(hashlib.sha256(('pose-1-'+str(row['pair'])).encode()).hexdigest(),16)%3
def learning(fold):
    pool=train_examples()
    group=[r for r in pool if split(r)!=fold]
    assert not {r['pair']for r in group}.intersection(r['pair']for r in pool if split(r)==fold)
    assert 240<len(group)<335
    return group

