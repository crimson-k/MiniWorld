"""Distribute distinct trajectories across GPU workers without changing the official RNG stream."""
from probe_b_motion import *
import fcntl
class Pending:
    def __init__(self,split):
        self.pool=rows(split)
        self.idx={key(r):i for i,r in enumerate(self.pool)}
        self.exclude=set(sum(json.loads((J/'early_sets.json').read_text()).values(),[]))
        self.locks=(J/(split+'.locks')).open('a+b')
        self.held=None
    def __contains__(self,k):
        if self.held is not None:
            assert (K/(self.held+'.npz')).exists()
            fcntl.lockf(self.locks,fcntl.LOCK_UN,1,self.idx[self.held])
            self.held=None
        if k in self.exclude or (K/(k+'.npz')).exists():return False
        try:fcntl.lockf(self.locks,fcntl.LOCK_EX|fcntl.LOCK_NB,1,self.idx[k])
        except BlockingIOError:return False
        if (K/(k+'.npz')).exists():
            fcntl.lockf(self.locks,fcntl.LOCK_UN,1,self.idx[k]);return False
        self.held=k
        return True
    def __iter__(self):
        return iter([] if self.held is None else [self.held])
if __name__=='__main__':
    split=sys.argv[1]
    pending=Pending(split)
    run(split,pending,False)
    pending.locks.close()

