"""Pivot from independent pose votes; same contact hypotheses as CommandMotion."""
from infer_command_motion import load_cmd,command_infer,CommandMotion,rows,key,root
from motion_anchor_vote import AnchorVote
import torch
class VoteMotion(CommandMotion):
    def __init__(self):
        super().__init__(True)
        self.vote=AnchorVote()
    def origin(self,f,base):
        v=self.photo((2.*f-1.).contiguous(memory_format=torch.channels_last))
        with torch.no_grad():p0=self.vote(f,base)
        return v,p0
def load_variant(tag,probe=False):
    state=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    if not probe:assert set(state['keys'])==set(map(key,rows('fit')))
    assert not set(state['keys']) & set(map(key,rows('dev')+rows('test')))
    net=VoteMotion().cuda().eval()
    if tag.startswith(('voted_anchor','testPivot')):
        base=load_cmd('motion_first_5100')
        miss,extra=net.load_state_dict(base.state_dict(),strict=False)
        assert not extra and all(k.startswith('vote.')for k in miss)
        net.vote.load_state_dict(state['weights'])
    else:net.load_state_dict(state['weights'])
    return net

