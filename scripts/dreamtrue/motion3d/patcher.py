import os, pathlib,sys
# Isolate the trainable-input version of the fixed 3-D tracking head for a VJP check.
p=pathlib.Path(os.environ['sp'])/'models/SpaTrackV2/models/tracker3D/TrackRefiner.py'
# SpaTrackerV2 (henry123-boy/SpaTrackerV2, commit 7e12274) upstream stays unchanged.
import hashlib
if hashlib.sha256(p.read_bytes()).hexdigest() != 'dbc292e253e737eb4bf0694459d3734b7f78cdb5e860752a73e081e4b53d8e09':
    raise RuntimeError("unexpected TrackRefiner.py revision")
v=p.read_text()
pat='with torch.no_grad():\n                    # integrate with feature'
assert v.count(pat)==1
v=v.replace(pat,'with torch.set_grad_enabled(torch.is_grad_enabled()):\n                    # integrate with feature')
v=v.replace('tracks[...,:3].clone().detach()','tracks[...,:3].clone()').replace('tracks[...,2:].detach()', 'tracks[...,2:].clone()')
out=pathlib.Path(os.environ['dtmp'])/'refiner_grad.py'
out.write_text(v)
