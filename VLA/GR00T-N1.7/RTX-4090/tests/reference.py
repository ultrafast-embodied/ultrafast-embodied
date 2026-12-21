"""Independent official eager forward, including the official four-step loop."""
from model import *
from unittest.mock import patch
from transformers.feature_extraction_utils import BatchFeature

@torch.inference_mode()
def reference(m,obs,noise):
    f=m.p.process_observation(obs,TAG)
    z=BatchFeature({k:gpu(v) for k,v in f.items()})
    b=m.backbone(z)
    backbone=b.backbone_features.clone()
    history=[]
    times=[]
    def hook(_module,args):
        history.append(args[0].clone())
        times.append(args[1].clone())
    handle=m.h.action_encoder.register_forward_pre_hook(hook)
    def fixed(*args,**kwargs):
        assert tuple(kwargs['size'])==tuple(noise.shape)
        return noise.to(kwargs['device'],kwargs['dtype']).clone()
    try:
        with patch('torch.randn',fixed):
            pred=m.h.get_action(b,z)
    finally:
        handle.remove()
    assert torch.cat(times).tolist()==[0,250,500,750]
    hist=torch.stack(history[1:]+[pred.action_pred])
    result=m.p.decode_action(pred.action_pred.float().cpu().numpy(),TAG)
    return dict(pix=z.pixel_values,state=z.state,backbone=backbone,vl=pred.backbone_features,
                st=pred.state_features,history=hist,out=np.concatenate([result[k] for k in KEYS],-1))
