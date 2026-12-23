"""Sufficient statistics for exact LoRA on the last FFN, before final layer norm."""
import sys
import numpy as np
import torch
from stage22 import manifest, BASE
from stage22_features import encoder, waveform, MODELS

CACHE = BASE/'runs/stage23'


@torch.inference_mode()
def extract(name):
    d = manifest()
    model = encoder(name)
    layer = model.encoder.layers[-1]
    proj = layer.feed_forward.output_dense
    assert model.config.do_stable_layer_norm and getattr(layer,'adapter_layer',None) is None
    stash = {}
    def capture_input(_,args):
        stash['x'] = args[0].mean(1)
    def capture_output(_,args,out):
        z = out[0] if isinstance(out,tuple) else out
        stash['z'] = z.mean(1)
    proj.register_forward_pre_hook(capture_input)
    layer.register_forward_hook(capture_output)
    x = np.full((len(d),proj.in_features),np.nan,np.float32)
    z = np.full((len(d),proj.out_features),np.nan,np.float32)
    count = 0
    for _,g in d.groupby('samples'):
        for start in range(0,len(g),24):
            batch = g.iloc[start:start+24]
            samples = np.stack([waveform(r) for r in batch.itertuples()])
            model(torch.from_numpy(samples))
            x[batch.index] = stash['x'].numpy()
            z[batch.index] = stash['z'].numpy()
            if count//300!=(count+len(batch))//300:
                print(name,count+len(batch),flush=True)
            count += len(batch)
    assert np.isfinite(x).all() and np.isfinite(z).all()
    # Validate pooled low-rank updates against actual nonzero changes to the FFN.
    torch.manual_seed(23)
    A = torch.randn(8,proj.in_features)*.01
    B = torch.randn(proj.out_features,8)*.01
    def adapt(_,args,out):
        return out+2*((args[0]@A.T)@B.T)
    hook = proj.register_forward_hook(adapt)
    errors = []
    for _,g in d.groupby('speaker'):
        i = g.index[0]
        model(torch.from_numpy(waveform(d.iloc[i])[None]))
        expected = torch.from_numpy(z[i])+2*B@(A@torch.from_numpy(x[i]))
        err = (expected-stash['z'][0]).norm()/expected.norm()
        errors.append(float(err))
    hook.remove()
    assert max(errors)<.001,errors
    tmp = CACHE/(name+'.tmp.npz')
    np.savez(tmp,x=x,z=z,ids=d.pcm_hash.to_numpy(str),sha=MODELS[name][1],errors=errors)
    tmp.replace(CACHE/(name+'.npz'))
    print(name,count,'relative errors',errors,flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(5)
    for name in sys.argv[1:] or MODELS:
        extract(name)
