"""Atomic buying-only checkpoint with exact optimizer/shuffle RNG continuation."""
import os,random
from pathlib import Path
import torch

def save(path,model,optimizer,rng,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    payload=dict(schema=2,buying_state_dict=model.state_dict(),buying_optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(),python_rng=random.getstate(),global_dim=model.global_dim,action_dim=model.action_dim,
        widths=model.widths,metadata=metadata,placement_feedback=False)
    torch.save(payload,temp);os.replace(temp,path)

def restore(path,model,optimizer,rng):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if (payload['global_dim'],payload['action_dim'],tuple(payload['widths']))!=(model.global_dim,model.action_dim,model.widths):raise ValueError('Checkpoint schema does not match buying MLP')
    if payload['schema']!=2 or payload['placement_feedback']:raise ValueError('Not a frozen-placement buying checkpoint')
    model.load_state_dict(payload['buying_state_dict']);optimizer.load_state_dict(payload['buying_optimizer'])
    rng.bit_generator.state=payload['numpy_rng'];torch.set_rng_state(payload['torch_rng']);random.setstate(payload['python_rng'])
    return payload['metadata']
