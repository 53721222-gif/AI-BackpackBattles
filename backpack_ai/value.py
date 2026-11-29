"""Small directed graph value network for local MPS training."""
from __future__ import annotations
import torch
from torch import nn
from .relations import NODE_DIM, EDGE_DIM

VALUE_KIND = 'relational-value-v2'
VALUE_KIND_V3 = 'relational-value-v3'
VALUE_KIND_V4 = 'relational-value-v4-paired'
VALUE_KIND_V5 = 'relational-value-v5-contact-ranking'
TYPE_NAMES = ('bag','consumable','food','pet','weapon','shield','armor','gloves',
              'shoes','helmet','accessory','potion','card','gem','scroll','book',
              'skill','chess_piece','spell','melee','ranged','effect','holy','magic',
              'vampiric','dark','nature','fire','ice','musical')
V3_NODE_DIM = NODE_DIM + len(TYPE_NAMES) + 7
V3_EDGE_DIM = EDGE_DIM + 8


def feature_signature():
    """Bind new value checkpoints to executable feature/forward semantics."""
    import hashlib
    from .provenance import ROOT
    h=hashlib.sha256()
    for name in ('value.py','relations.py','static_rules.py','lns.py'):
        h.update(name.encode());h.update((ROOT/'backpack_ai'/name).read_bytes())
    return h.hexdigest()


def weights_signature(state_dict):
    """Stable across torch.save containers, filenames and metadata edits."""
    import hashlib
    h=hashlib.sha256()
    for key,tensor in sorted(state_dict.items()):
        tensor=tensor.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


LEGACY_WEIGHT_SEMANTICS={
    '8858ec0fd9f67cf1cae7ea5465b2c17024f4f0c8f240b8ea74777d66e6f81142':'r5',
    '14337e612e93ee5802c69bd010c694901e7623d24ed54e49165053854c94757a':'r5',
    '78661014f57394c978a30d65fd8531c33dedec2d7047e2f1bcc78cae3cb94a05':'r6',
}


def confident_preferences(targets, counts, min_gap=.125):
    """Conservative Wilson separation, including all-win/all-loss small samples."""
    if bool((counts<=0).any()):raise ValueError('positive combat sample counts required')
    z=1.96;denom=1+z*z/counts
    center=(targets+z*z/(2*counts))/denom
    radius=z*torch.sqrt(targets*(1-targets)/counts+z*z/(4*counts*counts))/denom
    low=center-radius;high=center+radius
    separated=(low.unsqueeze(1)>high.unsqueeze(0)) | (low.unsqueeze(0)>high.unsqueeze(1))
    return separated & (targets.unsqueeze(1)-targets.unsqueeze(0)).abs().ge(min_gap)

class LayoutValue(nn.Module):
    def __init__(self, item_count, dim=64, version=2):
        super().__init__()
        self.embedding = nn.Embedding(item_count+1, dim, padding_idx=0)
        self.version=version
        self.node = nn.Linear(V3_NODE_DIM if version>=3 else NODE_DIM, dim)
        self.edge = nn.Sequential(nn.Linear(V3_EDGE_DIM if version>=3 else EDGE_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        self.source = nn.Linear(dim, dim)
        self.target = nn.Linear(dim, dim)
        self.update = nn.Sequential(nn.Linear(dim*2, dim), nn.GELU(), nn.LayerNorm(dim))
        self.readout = nn.Sequential(nn.Linear(dim+10, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, ids, gems, nodes, edges, context):
        valid = ids.ne(0)
        x = self.embedding(ids) + self.node(nodes)
        # Socket position is preserved with a deterministic weight per slot.
        weights = torch.arange(1, 9, device=ids.device, dtype=x.dtype).view(1, 1, 8, 1)/8
        x = x + (self.embedding(gems)*weights).sum(2)/8
        pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1)
        active = nodes[:, :, 34].gt(0.5)
        pair_mask = pair_mask & active.unsqueeze(2) & active.unsqueeze(1)
        pair_mask = pair_mask & ~torch.eye(ids.shape[1], device=ids.device, dtype=torch.bool).unsqueeze(0)
        message = torch.tanh(self.source(x).unsqueeze(2) + self.target(x).unsqueeze(1) + self.edge(edges))
        if self.version == 4:
            has_contact = edges[:, :, :, 4:14].abs().sum(-1).gt(0)
            active_edges = pair_mask & has_contact
            message = message.masked_fill(~active_edges.unsqueeze(-1), 0)
            deg = active_edges.sum(1).clamp_min(1).unsqueeze(-1)
            received = message.sum(1) / deg
        else:
            message = message.masked_fill(~pair_mask.unsqueeze(-1), 0)
            received = message.sum(1) / valid.sum(1).clamp_min(1).view(-1, 1, 1)
        x = self.update(torch.cat([x, received], -1))
        pooled = (x * valid.unsqueeze(-1)).sum(1)/valid.sum(1).clamp_min(1).unsqueeze(-1)
        return self.readout(torch.cat([pooled, context], -1)).squeeze(-1)


def collate(records, device):
    import numpy as np
    n = max(len(r[0]) for r in records)
    b = len(records)
    arrays = [np.zeros((b,n),dtype=np.int64), np.zeros((b,n,8),dtype=np.int64),
              np.zeros((b,n,records[0][2].shape[-1]),dtype=np.float32),
              np.zeros((b,n,n,records[0][3].shape[-1]),dtype=np.float32), np.zeros((b,10),dtype=np.float32)]
    for i, row in enumerate(records):
        k=len(row[0]);arrays[0][i,:k]=row[0];arrays[1][i,:k]=row[1]
        arrays[2][i,:k]=row[2];arrays[3][i,:k,:k]=row[3];arrays[4][i]=row[4]
    return [torch.from_numpy(a).to(device) for a in arrays]


def load_value(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get('kind') not in (VALUE_KIND, VALUE_KIND_V3, VALUE_KIND_V4,VALUE_KIND_V5):
        raise ValueError(f'incompatible relational value checkpoint; expected {VALUE_KIND}')
    if state['kind']==VALUE_KIND_V5:
        from .provenance import fingerprints
        current=fingerprints()
        if any(state.get('metadata',{}).get('fingerprints',{}).get(k)!=current[k] for k in ('items','rules','oracle')):
            raise ValueError('contact-ranking item/rule/oracle version mismatch')
        if state.get('metadata',{}).get('feature_version')!=4:raise ValueError('contact-ranking feature version mismatch')
        if state['metadata'].get('feature_signature')!=feature_signature():raise ValueError('contact-ranking feature implementation mismatch')
        model=LayoutValue(len(state['item_to_idx']),version=4).to(device)
    else:
        declared=state.get('metadata',{}).get('legacy_forward')
        if declared is not None and declared not in ('r5','r6'):raise ValueError('unknown legacy forward semantics')
        known=LEGACY_WEIGHT_SEMANTICS.get(weights_signature(state['model'])) if state['kind']==VALUE_KIND_V4 else None
        if known and declared and known!=declared:raise ValueError('legacy forward contradicts registered weights')
        mode=known or declared
        if mode is None and state['kind']==VALUE_KIND_V4:
            raise ValueError('ambiguous legacy v4 checkpoint: metadata.legacy_forward must explicitly be r5 or r6')
        is_r6=mode=='r6'
        if is_r6:from .legacy_value_r6 import LayoutValue as Legacy
        else:from .legacy_value_r5 import LayoutValue as Legacy
        model=Legacy(len(state['item_to_idx']),version=2 if state['kind']==VALUE_KIND else 3).to(device)
        model.feature_adapter='r6' if is_r6 else 'r5'
    model.load_state_dict(state['model']);model.eval()
    return model, state


def value_features(layout, item_db, runtime, index, model=None, version=None, predicate_cache=None):
    adapter=getattr(model,'feature_adapter',None)
    if adapter:
        if version is not None and version!=model.version:raise ValueError('legacy feature version cannot be changed')
        if adapter=='r5':from .legacy_value_r5 import value_features as legacy_features
        else:from .legacy_value_r6 import value_features as legacy_features
        return legacy_features(layout,item_db,runtime,index,model,version,predicate_cache)
    import numpy as np
    from .relations import features
    from .static_rules import predicate
    from .board import is_bag
    row=features(layout,item_db,runtime,index)
    version=version or getattr(model,'version',2)
    if version not in (3,4):return row
    ids,gems,nodes,edges,context=row;entries=layout['items']+layout.get('storage',[])
    extra=np.zeros((len(entries),len(TYPE_NAMES)+7),np.float32)
    valid=np.zeros((*edges.shape[:2],8),np.float32)
    if version==4:
        from .lns import Geometry
        geo=Geometry(item_db,runtime);ps=[geo.position(e) for e in layout['items']]
        for i,e in enumerate(layout['items']):
            for j,t in enumerate(layout['items']):
                if i==j:continue
                for color in range(4):edges[i,j,4+color]=(ps[i].stars[color]&ps[j].mask).bit_count()/max(1,ps[j].mask.bit_count())
                if item_db[e['id']].get('linkage',{}).get('related_columns') and (edges[i,j,2] or edges[i,j,3]):edges[i,j,12]=1
    # Call-local caches may be shared across layouts from the SAME item_db.
    # These predicates depend on names/color, never candidate coordinates.
    predicate_cache={} if predicate_cache is None else predicate_cache
    for i,e in enumerate(entries):
        d=item_db[e['id']]
        extra[i,:len(TYPE_NAMES)]=[t in d.get('types',[]) for t in TYPE_NAMES]
        extra[i,-7:]=[float(d.get('cd',0))/10,float(d.get('stamina_cost',0))/5,
                       float(d.get('min_dam',0))/40,float(d.get('max_dam',0))/40,
                       float(d.get('accuracy',100))/100,float(d.get('price',0))/30,
                       len(d.get('grid',{}).get('collision_cells',[]))/10]
        for j,t in enumerate(entries):
            if i==j or i>=len(layout['items']) or j>=len(layout['items']):continue
            for color in range(4):
                bag=is_bag(item_db,e['id']);key=(e['id'],t['id'],color,bag,bool(t.get('crafted'))) if version==4 else (e['id'],t['id'],color,bag)
                if key not in predicate_cache:
                    predicate_cache[key]=predicate(item_db,e['id'],t['id'],color,bag=bag,runtime=runtime,target_entry=t if version==4 else None)
                v=predicate_cache[key]
                geom=edges[i,j,9] if (bag and color==0) else (0.0 if bag else edges[i,j,4+color])
                valid[i,j,color]=float(v is True)*(0.15+0.85*geom)
                valid[i,j,4+color]=float(v is not None)*(0.15+0.85*geom)
    return ids,gems,np.concatenate([nodes,extra],-1),np.concatenate([edges,valid],-1),context
