"""Autoregressive inventory/board policy and masked human/teacher recovery."""
from __future__ import annotations
import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .board import is_bag
from .lns import Geometry, SPEED_BAGS, COMBAT_BAGS
from .provenance import digest, atomic_json

KIND='autoregressive-repair-v1'
FEATURES=24
FEATURES_V3=32


def encode(entries, active, stored, geo, index, character, round_no, board_channels=16):
    from .snapshots import CLASS_NAMES
    n=len(entries); feat_dim=FEATURES_V3 if board_channels==16 else FEATURES
    nodes=np.zeros((n,feat_dim),np.float32)
    ids=np.array([index[e['id']] for e in entries],np.int64)
    gems=np.zeros((n,8),np.int64);board=np.zeros((board_channels,7,9),np.float32)
    for i,e in enumerate(entries):
        d=geo.db[e['id']];p=geo.position(active[i]) if i in active else None
        is_b=is_bag(geo.db,e['id']);tps=d.get('types',[])
        cd=float(d.get('cd') or 0)
        nodes[i,0:3]=[i not in active and i not in stored,i in active,i in stored]
        nodes[i,3:7]=[is_b,float(d.get('price',0))/30,
                       cd/10,float(d.get('stamina_cost',0))/5]
        nodes[i,7:10]=[float(d.get('min_dam',0))/40,float(d.get('max_dam',0))/40,
                        float(d.get('can_activate',False))]
        if p:
            nodes[i,10:12]=[p.row/6,p.col/8];nodes[i,12+p.rotation//90]=1
            channel=0 if is_b else 1
            m=p.mask
            while m:
                lsb=m&-m;cell=lsb.bit_length()-1;m^=lsb;r,c=cell//9,cell%9
                board[channel,r,c]=1
                if board_channels==16:
                    if is_b:
                        if e['id'] in SPEED_BAGS:board[3,r,c]+=.5
                        elif e['id'] in COMBAT_BAGS:board[4,r,c]+=.5
                        elif e['id']!='Leather Bag':board[5,r,c]+=.5
                    else:
                        freq=min(1.,1./max(.5,cd)) if (cd>0 and 'card' not in tps) else 0.
                        board[14,r,c]=freq
                        board[15,r,c]=1. if 'weapon' in tps else (-.5 if ('shield' in tps or 'armor' in tps) else (.5 if ('food' in tps or 'pet' in tps) else 0.))
            if board_channels==16 and not is_b:
                imp=min(1.,geo.importance(e)/8.)
                s0=p.stars[0]
                if s0:
                    w_weap=geo.valid_target(e['id'],'Wooden Sword',0) is True
                    w_food=geo.valid_target(e['id'],'Carrot',0) is True
                    w_mana=geo.valid_target(e['id'],'Mana Orb',0) is True or e['id']=='Battery'
                    w_emp=geo.wants_empty(e['id'],0)
                    while s0:
                        lsb=s0&-s0;cell=lsb.bit_length()-1;s0^=lsb;r,c=cell//9,cell%9
                        board[6,r,c]+=.3*imp
                        if w_weap:board[9,r,c]+=.5
                        if w_food:board[10,r,c]+=.5
                        if w_mana:board[11,r,c]+=.5
                        if w_emp:board[12,r,c]=1.
                s1=p.stars[1]
                while s1:
                    lsb=s1&-s1;cell=lsb.bit_length()-1;s1^=lsb
                    board[7,cell//9,cell%9]+=.3*imp
                s23=p.stars[2]|p.stars[3]
                while s23:
                    lsb=s23&-s23;cell=lsb.bit_length()-1;s23^=lsb
                    board[8,cell//9,cell%9]+=.3*imp
        for j,g in enumerate(e.get('gems') or []):
            if g is not None:gems[i,j]=index[g['id'] if isinstance(g,dict) else g]
        for effect in e.get('effects') or []:
            nodes[i,16]+=float(effect['stackType']-100)/10
            nodes[i,17+int(effect['triggerType'])]+=.25
        nodes[i,21]=float(e.get('crafted',False))
        p0=geo.positions(e['id'])[0]
        nodes[i,22]=p0.mask.bit_count()/10
        nodes[i,23]=len(tps)/10
        if board_channels==16:
            nodes[i,24]=p0.stars[0].bit_count()/8.
            nodes[i,25]=p0.stars[1].bit_count()/8.
            nodes[i,26]=float(geo.wants_empty(e['id'],0))
            nodes[i,27]=float('weapon' in tps)
            nodes[i,28]=float('food' in tps or 'potion' in tps)
            nodes[i,29]=float('card' in tps or e['id']=='Deck of Cards')
            nodes[i,30]=float('shield' in tps or 'armor' in tps)
            nodes[i,31]=min(1.,geo.importance(e)/10.)
    if board_channels==16:
        board[2]=board[0]*(1.-board[1])
        cards_on=[(entries[i],geo.position(active[i])) for i in active if not is_bag(geo.db,entries[i]['id']) and 'card' in geo.db[entries[i]['id']].get('types',[])]
        decks=[(entries[i],geo.position(active[i])) for i in active if entries[i]['id']=='Deck of Cards']
        for _,dq in decks:
            cur_q=dq;vis=set()
            while True:
                nxt=next(((idx,cq) for idx,(_,cq) in enumerate(cards_on) if idx not in vis and (cur_q.stars[0]&cq.mask)),None)
                if nxt is None:break
                vis.add(nxt[0]);cur_q=nxt[1]
            tail=cur_q.stars[0]
            while tail:
                lsb=tail&-tail;cell=lsb.bit_length()-1;tail^=lsb
                board[13,cell//9,cell%9]=1.
    context=np.zeros(8,np.float32);context[CLASS_NAMES.index(character)]=1;context[7]=round_no/20
    return ids,gems,nodes,board,context


def collate(rows,device):
    n=max(len(x[0]) for x in rows);b=len(rows);fdim=rows[0][2].shape[-1]
    arrays=[np.zeros((b,n),np.int64),np.zeros((b,n,8),np.int64),
            np.zeros((b,n,fdim),np.float32),np.stack([x[3] for x in rows]),
            np.stack([x[4] for x in rows])]
    for i,row in enumerate(rows):
        k=len(row[0]);arrays[0][i,:k]=row[0];arrays[1][i,:k]=row[1];arrays[2][i,:k]=row[2]
    return [torch.from_numpy(x).to(device) for x in arrays]


class SpatialResBlock(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.c1=nn.Conv2d(dim,dim,3,padding=1)
        self.c2=nn.Conv2d(dim,dim,3,padding=2,dilation=2)
        self.mix=nn.Conv2d(dim*2,dim,1)
        self.norm=nn.GroupNorm(8,dim)
        self.act=nn.GELU()

    def forward(self,x):
        h=torch.cat([self.act(self.c1(x)),self.act(self.c2(x))],dim=1)
        return self.norm(x+self.mix(h))


class RepairPolicy(nn.Module):
    def __init__(self,item_count,dim=64,board_channels=16):
        super().__init__()
        self.board_channels=board_channels
        fdim=FEATURES_V3 if board_channels==16 else FEATURES
        self.embedding=nn.Embedding(item_count+1,dim,padding_idx=0)
        self.node=nn.Linear(fdim,dim);self.context=nn.Linear(8,dim)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            dim,4,dim*2,batch_first=True,dropout=.05,norm_first=True),2)
        if board_channels==16:
            self.board=nn.Sequential(nn.Conv2d(board_channels,dim,3,padding=1),nn.GELU(),
                                     SpatialResBlock(dim),SpatialResBlock(dim))
            self.board_ctx=nn.Linear(dim,dim)
            self.action=nn.Sequential(nn.Linear(dim*3+2,dim),nn.GELU(),nn.Linear(dim,4))
        else:
            self.board=nn.Sequential(nn.Conv2d(2,dim,3,padding=1),nn.GELU(),
                                     nn.Conv2d(dim,dim,3,padding=1))
            self.action=nn.Sequential(nn.Linear(dim*2+2,dim),nn.GELU(),nn.Linear(dim,4))
        self.storage=nn.Linear(dim,1)

    def forward(self,ids,gems,nodes,board,context):
        spatial_map=self.board(board).flatten(2).transpose(1,2)
        x=self.embedding(ids)+self.node(nodes)+self.context(context).unsqueeze(1)
        if self.board_channels==16:
            x=x+self.board_ctx(spatial_map.mean(dim=1,keepdim=True))
        slot=torch.arange(1,9,device=ids.device,dtype=x.dtype).view(1,1,8,1)/8
        x=x+(self.embedding(gems)*slot).sum(2)/8
        x=self.encoder(x,src_key_padding_mask=ids.eq(0))
        b,n,d=x.shape
        coords=torch.tensor([[r/6,c/8] for r in range(7) for c in range(9)],device=x.device,dtype=x.dtype)
        xe=x.unsqueeze(2).expand(b,n,63,d);se=spatial_map.unsqueeze(1).expand(b,n,63,d)
        ce=coords.view(1,1,63,2).expand(b,n,63,2)
        if self.board_channels==16:
            query=torch.cat([xe,se,xe*se,ce],-1)
        else:
            query=torch.cat([xe,se,ce],-1)
        return torch.cat([self.action(query).flatten(2),self.storage(x)],-1)


class PolicyAdapter:
    def __init__(self,checkpoint,item_db,runtime,state,device='cpu',split_digest=None):
        s=torch.load(checkpoint,map_location=device,weights_only=False)
        self.split_digest=s.get('split_digest')
        self.index={n:i+1 for i,n in enumerate(sorted(item_db))}
        if s['item_to_idx']!=self.index:raise ValueError('repair item index mismatch')
        self.legacy=None
        if s.get('kind') is None:
            if split_digest:raise ValueError('legacy policy has no isolated experiment provenance')
            from .cli import _policy
            self.legacy=_policy(checkpoint,state,self.index,item_db,device_name=device)
            self.kind='legacy-layout-policy';return
        from .joint_policy import KIND as JOINT_KIND
        from .action_policy import KIND as ACTION_KIND,ActionPolicy,encode as action_encode,collate as action_collate,FEATURE_VERSION
        if s.get('kind') not in (KIND,JOINT_KIND,'autoregressive-joint-repair-v2','autoregressive-joint-repair-v3',ACTION_KIND):
            raise ValueError('expected autoregressive repair checkpoint')
        if split_digest and s.get('split_digest')!=split_digest:raise ValueError('repair split mismatch')
        b_ch=int(s['model']['board.0.weight'].shape[1]) if 'board.0.weight' in s['model'] else 2
        self.board_channels=b_ch
        if s['kind']==ACTION_KIND and s.get('feature_version')!=FEATURE_VERSION:raise ValueError('action feature version mismatch')
        self.encoder=action_encode if s['kind']==ACTION_KIND else encode
        self.collator=action_collate if s['kind']==ACTION_KIND else collate
        self.manual_prior=float(s.get('manual_prior',.22))
        # Legacy checkpoints retain their original decoder. New experiments can
        # expose every optional storage action that training already supervises.
        self.allow_voluntary_storage=bool(s.get('allow_voluntary_storage',False))
        self.model=(ActionPolicy if s['kind']==ACTION_KIND else RepairPolicy)(len(self.index),board_channels=b_ch).to(device)
        self.model.load_state_dict(s['model']);self.model.eval()
        self.geo=Geometry(item_db,runtime);self.state=state;self.device=device;self.kind=s['kind']
        self.joint_bags=self.kind in (JOINT_KIND,'autoregressive-joint-repair-v2','autoregressive-joint-repair-v3',ACTION_KIND)

    def choose_next(self,entries,active,stored,remaining,options,rng):
        if self.legacy is not None:
            i=remaining[0]
            scores=self.legacy({**entries[i],'_input_index':i},None)
            p=max(options[i],key=lambda p:scores.get((p.row,p.col,p.rotation//90),-1e9),default=None)
            return i,p
        row=self.encoder(entries,active,stored,self.geo,self.index,self.state['character'],self.state['round'],
                   board_channels=self.board_channels)
        with torch.no_grad():scores=self.model(*self.collator([row],self.device))[0].float().cpu().numpy()
        existing=[(other,self.geo.position(other)) for other in active.values()]
        support=filled=0
        for other,q in existing:
            if is_bag(self.geo.db,other['id']):support|=q.mask
            else:filled|=q.mask
        empty_support=support&~filled
        choices=[]
        for i in remaining:
            e=entries[i];is_b=is_bag(self.geo.db,e['id'])
            w_emp=False if is_b else self.geo.wants_empty(e['id'],0)
            for p in options[i]:
                logit=float(scores[i,(p.row*9+p.col)*4+p.rotation//90])
                if self.manual_prior and not is_b and existing:
                    syn=sum(self.geo.relation(e,p,other,q)+self.geo.relation(other,q,e,p) for other,q in existing)
                    if w_emp:syn+=1.2*(p.stars[0]&empty_support&~p.mask).bit_count()
                    logit+=self.manual_prior*syn
                choices.append((logit,i,p))
            if (self.allow_voluntary_storage or not options[i]) and not is_b and e['id'] not in self.geo.required:
                choices.append((float(scores[i,252]),i,None))
        if not choices:return remaining[0],None
        # Gumbel sampling gives each independent start real policy diversity.
        # The random stream is local to the inventory and search seed.
        temperature=.65
        _,i,p=max(choices,key=lambda x:x[0]-temperature*np.log(-np.log(max(1e-12,rng.random()))))
        return i,p


def recovery_example(record,geo,index,rng):
    entries=[];targets=[]
    # Cache records store exact rotated footprints and reference anchors. This
    # data is never used by cold construction/evaluation.
    reverse={v:k for k,v in index.items()}
    for item_id,(r,c,rot) in zip(record['items'],record['targets']):
        entries.append({'id':reverse[item_id]});targets.append({'id':reverse[item_id],'at':[r,c],'r':rot*90})
    # New caches also preserve binding/effect attributes; old caches are rejected
    # by train_repair below because they cannot recover these losslessly.
    if 'entries' in record:
        entries=copy.deepcopy(record['entries'])
        targets=[{**e,'at':t['at'],'r':t['r']} for e,t in zip(entries,targets)]
    target_storage=set(record.get('target_storage',[]))
    ordinary=[i for i,e in enumerate(entries) if not is_bag(geo.db,e['id'])]
    if not ordinary:return None
    rng.shuffle(ordinary);remove=set(ordinary[:rng.randint(1,len(ordinary))])
    active={i:t for i,t in enumerate(targets) if i not in remove and i not in target_storage}
    stored={i:entries[i] for i in target_storage if i not in remove}
    state=record.get('context') or {}
    from .snapshots import CLASS_NAMES
    character=state.get('character',CLASS_NAMES[int(record['class'])-1]);round_no=record['round']
    encoded=encode(entries,active,stored,geo,index,character,round_no)
    support=0;filled=0
    for i,e in active.items():
        if is_bag(geo.db,e['id']):support|=geo.position(e).mask
        else:filled|=geo.position(e).mask
    mask=np.zeros((len(entries),253),bool);truth=np.zeros_like(mask)
    for i in remove:
        for p in geo.positions(entries[i]['id']):
            if not (p.mask&~support or p.mask&filled):mask[i,(p.row*9+p.col)*4+p.rotation//90]=True
        if entries[i]['id'] not in geo.required:mask[i,252]=True
        # Every same-attribute remaining instance may fill any equivalent target.
        for j in remove:
            if entries[i]==entries[j]:
                if j in target_storage:truth[i,252]=True
                else:
                    t=targets[j];truth[i,(t['at'][0]*9+t['at'][1])*4+t['r']//90]=True
    truth &= mask
    if not truth.any():raise ValueError('human/teacher target masked as illegal')
    return encoded,mask,truth


def train_repair(cache,checkpoint,*,epochs=3,batch_size=32,device='auto',seed=617,
                 limit_examples=None,resume=False,init_checkpoint=None):
    from .train import device_for
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    meta=json.loads(Path(str(cache)+'.meta.json').read_text())
    if meta.get('kind')!='repair-corpus-v1' or not meta.get('split_digest'):
        raise ValueError('repair training requires an experiment-isolated cache')
    from .experiment import audit_manifest
    experiment=Path(meta['experiment'])
    split_manifest=json.loads((experiment/'manifest.json').read_text())
    if not audit_manifest(experiment)['passed'] or split_manifest['split_digest']!=meta['split_digest']:
        raise ValueError('repair experiment audit/signature failed')
    db=load_items();geo=Geometry(db,runtime_data());index=meta['item_to_idx'];dev=device_for(device)
    torch.set_num_threads(4);torch.manual_seed(seed);rng=random.Random(seed)
    # Deterministic reservoir, rather than the first shard/first player prefix.
    records={'train':[],'validation':[]};seen=collections_counter()
    source_hash=__import__('hashlib').sha256()
    with Path(cache).open('rb') as f:
        for line in f:
            source_hash.update(line);row=json.loads(line)
            if row.get('split_digest')!=meta['split_digest'] or 'entries' not in row:
                raise ValueError('cache split/instance metadata missing')
            split=row['split']
            if split not in records:raise ValueError('test/development sample in training cache')
            if split_manifest['run_roles'].get(row['run'])!=split:
                raise ValueError('cache run is outside its locked training/validation role')
            seen[split]+=1;cap=limit_examples if split=='train' else min(limit_examples or 2048,2048)
            rows=records[split]
            if cap is None or len(rows)<cap:rows.append(row)
            else:
                j=rng.randrange(seen[split])
                if j<cap:rows[j]=row
    if not all(records.values()):raise ValueError('empty train or validation cache')
    model=RepairPolicy(len(index)).to(dev);optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    best=float('inf');best_model=None;start=0;history=[];cache_digest=source_hash.hexdigest()
    if init_checkpoint:
        if resume:raise ValueError('choose resume or initialization, not both')
        s=torch.load(init_checkpoint,map_location=dev,weights_only=False)
        if s.get('kind')!=KIND or s.get('split_digest')!=meta['split_digest'] or s['item_to_idx']!=index:
            raise ValueError('initial repair checkpoint source mismatch')
        model.load_state_dict(s['model'])
    if resume:
        s=torch.load(checkpoint,map_location=dev,weights_only=False)
        if s['kind']!=KIND or s['split_digest']!=meta['split_digest'] or s['cache_digest']!=cache_digest:
            raise ValueError('repair resume source mismatch')
        if s['item_to_idx']!=index or s.get('seed',seed)!=seed:
            raise ValueError('repair resume index/seed mismatch')
        if s.get('limit_examples')!=limit_examples:raise ValueError('repair resume sampling mismatch')
        model.load_state_dict(s['last_model']);optimizer.load_state_dict(s['optimizer'])
        rng.setstate(s['rng_state']);torch.set_rng_state(s['torch_state'].cpu())
        if dev.type=='mps' and s.get('mps_state') is not None:torch.mps.set_rng_state(s['mps_state'].cpu())
        start=s['epoch'];best=s['best_validation'];best_model=s['model'];history=s['history']
    def batches(split,training,epoch):
        order=list(range(len(records[split])));local=random.Random(seed+epoch if training else seed+900001)
        if training:local.shuffle(order)
        for begin in range(0,len(order),batch_size):
            examples=[recovery_example(records[split][i],geo,index,local) for i in order[begin:begin+batch_size]]
            examples=[e for e in examples if e is not None]
            if not examples:continue
            n=max(e[1].shape[0] for e in examples)
            masks=np.zeros((len(examples),n,253),bool);truth=np.zeros_like(masks)
            for i,(_,m,t) in enumerate(examples):masks[i,:len(m)]=m;truth[i,:len(t)]=t
            yield collate([e[0] for e in examples],dev),torch.tensor(masks,device=dev),torch.tensor(truth,device=dev)
    for epoch in range(start,start+epochs):
        metrics={}
        for split in ('train','validation'):
            training=split=='train';model.train(training);total=count=0
            with torch.set_grad_enabled(training):
                for batch,mask,truth in batches(split,training,epoch):
                    logits=model(*batch).flatten(1).masked_fill(~mask.flatten(1),-1e9)
                    # Set likelihood handles arbitrary valid placement order and
                    # all interchangeable instances without contradictory labels.
                    loss=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~truth.flatten(1),-1e9),1)).mean()
                    if training:
                        optimizer.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                    total+=float(loss.detach())*len(logits);count+=len(logits)
            metrics[split]=total/max(1,count)
        if metrics['validation']<best:
            best=metrics['validation'];best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append({'epoch':epoch+1,**metrics});path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        torch.save({'kind':KIND,'model':best_model,'last_model':model.state_dict(),
                    'optimizer':optimizer.state_dict(),'epoch':epoch+1,'item_to_idx':index,
                    'split_digest':meta['split_digest'],'cache_digest':cache_digest,
                    'seed':seed,'batch_size':batch_size,
                    'limit_examples':limit_examples,'best_validation':best,'history':history,
                    'rng_state':rng.getstate(),'torch_state':torch.get_rng_state(),
                    'mps_state':torch.mps.get_rng_state() if dev.type=='mps' else None,
                    'training_counts':{k:len(v) for k,v in records.items()}},tmp);tmp.replace(path)
        print(json.dumps({'phase':'repair_train',**history[-1]}),flush=True)
    return history


def collections_counter():
    from collections import Counter
    return Counter()
