"""Bag-first autoregressive recovery with run-balanced expert sampling."""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .board import is_bag
from .lns import Geometry
from .provenance import fingerprints
from .repair_policy import RepairPolicy, encode, collate
from .snapshots import CLASS_NAMES
from .round5_data import rank_band, audit_extension

LEGACY_KIND = 'autoregressive-joint-repair-v2'
KIND = 'autoregressive-joint-prefix-v4'
RANK_WEIGHTS = {'diamond':1., 'master':2., 'grandmaster':4., 'grandma':8.}


def recovery_example(record, geo, index, rng, mode=None, network_variant='anchor'):
    entries=copy.deepcopy(record['entries'])
    target_storage=set(record.get('target_storage',[]))
    targets=[{**e,'at':t[:2],'r':t[2]*90} for e,t in zip(entries,record['targets'])]
    bags=[i for i,e in enumerate(entries) if is_bag(geo.db,e['id'])]
    ordinary=[i for i in range(len(entries)) if i not in bags]
    if not bags:raise ValueError('joint recovery needs bag support')
    mode='prefix' if 'prefix_active' in record else mode or rng.choices(['empty','bags','local'],weights=[.25,.25,.50])[0]
    if mode=='prefix':
        active={int(i):copy.deepcopy(e) for i,e in record['prefix_active'].items()}
        stored={int(i):entries[int(i)] for i in record.get('prefix_stored',[])}
        if set(active)&set(stored):raise ValueError('prefix overlap')
        for i,e in active.items():
            if e!=targets[i]:raise ValueError('teacher target changes a locked prefix instance')
        if not set(stored)<=target_storage:raise ValueError('teacher moved a locked storage instance')
        remove=set(range(len(entries)))-set(active)-set(stored)
        if not remove:return None
    elif mode=='empty':remove=set(range(len(entries)))
    elif mode=='bags':
        remove=set(rng.sample(bags,rng.randint(1,len(bags))));affected=0
        for i in remove:affected|=geo.position(targets[i]).mask
        remove.update(i for i in ordinary if i not in target_storage and geo.position(targets[i]).mask&affected)
    elif mode=='local':
        if not ordinary:return None
        if len(ordinary)>=3 and rng.random()<.5:
            ordered=list(ordinary)
            rng.shuffle(ordered)
            ordered.sort(key=lambda i:(entries[i]['id'] not in geo.required,
                                       -geo.positions(entries[i]['id'])[0].mask.bit_count(),
                                       -geo.importance(entries[i])))
            k=rng.randint(0,len(ordered)-1)
            remove=set(ordered[k:])
        else:
            remove=set(rng.sample(ordinary,rng.randint(1,len(ordinary))))
    else:raise ValueError('unknown recovery mode')
    if mode!='prefix':
        active={i:t for i,t in enumerate(targets) if i not in remove and i not in target_storage}
        stored={i:entries[i] for i in target_storage if i not in remove}
    context=record.get('context') or {}
    encoder=encode
    if network_variant=='action':from .action_policy import encode as encoder
    elif network_variant!='anchor':raise ValueError('unknown policy network variant')
    encoded=encoder(entries,active,stored,geo,index,context.get('character',CLASS_NAMES[record['class']-1]),record['round'])
    support=filled=0
    for i,e in active.items():
        if i in bags:support|=geo.position(e).mask
        else:filled|=geo.position(e).mask
    remaining_bags=set(bags)&remove
    phase=remaining_bags or remove
    mask=np.zeros((len(entries),253),bool);truth=np.zeros_like(mask)
    for i in phase:
        bag=i in bags
        for p in geo.positions(entries[i]['id']):
            legal=not p.mask&support if bag else not (p.mask&~support or p.mask&filled)
            if legal:mask[i,(p.row*9+p.col)*4+p.rotation//90]=True
        if not bag and entries[i]['id'] not in geo.required:mask[i,252]=True
        for j in phase:
            if entries[i]!=entries[j]:continue
            if j in target_storage:truth[i,252]=True
            else:
                r,c=targets[j]['at'];truth[i,(r*9+c)*4+targets[j]['r']//90]=True
    truth &= mask
    if not truth.any():raise ValueError('joint target is masked as illegal')
    return encoded,mask,truth


class RunSampler:
    """Draw a class, a run, then a round; never favor long survival runs."""
    def __init__(self, records, ranked=False, teacher_fraction=.25):
        self.records=records;self.ranked=ranked;self.teacher_fraction=teacher_fraction
        self.buckets=collections.defaultdict(lambda:collections.defaultdict(list))
        for i,r in enumerate(records):self.buckets[r.get('source','human'),r['class']][r['run']].append(i)
        self.human=sorted(c for source,c in self.buckets if source=='human')
        self.teacher=sorted(c for source,c in self.buckets if source=='teacher')
        self.runs={k:sorted(v) for k,v in self.buckets.items()}
        self.weights={}
        for k,runs in self.runs.items():
            self.weights[k]=[RANK_WEIGHTS[rank_band(float(records[self.buckets[k][run][0]].get('rating',300)))]
                             if ranked and k[0]=='human' else 1. for run in runs]

    def draw(self,rng,n):
        answer=[]
        for _ in range(n):
            source='teacher' if self.teacher and rng.random()<self.teacher_fraction else 'human'
            classes=self.teacher if source=='teacher' else self.human
            c=rng.choice(classes);key=(source,c)
            run=rng.choices(self.runs[key],weights=self.weights[key],k=1)[0]
            answer.append(rng.choice(self.buckets[key][run]))
        return answer


def train_joint(cache, checkpoint, *, epochs=3,batch_size=32,device='auto',seed=701,
                examples_per_epoch=24000,ranked=True,teacher_fraction=.25,
                init_checkpoint=None,resume=False,max_seconds=None,network_variant='anchor',manual_prior=.22,
                allow_voluntary_storage=False):
    from .train import device_for
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from .repair_policy import KIND as OLD_KIND
    from .action_policy import KIND as ACTION_KIND,FEATURE_VERSION,ActionPolicy,collate as action_collate
    if network_variant not in ('anchor','action') or manual_prior<0:raise ValueError('invalid network/prior ablation')
    checkpoint_kind=ACTION_KIND if network_variant=='action' else KIND
    collator=action_collate if network_variant=='action' else collate
    meta=json.loads(Path(str(cache)+'.meta.json').read_text())
    experiment=Path(meta['experiment'])
    if meta.get('kind') == 'repair-corpus-joint-clean':
        from .joint_data import read_manifest, read_member
        if init_checkpoint:
            raise ValueError('clean baseline must train from scratch')
        m=read_manifest(experiment)
        m['run_roles']={row['run']:split
                        for role,split in [('train','train'),('development','validation')]
                        for row in read_member(experiment,m,'references',role)}
        m['canonical_runs']={}
        audit={'passed':True}
    elif meta.get('kind') == 'repair-corpus-v2':
        audit=audit_extension(experiment)
        m=json.loads((experiment/'manifest.json').read_text())
    else:
        raise ValueError('unrecognized joint policy training corpus')
    if not audit['passed'] or m['split_digest']!=meta['split_digest']:raise ValueError('joint split audit failed')
    if not 0<=teacher_fraction<=1 or examples_per_epoch<1:raise ValueError('invalid sampling budget')
    records={'train':[],'validation':[]};h=hashlib.sha256()
    with Path(cache).open('rb') as f:
        for line in f:
            h.update(line);r=json.loads(line);split=r['split']
            if (split not in records or m['run_roles'].get(r['run'])!=split or r.get('split_digest')!=m['split_digest']
                or m['canonical_runs'].get(r['run'],r['run'])!=r['run']):
                raise ValueError('joint cache role, content or signature contamination')
            records[split].append(r)
    if not all(records.values()):raise ValueError('empty joint cache split')
    torch.set_num_threads(4);torch.manual_seed(seed);dev=device_for(device)
    db=load_items();geo=Geometry(db,runtime_data());index=meta['item_to_idx']
    model=(ActionPolicy if network_variant=='action' else RepairPolicy)(len(index)).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    cache_digest=h.hexdigest();history=[];best=float('inf');best_model=None;start_epoch=0
    if meta.get('teacher_kind')=='student-prefix-repair-v1':
        for row in records['train']:
            if row.get('source')=='teacher' and ('prefix_active' not in row or
                  row.get('teacher_kind')!=meta['teacher_kind']):
                raise ValueError('prefix cache contains an incompatible teacher task')
    sampling={'ranked':ranked,'rank_weights':RANK_WEIGHTS if ranked else None,
              'teacher_fraction':teacher_fraction,'examples_per_epoch':examples_per_epoch,'seed':seed,
              'batch_size':batch_size,'recovery_weights':[.25,.25,.5],
              'network_variant':network_variant,'manual_prior':manual_prior,
              'allow_voluntary_storage':allow_voluntary_storage}
    migration=None
    if init_checkpoint:
        if resume:raise ValueError('choose initialization or resume')
        s=torch.load(init_checkpoint,map_location=dev,weights_only=False)
        if s.get('kind') not in (OLD_KIND,KIND,LEGACY_KIND,'autoregressive-joint-repair-v3',ACTION_KIND) or s['item_to_idx']!=index:raise ValueError('joint initialization kind/index mismatch')
        allowed={m['split_digest'],m.get('parent_split_digest')}
        if s.get('split_digest') not in allowed:raise ValueError('joint initialization has no audited split ancestry')
        # A parent may only initialize the child after the extension audit proves
        # all its train/validation runs retained their roles. No digest retagging.
        migration={'source':str(init_checkpoint),'source_sha256':hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest(),
                   'source_kind':s['kind'],'source_split':s['split_digest'],'extension_audit':audit}
        cur_sd=model.state_dict();src_sd=s['model']
        for k,v in src_sd.items():
            if k in cur_sd:
                if cur_sd[k].shape==v.shape:
                    cur_sd[k]=v.to(dev)
                elif cur_sd[k].ndim==2 and cur_sd[k].shape[0]==v.shape[0] and cur_sd[k].shape[1]>v.shape[1]:
                    cur_sd[k][:,:v.shape[1]]=v.to(dev)
                elif cur_sd[k].ndim==4 and cur_sd[k].shape[0]==v.shape[0] and cur_sd[k].shape[1]>v.shape[1]:
                    cur_sd[k][:,:v.shape[1],:,:]=v.to(dev)
        model.load_state_dict(cur_sd)
    if resume:
        s=torch.load(checkpoint,map_location=dev,weights_only=False)
        if (s.get('kind')!=checkpoint_kind or s.get('split_digest')!=m['split_digest'] or s.get('cache_digest')!=cache_digest
            or s.get('fingerprints')!=fingerprints()
            or s.get('sampling')!=sampling):raise ValueError('joint resume configuration/source mismatch')
        model.load_state_dict(s['last_model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['torch_state'].cpu())
        if dev.type=='mps' and s.get('mps_state') is not None:torch.mps.set_rng_state(s['mps_state'].cpu())
        history=s['history'];start_epoch=s['epoch'];best=s['best_validation'];best_model=s['model'];migration=s.get('migration')
    train_sampler=RunSampler(records['train'],ranked,teacher_fraction)
    val_sampler=RunSampler([r for r in records['validation'] if r.get('source','human')=='human'],False,0)
    val_records=val_sampler.records
    start=time.monotonic()
    for epoch in range(start_epoch,start_epoch+epochs):
        metrics={};draw_counts=collections.Counter()
        for split in ('train','validation'):
            training=split=='train';model.train(training);total=count=0
            rng=random.Random(seed+epoch if training else seed+900001)
            sampler=train_sampler if training else val_sampler
            chosen=sampler.draw(rng,examples_per_epoch if training else min(2048,examples_per_epoch))
            rows=records['train'] if training else val_records
            with torch.set_grad_enabled(training):
                for begin in range(0,len(chosen),batch_size):
                    batch_rows=[rows[i] for i in chosen[begin:begin+batch_size]]
                    examples=[recovery_example(r,geo,index,rng,network_variant=network_variant) for r in batch_rows]
                    valid=[(r,e) for r,e in zip(batch_rows,examples) if e is not None]
                    if not valid:continue
                    n=max(e[1].shape[0] for _,e in valid)
                    masks=np.zeros((len(valid),n,253),bool);truth=np.zeros_like(masks)
                    for i,(r,(_,ma,tr)) in enumerate(valid):
                        masks[i,:len(ma)]=ma;truth[i,:len(tr)]=tr
                        if training:draw_counts[r.get('source','human')+'/'+rank_band(float(r.get('rating',300)))]+=1
                    batch=collator([e[0] for _,e in valid],dev)
                    logits=model(*batch).flatten(1).masked_fill(~torch.tensor(masks,device=dev).flatten(1),-1e9)
                    target=torch.tensor(truth,device=dev).flatten(1)
                    loss=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~target,-1e9),1)).mean()
                    if not torch.isfinite(loss):raise ValueError('nonfinite joint training loss')
                    if training:
                        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                    total+=float(loss.detach())*len(valid);count+=len(valid)
            metrics[split]=total/max(1,count)
        if metrics['validation']<best:
            best=metrics['validation'];best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append({'epoch':epoch+1,**metrics,'sample_counts':dict(draw_counts),'seconds':time.monotonic()-start})
        path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
        torch.save({'kind':checkpoint_kind,'model':best_model,'last_model':model.state_dict(),'optimizer':opt.state_dict(),
            'epoch':epoch+1,'best_validation':best,'history':history,'sampling':sampling,
            'split_digest':m['split_digest'],'cache_digest':cache_digest,'item_to_idx':index,
            'torch_state':torch.get_rng_state(),'mps_state':torch.mps.get_rng_state() if dev.type=='mps' else None,
            'fingerprints':fingerprints(),'migration':migration,
            'feature_version':FEATURE_VERSION if network_variant=='action' else 'board16-node32-prefix-v1',
            'manual_prior':manual_prior,'network_variant':network_variant,
            'allow_voluntary_storage':allow_voluntary_storage,
            'training_counts':{k:len(v) for k,v in records.items()}},tmp);tmp.replace(path)
        print(json.dumps({'phase':'joint_train','ranked':ranked,**history[-1]}),flush=True)
        if max_seconds and time.monotonic()-start>=max_seconds:break
    return history
