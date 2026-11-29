"""Buying episode metrics; selection is R18 alive, never a shaped reward."""
import json,collections
import numpy as np
from backpack_v2.semantics import get_catalog

def action_audit(row):
    repeats=inverse=forced=econ=switch=hard=legacy=0
    for turn in row['turns']:
        shops=set();fusions=set();previous=None;state=();before_previous=None
        for line in turn['actions']:
            action=line['action'];kind=action['type'];target=line['target']
            if kind=='lock':
                key=json.dumps(target['object']);repeats+=key in shops;shops.add(key)
                if previous and previous['type']=='lock' and action['slot']==previous['slot'] and action['locked']!=previous['locked']:inverse+=1
            elif kind=='active_fusions':
                key=(line['ledger']['inventory_epoch'],json.dumps(target['group']));repeats+=key in fusions;fusions.add(key)
                new=tuple(sorted((g['center_uid'],tuple(sorted(g['ingredient_uids']))) for g in action['active_fusions']))
                if previous and previous['type']==kind and new==before_previous:inverse+=1
                before_previous=state;state=new
            previous=action
        budget=turn['budget'];forced+=budget['forced_by_budget'];econ+=budget['economic_cap'];switch+=budget['switch_cap'];hard+=budget['hard_cap'];legacy+=budget['total']>=12
    return dict(repeated_switches=int(repeats),immediate_inverse_pairs=inverse,budget_forced_ends=forced,economic_cap_rounds=econ,
                switch_cap_rounds=switch,hard_cap_rounds=hard,total_actions_ge_12_rounds=legacy)

def _base_metrics(rows):
    cores=collections.Counter(r['core'] for r in rows);families=collections.Counter(r['core_family'] for r in rows);n=len(rows);audits=[action_audit(r) for r in rows]
    return dict(n=n,mean_wins=float(np.mean([r['wins'] for r in rows])),mean_rounds=float(np.mean([r['rounds'] for r in rows])),max_round=max(r['rounds'] for r in rows),
      clear10=sum(r['wins']>=10 for r in rows),r12=sum(r['rounds']>=12 for r in rows),r16=sum(r['rounds']>=16 for r in rows),
      fusion_two=sum(r['fusion_two'] for r in rows),fusion_three_plus=sum(r['fusion_three_plus'] for r in rows),mean_wall_s=float(np.mean([r['wall_s'] for r in rows])),
      max_wall_s=max(r['wall_s'] for r in rows),forward_mean_ms=float(np.mean([r['forward_mean_ms'] for r in rows])),core_diversity=sum(not k.startswith('__') for k in cores),
      cores=dict(cores),core_families=dict(families),mean_decisions=float(np.mean([r['decisions'] for r in rows])),entropy=float(np.mean([r['entropy_mean'] for r in rows])),
      actions=dict(sum((collections.Counter(r['actions']) for r in rows),collections.Counter())),errors=sum(bool(r['error']) for r in rows),
      action_audit={k:sum(a[k] for a in audits) for k in audits[0]})


def metrics(rows):
    result=_base_metrics(rows);cat=get_catalog();late=[];early=[];parked=[];parked10=[];sales=[];locks=[];survivors=0
    for row in rows:
        survived=row['rounds']==18 and row['hearts']>0
        if 'r18_survived' in row:assert row['r18_survived']==survived
        survivors+=survived;ns=nl=0
        for turn in row['turns']:
            rnd=turn['round'];count=sum(cat.spec_of(e['id']).is_bag for e in turn['board'].get('storage',[]));parked.append(count)
            if rnd>=10:
                parked10.append(count)
                ns+=sum(a['action']['type']=='sell' for a in turn['actions'])
                nl+=sum(a['action']['type']=='lock' and a['action']['locked'] for a in turn['actions'])
            if rnd>=14:late.append(turn['combat']['won'])
            if rnd<=12:early.append(turn['combat']['won'])
        sales.append(ns);locks.append(nl)
    result.update(r18_survived=int(survivors),r18_survival_rate=survivors/len(rows),late_battles=len(late),late_wins=sum(late),
       late_win_rate=float(np.mean(late)) if late else None,early_battles=len(early),early_wins=sum(early),early_win_rate=float(np.mean(early)) if early else None,mean_parked_bags=float(np.mean(parked)),mean_parked_bags_r10=float(np.mean(parked10)) if parked10 else None,
       mean_late_sales=float(np.mean(sales)),mean_late_locks=float(np.mean(locks)))
    return result

def promotion_status(rows):
    result=metrics(rows)
    return dict(n=result['n'],r18_alive=result['r18_survived'],required_alive=13,required_games=24,
                passed=result['n']==24 and result['r18_survived']>=13,automatic_promotion=False)
