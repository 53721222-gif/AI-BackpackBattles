"""Paired 1.1.9b bag oracle probe and R17 Winged Boots/socket factorial."""
from copy import deepcopy
import re
from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast, strip_for_entry
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_experiment import checked_read, panel
from backpack_v2.late_oracle import _board, native_events, oracle_games
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.reward_policy import mask
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog


def bags():
    games = []
    opponent = _board([('Leather Armor',0,0)])
    folder = OUT/'bag-oracle'
    for bag in ('Stamina Sack','Fanny Pack'):
        for inside in (False,True):
            x = _board([])
            x['items'] = [{'id':bag,'at':[0,0],'r':0,'gems':[]},
                          {'id':'Leather Bag','at':[0,2],'r':0,'gems':[]},
                          {'id':'Wooden Sword','at':[0,0 if inside else 2],
                           'r':90 if bag=='Fanny Pack' else 0,'gems':[]}]
            if not is_valid_layout_fast(x['items']):
                raise ValueError('invalid test fixture')
            games.append((bag.split()[0]+str(inside),x,opponent,2941))
    _,truth = oracle_games(games,folder,probe_bags=True)
    rows = {}
    for name,x,opp,s in games:
        line = re.findall(r'BAG_PROBE ([\d.]+) ([\d.]+)',(folder/(name+'.log')).read_text())
        if not line:
            raise RuntimeError(f'missing bag probe: {name}')
        result,events = native_events(x,opp,s,below_master=True,live=True)
        native = [t for typ,key,owner,t in events if typ==0 and key=='Wooden Sword' and owner==1]
        original = [e['timestamp'] for e in truth[name]['events'] if e['type']==0 and
                    isinstance(e['origin'],dict) and e['origin'].get('identifier')=='Wooden Sword'
                    and e['origin'].get('owner_type')==1]
        rows[name] = {'stamina':float(line[-1][0]),'cooldown':float(line[-1][1]),
                      'oracle_first_attack':original[:1],'native_first_attack':native[:1]}
    passed = (rows['StaminaTrue']['stamina']==rows['StaminaFalse']['stamina']==6
              and rows['StaminaTrue']['cooldown']==rows['StaminaFalse']['cooldown']
              and abs(rows['FannyTrue']['cooldown']*1.10-rows['FannyFalse']['cooldown']) < 1e-4
              and all(v['native_first_attack'] and v['oracle_first_attack']
                      and abs(v['native_first_attack'][0]-v['oracle_first_attack'][0])<0.017 for v in rows.values()))
    atomic_json(folder/'report.json',{'passed':bool(passed),'cases':rows})
    if not passed:
        raise ValueError(str(rows))


def boots():
    cat = get_catalog()
    source = BASE/'teacher/states/e6fd1979'
    base = read(source/'v3.json')['board']
    teacher = read(source/'joint300.json')['board']
    schedule = panel(base,checked_read(FROZEN,'confirmation-development.json'),'confirmation',128,19843)
    results = {}
    for label,start in [('v3',base),('deep',teacher)]:
        off = deepcopy(start)
        boot = next(e for e in off['storage']+off['items'] if e['id']=='Winged Boots')
        for place in ('items','storage'):
            if boot in off[place]:
                off[place].remove(boot)
        if label=='v3':
            bag_mask = 0
            others = []
            for e in off['items']:
                if cat.spec_of(e['id']).is_bag:
                    bag_mask |= mask(e,cat)
                else:
                    others.append(e)
            options = []
            for p in get_placement_table().get(cat.spec_of(boot['id']).idx):
                if p.occ_mask & ~bag_mask:
                    continue
                blockers = [e for e in others if mask(e,cat)&p.occ_mask]
                if any(cat.spec_of(e['id']).mandatory_static for e in blockers):
                    continue
                options.append((len(blockers),p,blockers))
            _,p,blockers = min(options,key=lambda opt:(any(e["id"] in ("Hammer","Corrupted Armor") for e in opt[2]),opt[0]))
            placed = {**boot,'at':[p.r,p.c],'r':p.rot_deg}
        else:
            placed,blockers = boot,[]
        for use_boot, use_gem in ((False,False),(False,True),(True,False),(True,True)):
            board = deepcopy(off)
            if use_boot:
                for e in blockers:
                    board['items'].remove(e)
                    board['storage'].append(strip_for_entry(e,keep_placement=False))
                idx = next((i for i,e in enumerate(start['items']) if e['id']=='Winged Boots'),len(board['items']))
                board['items'].insert(idx,placed)
            else:
                board['storage'].append(strip_for_entry(boot,keep_placement=False))
            for item in board['items']+board['storage']:
                if item['id']=='Hammer':
                    item['gems'] = [None if use_gem else 'Chipped Emerald','Burning Coal']
                elif item['id']=='Corrupted Armor':
                    item['gems'] = [None,'Chipped Emerald',None] if use_gem else []
            check_gem_inventory(board,start)
            if not is_valid_layout_fast(board['items'],board['storage']):
                raise ValueError('illegal factorial board')
            rows = []
            for opponent,seed in schedule:
                res,events = native_events(board,opponent,seed,below_master=board['rating']<400,live=True)
                if res.formal_ev_capped or res.timed_out:
                    raise RuntimeError('incomplete factorial fight')
                first = next((t for _,key,owner,t in events if key=='Winged Boots' and owner==1),None)
                rows.append({'win':res.player_wins,'first_boot_event':first,'seed':seed,'opponent':opponent['name']})
            baseline = results.get(f'{label}-0-0',{}).get('fights',rows)
            results[f'{label}-{int(use_boot)}-{int(use_gem)}'] = {
                'fights':rows,'win_rate':sum(r['win'] for r in rows)/len(rows),
                'displaced':[e['id'] for e in blockers] if use_boot else [],
                'flips_after_boot':sum(r['first_boot_event'] is not None and r['win']!=b['win']
                                       for r,b in zip(rows,baseline))}
    atomic_json(OUT/'boots-factorial.json',results)


if __name__=='__main__':
    bags()
    boots()
