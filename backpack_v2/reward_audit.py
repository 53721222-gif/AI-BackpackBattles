"""Explain direct-reward proposal quality using completed training and inner-screen logs."""
from collections import Counter
from statistics import mean

import torch

from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import item_aff_masks
from backpack_v2.late_oracle import _board
from backpack_v2.reward_data import OUT
from backpack_v2.reward_eval import policy
from backpack_v2.reward_policy import Action, mask, mine
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog


def template(parts, empty):
    return tuple(tuple(p) for p in parts), tuple(sorted(tuple(cell) for cell in empty))


def family(pattern):
    parts, empty = pattern
    return parts[0][0], tuple(sorted(p[0] for p in parts[1:])), bool(empty)


def train_outcomes(folder):
    visits = [[], []]
    for path in sorted(folder.glob('steps/*.json')):
        row = read(path)
        if row['round'] < 16:
            continue
        rates = [mean(x) for x in row['outcomes']]
        baseline, proposals = rates[0], rates[1:]
        visits[row['step'] // 320].append({
            'v3': baseline, 'sampled': mean(proposals),
            'fraction_above_v3': mean(x > baseline for x in proposals),
            'best_of_eight_minus_v3_same_32': max(proposals) - baseline,
        })
    return [{k: mean(row[k] for row in visit) for k in visit[0]} for visit in visits]


def spear_example():
    cat = get_catalog()
    net = policy('human-43')
    rows = []
    for herbs in [(1,2),(1,3)]:
        b = _board([('Healing Herbs',*herbs),('Holy Spear',2,2)])
        spear = b['items'][-1]
        free = sum(mask(bag,cat) for bag in b['items'][:-2]) & ~mask(b['items'][-2],cat)
        star = item_aff_masks(cat.spec_of('Holy Spear'),2,2,0)[0]
        inventory = [{'id':'Holy Spear','gems':[]}]
        actions = [Action('place',[0],[spear],occupied=mask(spear,cat)),Action('store',[0],inventory)]
        with torch.no_grad():
            scores = net(actions,inventory,16,free.bit_count()) + torch.tensor([a.prior() for a in actions])
        rows.append({'herb_at':herbs,'spear_at':spear['at'],'effective_empty_stars':(star&free).bit_count(),
                     'log_odds_place_vs_store':(scores[0]-scores[1]).item()})
    return rows


def audit():
    bank = {template(parts, empty) for parts, empty, count in read(OUT/'patterns.json')}
    families = {family(key) for key in bank}
    counts = {n: Counter() for n in (2, 3, 4)}
    origins = Counter()
    missing_geometry = Counter()
    missing_family = Counter()
    for state in read(OUT/'screen.json'):
        if state['round'] < 13:
            continue
        folder = OUT/'evaluation/screen'/state['name'].replace(':', '_')
        result = read(folder/'human-43/result.json')
        origins[result['origin']] += 1
        layouts = {name: {template(parts, empty) for parts, empty, _ in mine([board])}
                   for name, board in [('human', state), ('D', result['board']),
                                       ('v3', read(folder/'A/result.json')['board'])]}
        for key in layouts['human']:
            bucket = counts[len(key[0])]
            bucket.update({'human_templates': 1, 'family_in_library': family(key) in families,
                           'exact_in_library': key in bank, 'exact_in_v3': key in layouts['v3'],
                           'exact_in_D': key in layouts['D']})
            if key not in bank:
                if family(key) in families:
                    missing_geometry[family(key)] += 1
                else:
                    missing_family[family(key)] += 1
    def common(counter):
        return [{'anchor': k[0], 'neighbors': k[1], 'reserve_empty': k[2], 'count': n}
                for k, n in sorted(counter.items(), key=lambda v: (-v[1], v[0]))[:12]]
    atomic_json(OUT/'proposal-audit.json', {
        'R16-18_training_by_seed_and_visit': {seed: train_outcomes(OUT/f'human-{seed}')
                                               for seed in (17, 29, 43)},
        'R13-18_inner_screen_template_counts': counts,
        'frequent_missing_geometry': common(missing_geometry),
        'frequent_missing_item_combinations': common(missing_family),
        'controlled_spear_placement': spear_example(),
        'inner_online_final_origin': origins,
        'definition': 'One unique mined template per human board. Exact includes relative offsets, '
                      'orientation and reserved cells. Equivalent rotations can count as different templates. '
                      'Family ignores coordinates and orientation. Coverage is descriptive, not a win-rate reward.',
    })


if __name__ == '__main__':
    audit()
