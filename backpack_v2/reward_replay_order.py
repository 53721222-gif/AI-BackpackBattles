"""Hold geometry fixed and change replay instance enumeration on inner-screen layouts."""
from statistics import mean

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.provenance import atomic_json, digest, unpositioned
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import FROZEN, OUT
from backpack_v2.reward_train import read


def reordered(board, salt):
    def order(entry):
        item = unpositioned(entry)
        return digest([salt,item]), tuple(entry['at']), entry.get('r',0)
    return {**board,'items':sorted(board['items'],key=order)}


def run():
    pools = checked_read(FROZEN,'confirmation-train.json')
    rows = []
    for state in read(OUT/'screen.json'):
        if state['round']<13:
            continue
        name = state['name'].replace(':','_')
        ref = read(OUT/'evaluation/screen'/name/'A/result.json')
        output = OUT/'replay-order'/name
        path = output/'row.json'
        if path.exists():
            rows.append(read(path))
            continue
        plan = panel(state,pools,'confirmation',128,seeded('direct-confirm',state['name']))
        candidates = {'human':state,'v3':ref['board']}
        for tag,board in list(candidates.items()):
            for salt in (17,29,43):
                candidates[f'{tag}-{salt}'] = reordered(board,salt)
        scores = confirm(list(candidates.values()),plan,threads=1,live=True,untrusted=[],output=output)
        outcomes = {tag:s['outcomes'] for tag,s in zip(candidates,scores,strict=True)}
        if scores[0]['schedule_digest']!=ref['schedule'] or outcomes['v3']!=ref['online']:
            raise RuntimeError('control does not reproduce the original confirmation')
        row = {'group':state['group'],'round':state['round'],'schedule':ref['schedule'],'outcomes':outcomes}
        atomic_json(path,row)
        rows.append(row)
    reports = {}
    for minimum in (13,16):
        observations = []
        for row in rows:
            if row['round']<minimum:
                continue
            values = {k:mean(v) for k,v in row['outcomes'].items()}
            raw = values['human']-values['v3']
            changed = {tag:mean(values[f'{tag}-{s}'] for s in (17,29,43)) for tag in ('human','v3')}
            normalized = changed['human']-changed['v3']
            observations.append({'group':row['group'],'original_gap':raw,'reordered_gap':normalized,
                'change_in_gap':normalized-raw,'human_change':changed['human']-values['human'],
                'v3_change':changed['v3']-values['v3']})
        reports[f'R{minimum}-18'] = {key:boot_delta([{'group':r['group'],'delta':r[key]} for r in observations])
                                    for key in observations[0] if key!='group'}
    atomic_json(OUT/'replay-order/report.json',reports)


if __name__=='__main__':
    run()
