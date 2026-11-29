"""Whole-game separated historical opponents, with frozen past-AI epochs."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import random

from backpack_v2.purchase_policy import fingerprint


def seed_for(*parts):
    return int(hashlib.sha256('\x1f'.join(map(str,parts)).encode()).hexdigest()[:16],16)&0x7fffffff


def game_group(board):
    group=board.get('group') or board.get('run')
    if not group:raise ValueError('Historical board has no whole-game identity')
    return str(group)


@dataclass(frozen=True)
class Opponent:
    identifier: str
    group: str
    round: int
    source: str
    board: dict


@dataclass(frozen=True)
class Scenario:
    seed: int
    actual: tuple
    search: tuple

    def to_record(self):
        return dict(seed=self.seed,actual=[o.identifier for o in self.actual],
            search=[[o.identifier for o in panel] for panel in self.search])


class OpponentRepository:
    def __init__(self,boards,*,salt='stage3.2-whole-game-v1'):
        self.human={role:defaultdict(list) for role in ('search','fitness','confirmation')}
        self.groups={role:set() for role in self.human};self.past=defaultdict(list);self.seen=set()
        self.excluded_confirmation_groups=set()
        for board in boards:
            if board.get('split')!='train':raise ValueError('Buying prototype must not open the sealed placement holdout')
            group=game_group(board);bucket=seed_for(salt,group)%10
            role='search' if bucket<5 else 'fitness' if bucket<8 else 'confirmation'
            ident='human:'+fingerprint(board)[:24]
            row=Opponent(ident,group,int(board['round']),'human',deepcopy(board))
            self.human[role][row.round].append(row);self.groups[role].add(group)
        for role in self.human:
            for rnd in range(1,19):
                if not self.human[role][rnd]:raise ValueError(f'Missing {role} opponents for round {rnd}')
        assert not self.groups['search']&self.groups['fitness']
        assert not self.groups['search']&self.groups['confirmation']
        assert not self.groups['fitness']&self.groups['confirmation']

    def exclude_confirmation_ids(self,identifiers):
        excluded={o.group for rows in self.human['confirmation'].values() for o in rows if o.identifier in identifiers}
        self.excluded_confirmation_groups.update(excluded)
        for rnd,rows in self.human['confirmation'].items():
            self.human['confirmation'][rnd]=[o for o in rows if o.group not in excluded]
            if not self.human['confirmation'][rnd]:raise ValueError('Pilot exclusion emptied a confirmation round')
        self.groups['confirmation']-=excluded

    def add_completed_training_run(self,run,policy_id,generation):
        if run.get('purpose')!='fitness' or not run.get('terminated') or run.get('error'):
            raise ValueError('Only completed training episodes may enter past-policy history')
        group=f'past:{generation}:{policy_id}:{run["seed"]}'
        for turn in run['turns']:
            board=deepcopy(turn['board']);ident='past:'+fingerprint(board)[:24]
            if ident in self.seen:continue
            self.seen.add(ident);board.update(group=group,run=group,name=f'{group}:r{turn["round"]}')
            self.past[turn['round']].append(Opponent(ident,group,turn['round'],'past_policy',board))

    def scenarios(self,seeds,*,purpose='fitness',history_fraction=.35,panel_size=4):
        if purpose not in ('fitness','confirmation'):raise ValueError('Unknown opponent role')
        if not 0<=history_fraction<=1:raise ValueError('Invalid historical mixture')
        # Copies freeze the opponent epoch before any candidate is evaluated.
        past={r:tuple(rows) for r,rows in self.past.items()}
        scenarios=[]
        for seed in seeds:
            actual=[];search=[]
            for rnd in range(1,19):
                rng=random.Random(seed_for('opponents',purpose,seed,rnd))
                use_past=purpose=='fitness' and past.get(rnd) and rng.random()<history_fraction
                opponent=rng.choice(past[rnd] if use_past else self.human[purpose][rnd])
                actual.append(opponent)
                candidates=list(self.human['search'][rnd])
                # The actual held-out fight never becomes a layout-search case.
                candidates += [p for p in past.get(rnd,()) if p.group!=opponent.group]
                candidates=[p for p in candidates if p.identifier!=opponent.identifier and p.group!=opponent.group]
                search.append(tuple(rng.sample(candidates,min(panel_size,len(candidates)))))
            scenarios.append(Scenario(seed,tuple(actual),tuple(search)))
        return tuple(scenarios)

    def report(self):
        return dict(group_counts={k:len(v) for k,v in self.groups.items()},
            groups={k:sorted(v) for k,v in self.groups.items()},
            boards_by_round={role:{str(r):len(rows) for r,rows in byround.items()} for role,byround in self.human.items()},
            past_boards_by_round={str(r):len(rows) for r,rows in self.past.items()},
            excluded_pilot_confirmation_groups=sorted(self.excluded_confirmation_groups),
            whole_game_disjoint=True,source_split='train only; new internal confirmation partition')

    def history_record(self):
        return dict(schema=1,purpose='opponents_only',simulation_mode='live-1.1.9b',
            rows=[dict(identifier=o.identifier,group=o.group,round=o.round,source=o.source,board=deepcopy(o.board))
                  for rnd in sorted(self.past) for o in self.past[rnd]])

    def restore_history(self,record):
        if record.get('purpose')!='opponents_only' or record.get('simulation_mode')!='live-1.1.9b':
            raise ValueError('History is not a compatible opponent-only snapshot')
        from backpack_v2.shop_solver import physical_legal
        pending=[]
        for row in record['rows']:
            if row['source']!='past_policy' or not row['group'].startswith('past:') or row['round']!=row['board']['round']:
                raise ValueError('Invalid historical-policy provenance')
            if not 1<=row['round']<=18 or not physical_legal(row['board']):raise ValueError('Invalid historical board')
            if row['identifier'] not in self.seen:pending.append(Opponent(**deepcopy(row)))
        for opponent in pending:
            self.seen.add(opponent.identifier);self.past[opponent.round].append(opponent)


def epoch_of(scenarios):return fingerprint([s.to_record() for s in scenarios])[:24]
