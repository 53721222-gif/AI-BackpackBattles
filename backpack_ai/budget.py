"""Paired, deadline-aware combat racing with an independent confirmation."""
from __future__ import annotations
import contextlib
import io
import random
import time
from .board import to_engine_lineup
from .search import wilson
from .provenance import digest
from .protocol import PROTOCOL


def battle(layout, opponent, item_db, character_db, seed, deadline=None, *, item_diagnostics=False, native_order=False):
    from simulator.gd_core_engine import GDCoreEngine
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('wall-clock budget')
    a, b, options = battle_inputs(layout, opponent, item_db, native_order=native_order)
    with contextlib.redirect_stdout(io.StringIO()):
        engine=GDCoreEngine(a,b,item_db,character_db,seed=seed,max_time=PROTOCOL['max_simulated_seconds'], **options)
        from .protocol import configure
        configure(engine)
        engine.run(wall_deadline=deadline)
    if not engine.fight_ended or engine.timed_out:
        raise RuntimeError('unfinished combat cannot be a training label')
    summary=engine.summary();player=summary['player'];opponent=summary['opponent']
    # Margin in health-bar fractions at the end of combat. Death is exactly 0 health,
    # so the sign always agrees with the winner (damage-dealt fractions do not, when
    # the two sides have different max health or poison/fatigue lands the last point).
    gain=player['hp']/max(1.0,player['max_hp'])
    loss=opponent['hp']/max(1.0,opponent['max_hp'])
    diagnostics = {'combat_time':engine.combat_time,'event_count':len(engine.log.events),
        'activations':engine.totals()['activations'],
        'out_of_stamina_count':int(engine.ctx.out_of_stamina_count),
        'margin':gain-loss,'winner_side':summary['winner'],'reason':summary['reason'],
        'player_hp':player['hp'],'opponent_hp':opponent['hp']}
    if item_diagnostics:
        by_item = {}
        for event in engine.log.events:
            if event.actor != 'player' or event.type not in ('item_activate', 'out_of_stamina'):
                continue
            key = getattr(event.origin, 'key', None)
            if key is None:
                continue
            counts = by_item.setdefault(key, {'activations': 0, 'out_of_stamina': 0})
            if event.type == 'item_activate':
                counts['activations'] += 1
                counts.setdefault('first_activation', event.t)
            else:
                counts['out_of_stamina'] += 1
        diagnostics['items'] = by_item
    return int(engine.player_wins()), diagnostics


def battle_inputs(layout, opponent, item_db, *, native_order):
    options = {}
    if native_order:
        from simulator.godot_order import sort_custom
        from .board import is_bag

        def assemble(board):
            entries = list(board['items'])
            sort_custom(entries, key=lambda item: -int(is_bag(item_db, item['id'])))
            return {**board, 'items': entries}

        layout, opponent = assemble(layout), assemble(opponent)
        rating = layout.get('rating')
        options = {
            'native_activation_order': True,
            'reseed_after_player_character': True,
            'label_rng_enabled': True,
            'below_master': rating is not None and float(rating) < 400,
        }

    def lineup(board):
        return to_engine_lineup(board, character=board['character'], round_no=board['round'],
                                class_modifiers=board.get('class_modifiers', {}))
    return lineup(layout), lineup(opponent), options


def joint_battle(layout, opponent, item_db, character_db, seed, deadline=None, *, item_diagnostics=False):
    return battle(layout, opponent, item_db, character_db, seed, deadline,
                  item_diagnostics=item_diagnostics, native_order=True)


def schedule(opponents, n, seed):
    if not opponents:raise ValueError('empty round-matched opponent pool')
    rng=random.Random(seed)
    selected=rng.choices(opponents,weights=[s.get('pool_weight',1) for s in opponents],k=n)
    return [(o,seed+i) for i,o in enumerate(selected)]


def stats(outcomes, opponent_classes=(), margins=None):
    n=len(outcomes); wins=sum(outcomes)
    groups={}
    for won,c in zip(outcomes,opponent_classes):
        row=groups.setdefault(c,[0,0]);row[0]+=won;row[1]+=1
    result={'wins':wins,'fights':n,'win_rate':wins/n if n else None,
            'confidence_95':wilson(wins,n) if n else None,'outcomes':outcomes,
            'by_class':groups}
    if margins is not None:
        clean=[m for m in margins if m is not None]
        result['margins']=list(margins)
        result['mean_margin']=(sum(clean)/len(clean)) if clean else None
    return result


def _rank_key(outcomes, margins=None):
    """Win rate first; equal evidence falls back to the upstream shortlist order.

    Margins stay attached to every fight for diagnosis, but they do not decide a
    race: a half-finished paired round is no label and a health-bar lead is not a
    win, so the caller keeps the original order as the tie-break.
    """
    n=len(outcomes)
    return sum(outcomes)/n if n else -1.0


def race(layouts, opponents, item_db, character_db, *, seed=1, deadline=None,
         stages=(8,24,64), battle_fn=battle, batch_fn=None, ranker=_rank_key):
    """Only complete shared rounds count; discarded partial work is reported.

    All contenders use the exact same opponent and seed at each round. After
    each target sample size, keep the stronger half; at the final stage choose
    one. A half-finished paired round never breaks a tie or becomes a label.
    """
    if not layouts:raise ValueError('no legal candidates')
    if not stages or any(n<1 for n in stages) or list(stages)!=sorted(set(stages)):
        raise ValueError('stages must be strictly increasing positive sample counts')
    plan=schedule(opponents,max(stages),seed)
    live=list(range(len(layouts)));outcomes=[[] for _ in layouts];margins=[[] for _ in layouts]
    layout_digests=[digest(layout) for layout in layouts]
    classes=[];combat_calls=0;discarded=0;stopped=False;completed_stage=0
    diagnostics=[]
    for target in stages:
        while len(outcomes[live[0]])<target:
            k=len(outcomes[live[0]]);opponent,battle_seed=plan[k];round_results=[]
            if batch_fn is not None:
                batch=batch_fn([(layouts[i],opponent,battle_seed,deadline) for i in live])
                combat_calls+=sum(x is not None for x in batch)
                if any(x is None for x in batch):
                    discarded+=sum(x is not None for x in batch);stopped=True;break
                round_results=[(i,*result) for i,result in zip(live,batch)]
            for i in (() if batch_fn is not None else live):
                try:
                    if deadline is not None and time.monotonic()>=deadline:raise TimeoutError()
                    won,diag=battle_fn(layouts[i],opponent,item_db,character_db,battle_seed,deadline)
                    combat_calls+=1;round_results.append((i,won,diag))
                except TimeoutError:
                    discarded+=len(round_results);stopped=True;break
            if stopped:break
            classes.append(opponent['character'])
            for i,won,diag in round_results:
                outcomes[i].append(won);diagnostics.append(diag)
                margins[i].append(diag.get('margin') if isinstance(diag,dict) else None)
        if stopped:break
        completed_stage=target
        # Win rate decides; the stable shortlist order decides exact ties so an
        # arbitrary hash never eliminates the upstream-best candidate.
        live.sort(key=lambda i:(-ranker(outcomes[i],margins[i]),i))
        live=live[:max(1,(len(live)+1)//2)] if target!=stages[-1] else live[:1]
    # After a deadline, compare only surviving contenders with equal evidence.
    winner=max(live,key=lambda i:(ranker(outcomes[i],margins[i]),-i))
    rows=[{'layout':layout,**stats(outcomes[i],classes,margins[i])} for i,layout in enumerate(layouts)]
    return layouts[winner], {'results':rows,'selected_index':winner,
        'completed_stage':completed_stage,'combat_calls':combat_calls,
        'discarded_partial_round_fights':discarded,
        'stop_reason':'time_budget' if stopped else 'sample_budget',
        'schedule_digest':digest([(o.get('name',o.get('run')),s) for o,s in plan]),
        'diagnostics':diagnostics,'protocol':PROTOCOL}


def confirm(layout, opponents, item_db, character_db, *, seed=1000004,
            fights=64, deadline=None, battle_fn=battle, batch_fn=None, batch_size=4):
    outcomes=[];classes=[];margins=[]
    plan=schedule(opponents,fights,seed)
    if batch_fn is not None:
        for begin in range(0,len(plan),batch_size):
            chunk=plan[begin:begin+batch_size]
            results=batch_fn([(layout,o,s,deadline) for o,s in chunk])
            for (o,_),result in zip(chunk,results):
                if result is None:break
                outcomes.append(result[0]);margins.append(result[1].get('margin'));classes.append(o['character'])
            if any(r is None for r in results):break
    for opponent,battle_seed in (() if batch_fn is not None else plan):
        try:
            won,diag=battle_fn(layout,opponent,item_db,character_db,battle_seed,deadline)
        except TimeoutError:
            break
        outcomes.append(won);margins.append(diag.get('margin'));classes.append(opponent['character'])
    return {**stats(outcomes,classes,margins),'independent_confirmation':True,'protocol':PROTOCOL,
            'seed':seed,'requested_fights':fights,
            'stop_reason':'sample_budget' if len(outcomes)==fights else 'time_budget',
            'scope':'同回合采集池模拟估计；独立抽样与种子，不代表大厅胜率'}


def _combat_initialize(native_order=False):
    from engine.data import load_items,load_characters
    global _BATTLE_DB,_BATTLE_CHARS,_BATTLE_NATIVE
    _BATTLE_DB=load_items();_BATTLE_CHARS=load_characters();_BATTLE_NATIVE=native_order


def _combat_job(job):
    layout,opponent,seed,deadline=job
    try:return battle(layout,opponent,_BATTLE_DB,_BATTLE_CHARS,seed,deadline,native_order=_BATTLE_NATIVE)
    except TimeoutError:return None


class CombatPool:
    """Persistent, process-local simulator kernels for one or many solves."""
    def __init__(self,workers=4,*,native_order=False):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        self.workers=workers
        self.executor=ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=_combat_initialize,initargs=(native_order,))

    def batch(self,jobs):
        return list(self.executor.map(_combat_job,jobs,chunksize=1))

    def close(self):self.executor.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
