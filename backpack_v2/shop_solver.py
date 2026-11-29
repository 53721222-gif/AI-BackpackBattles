"""Warm placement service for actual shop inventories, including surplus bags."""
from copy import deepcopy
import random
import time

from backpack_v2.board_ops import get_placement_table,item_occ_mask,is_valid_layout_fast,assemble_for_sim,strip_for_entry
from backpack_v2.gems import check_gem_inventory
from backpack_v2.persistent_effects import codecs,resolve_board
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import solve_state
from backpack_v2.warm_start import prepare_incremental,SPEED_BUDGETS


def prepare_shop_solver():
    prepare_incremental();codecs()


def physical_legal(board):
    cat=get_catalog()
    return is_valid_layout_fast(board['items'],[e for e in board.get('storage',[]) if not cat.spec_of(e['id']).is_bag])


def _bag_subset(state,seconds):
    """Optional bag packing only when the inventory exceeds the physical grid."""
    cat=get_catalog();table=get_placement_table()
    rows=[e for e in state['items']+state.get('storage',[]) if cat.spec_of(e['id']).is_bag]
    area=sum(len(cat.spec_of(e['id']).occ_cells[0]) for e in rows)
    if area<=63 and not any(cat.spec_of(e['id']).is_bag for e in state.get('storage',[])):
        previous=dict(state,storage=[e for e in state.get('storage',[]) if not cat.spec_of(e['id']).is_bag])
        return state,[],previous
    if area<=63:
        # The common purchase case needs insertion, not a global CP retile.
        # Keep every inherited bag footprint; try new bags in free cells first.
        selected=[dict(e) for e in rows if 'at' in e];coverage=0
        for e in selected:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
        for entry in (e for e in rows if 'at' not in e):
            poses=sorted(table.get(cat.spec_of(entry['id']).idx),key=lambda p:abs(p.center_r-3)+abs(p.center_c-4))
            pose=next((p for p in poses if not p.occ_mask&coverage),None)
            if pose is None:break
            selected.append(dict(entry,at=[pose.r,pose.c],r=pose.rot_deg));coverage|=pose.occ_mask
        if len(selected)==len(rows):
            working=dict(state,items=[e for e in state['items'] if not cat.spec_of(e['id']).is_bag]+selected,
                storage=[e for e in state.get('storage',[]) if not cat.spec_of(e['id']).is_bag])
            return working,[],working
    from ortools.sat.python import cp_model
    model=cp_model.CpModel();cells=[[] for _ in range(63)];choices=[];objective=[]
    for entry in rows:
        spec=cat.spec_of(entry['id']);options=[];seen=set()
        old=item_occ_mask(spec,*entry['at'],entry.get('r',0)) if 'at' in entry else None
        for pose in table.get(spec.idx):
            if pose.occ_mask in seen:continue
            seen.add(pose.occ_mask);var=model.NewBoolVar(f'p{len(choices)}_{len(options)}')
            options.append((var,pose))
            mask=pose.occ_mask
            while mask:
                bit=mask&-mask;cells[bit.bit_length()-1].append(var);mask^=bit
            quality=int(1000*pose.n_cells+1000*spec.bag_speed_bonus+10*spec.bag_block_bonus)
            objective.append(var*(quality+(50 if pose.occ_mask==old else 0)))
            model.AddHint(var,int(pose.occ_mask==old))
        model.AddAtMostOne([v for v,_ in options]);choices.append((entry,options))
    for bucket in cells:
        if bucket:model.AddAtMostOne(bucket)
    model.Maximize(sum(objective));solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=seconds
    solver.parameters.num_search_workers=1;solver.parameters.random_seed=0
    status=solver.Solve(model);selected=[];parked=[]
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        for entry,options in choices:
            pick=next((p for v,p in options if solver.Value(v)),None)
            if pick:selected.append(dict(entry,at=[pick.r,pick.c],r=pick.rot_deg))
            else:parked.append(strip_for_entry(entry,keep_placement=False))
    else:
        selected=[e for e in state['items'] if cat.spec_of(e['id']).is_bag]
        active={e.get('instance_id') for e in selected}
        parked=[strip_for_entry(e,keep_placement=False) for e in rows if e.get('instance_id') not in active]
    working=dict(state,items=[e for e in state['items'] if not cat.spec_of(e['id']).is_bag]+selected,
                 storage=[e for e in state.get('storage',[]) if not cat.spec_of(e['id']).is_bag])
    seed=dict(working,items=list(selected),storage=list(working['storage']))
    for entry in state['items']:
        if cat.spec_of(entry['id']).is_bag:continue
        if is_valid_layout_fast(seed['items']+[entry],[]):seed['items'].append(entry)
        else:seed['storage'].append(strip_for_entry(entry,keep_placement=False))
    return working,parked,seed


def place_inventory(env,opponents,*,ctx,seed=1,speed='round',budget_s=None,active_fusions=None):
    """No shopping decisions: place already-owned inventory and adopt the result."""
    if active_fusions is not None:env.set_active_fusions(active_fusions)
    active_fusions=env.active_fusions
    env._shop();start=time.monotonic();budget=SPEED_BUDGETS[speed] if budget_s is None else float(budget_s)
    from backpack_v2.fusion_constraints import satisfied
    state=resolve_board(env.inventory_state());baseline=deepcopy(state)
    panel=[resolve_board(o) for o in opponents]
    if not panel:raise ValueError('At least one same-round search opponent is required')
    working,parked,previous=_bag_subset(state,.07 if speed=='quick' else .15)
    def bags(board):return [(e.get('instance_id'),e['id'],e.get('at'),e.get('r',0)) for e in board['items'] if get_catalog().spec_of(e['id']).is_bag]
    changed_bags=bags(working)!=bags(baseline)
    # Actual current positions come from the previous AI board and original shop
    # transformations. They are legitimate seeds, not future human answers.
    remaining=budget-(time.monotonic()-start)-(.12 if changed_bags else .015)
    if remaining<.12:
        env.adopt_layout(baseline)
        return dict(board=baseline,win_rate=None,estimate_kind='surrogate_only',origin='shop_incumbent',eval_count=0,
                    fusion_constraints=dict(requested=len(active_fusions),satisfied=satisfied(baseline,active_fusions),status='insufficient_budget'),
                    shop_placement=dict(wall_s=time.monotonic()-start,budget_s=budget,parked_bags=len(parked),
                                        protected_bag_race=None,persistent_effects_resolved=True))
    try:
        result=solve_state(working,panel,ctx=ctx,seed=seed,speed=speed,budget_s=remaining,method='v3',
                           starting_board=previous,live_deferred=True,active_fusions=active_fusions)
    except ValueError as error:
        # The frozen solver can reject a malformed speculative candidate.
        # Reject that whole search call, retain the actual legal inventory, and
        # expose the fallback. The subsequent real battle still decides fitness.
        if str(error)!='equipment instances or total gems changed':raise
        check_gem_inventory(baseline,state)
        if not physical_legal(baseline):raise
        env.adopt_layout(baseline)
        return dict(board=baseline,win_rate=None,estimate_kind='unassessed_incumbent',origin='shop_inventory_guard',eval_count=0,
            fusion_constraints=dict(requested=len(active_fusions),satisfied=satisfied(baseline,active_fusions),status='inventory_guard_fallback'),
            shop_placement=dict(wall_s=time.monotonic()-start,budget_s=budget,parked_bags=0,
                protected_bag_race=None,persistent_effects_resolved=True,rejected_search_candidate=str(error)))
    candidate=deepcopy(result['board']);candidate['storage'].extend(parked)
    check_gem_inventory(candidate,state)
    if not physical_legal(candidate):raise ValueError('Shop placement violated physical constraints')
    protected_race=None
    if changed_bags:
        from native_sim.sim import get_simulator
        from backpack_ai.budget import schedule
        sim=get_simulator();plan=schedule(panel,4,seed);pairs=[]
        for board in (baseline,candidate):
            packed=sim.pack_side(assemble_for_sim(board))
            for opp,fseed in plan:
                pairs.append((packed,sim.pack_side(assemble_for_sim(opp)),sim.make_options(seed=fseed,
                    round_id=state['round'],live_deferred=True,formal_ev_gate=500000)))
        rows=sim.run_batch(pairs,n_threads=ctx.n_threads)
        if any(r.timed_out or r.formal_ev_capped for r in rows):raise RuntimeError('Incomplete protected bag race')
        n=len(plan)
        def score(group):return (sum(r.player_wins for r in group),sum(r.player_hp-r.opponent_hp for r in group))
        wins=score(rows[n:])>score(rows[:n]);protected_race=dict(candidate_won=wins,fights_per_board=n)
        from backpack_v2.fusion_constraints import satisfied
        if not wins and (not active_fusions or satisfied(baseline,active_fusions)):candidate=baseline;result['origin']='shop_incumbent'
        protected_race['selected_for_constraints']=not wins and candidate is not baseline
        result.update(board=candidate,win_rate=sum(r.player_wins for r in (rows[n:] if candidate is not baseline else rows[:n]))/n,
                      estimate_kind='native_protected_bag_race')
    from backpack_v2.fusion_constraints import satisfied
    if active_fusions:
        result['fusion_constraints']['satisfied']=satisfied(candidate,active_fusions)
    env.adopt_layout(candidate)
    result['shop_placement']=dict(wall_s=time.monotonic()-start,budget_s=budget,parked_bags=len(parked),
                                  protected_bag_race=protected_race,persistent_effects_resolved=True)
    return result
