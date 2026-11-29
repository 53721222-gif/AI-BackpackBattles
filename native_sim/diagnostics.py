"""Optional fixed-size native telemetry ABI; not imported by normal battle calls."""
import ctypes as C
import math

RESOURCES=("armor","luck","regeneration","vampirism","spikes","mana","empower","heat","poison","blind","cold","stamina","health")
NRES,MAX_ITEMS,MAX_GROUPS=len(RESOURCES),128,256
Vector=C.c_double*NRES


class Group(C.Structure):
    _fields_=[("item_index",C.c_int32),("target",C.c_int32),("requirements",Vector)]


class Item(C.Structure):
    _fields_=[(n,C.c_int32) for n in ("activations","mini_activations","gem_mini_activations","stamina_failure_ticks","damage_buff_events","invulnerability_start_events")]+[
        ("spend_events",C.c_int32*NRES)]+[
        (n,C.c_double) for n in ("first_activation_s","damage","healing","stamina_failure_seconds")]+[
        (n,Vector) for n in ("produced","consumed","removed","gem_produced")]


class Result(C.Structure):
    _fields_=[(n,C.c_int32) for n in ("abi_version","n_items","n_groups","truncated_items")]+[
        ("horizon_s",C.c_double),("observed_s",C.c_double)]+[
        (n,Vector*2) for n in ("minimum","maximum","time_integral","final_resources")]+[
        ("shortage_seconds",Vector*MAX_GROUPS),("sufficient_seconds",C.c_double*MAX_GROUPS),("items",Item*MAX_ITEMS)]


def sparse(values):
    return {name:float(value) for name,value in zip(RESOURCES,values,strict=True) if value}


def run(sim,player,opponent,*,groups=(),horizon_s=15,**options):
    from native_sim.sim import PackedSideHandle,PackedSide,BattleOptions,BattleResult
    if not 0<horizon_s<=180:raise ValueError("diagnostic horizon must be in (0,180]")
    if len(groups)>MAX_GROUPS:raise ValueError("too many diagnostic cost groups")
    lib=sim.lib
    if not hasattr(lib,"gd_sim_diagnostic_abi_version"):raise RuntimeError("native library has no diagnostic ABI; rebuild current native_sim")
    for name,expected in (("gd_sim_diagnostic_abi_version",1),("gd_sim_diagnostic_result_size",C.sizeof(Result)),("gd_sim_diagnostic_group_size",C.sizeof(Group))):
        fn=getattr(lib,name);fn.restype=C.c_int32
        if fn()!=expected:raise RuntimeError("native diagnostic ABI mismatch: "+name)
    fn=lib.gd_sim_run_one_diagnostic
    fn.argtypes=[C.POINTER(PackedSide),C.POINTER(PackedSide),C.POINTER(BattleOptions),C.POINTER(BattleResult),C.POINTER(Group),C.c_int32,C.c_double,C.POINTER(Result)]
    fn.restype=None
    a=player if isinstance(player,PackedSideHandle) else sim.pack_side(player)
    b=opponent if isinstance(opponent,PackedSideHandle) else sim.pack_side(opponent)
    inputs=(Group*max(1,len(groups)))()
    for i,group in enumerate(groups):
        item_index=int(group["item_index"])
        if not 0<=item_index<min(a.side.n_items,MAX_ITEMS):raise ValueError("cost group has an invalid active item index")
        inputs[i].item_index=item_index
        if group.get("target","self") not in ("self","opponent"):raise ValueError("unknown cost-group target")
        inputs[i].target=int(group.get("target")=="opponent")
        for resource,value in group["requirements"].items():
            if resource not in RESOURCES or not math.isfinite(value) or value<0:raise ValueError("invalid resource requirement")
            inputs[i].requirements[RESOURCES.index(resource)]=value
    if "round_id" not in options:options["round_id"]=a.round_id
    opts=sim.make_options(**options)
    result,raw=BattleResult(),Result()
    fn(C.byref(a.side),C.byref(b.side),C.byref(opts),C.byref(result),inputs,len(groups),float(horizon_s),C.byref(raw))
    items=[]
    for i in range(raw.n_items):
        item=raw.items[i]
        row={name:getattr(item,name) for name in ("activations","mini_activations","gem_mini_activations","stamina_failure_ticks","damage_buff_events","invulnerability_start_events","first_activation_s","damage","healing","stamina_failure_seconds")}
        row["spend_events"]={k:int(v) for k,v in zip(RESOURCES,item.spend_events,strict=True) if v}
        row.update({name:sparse(getattr(item,name)) for name in ("produced","consumed","removed","gem_produced")})
        row["index"]=i
        items.append(row)
    costs=[]
    for i,group in enumerate(groups):
        costs.append(dict(group,shortage_seconds=sparse(raw.shortage_seconds[i]),
                          all_resources_available_seconds=raw.sufficient_seconds[i],
                          inference="Base-cost availability sampled before each physics tick; not an observed failed branch"))
    return result,dict(abi_version=raw.abi_version,horizon_s=raw.horizon_s,observed_s=raw.observed_s,
        truncated_items=raw.truncated_items,items=items,cost_groups=costs,
        resources={side:{name:sparse(getattr(raw,name)[i]) for name in ("minimum","maximum","time_integral","final_resources")}
                   for i,side in enumerate(("self","opponent"))},
        simulation_mode="live-1.1.9b" if opts.live_deferred else "legacy-no-deferred",
        note="Counters stop at the horizon; the battle continues normally. Resource amounts come from existing item metrics by origin, "
             "not net self-pool changes. Mini callbacks and normal activations are separate; gem emissions are attributed to their host. "
             "Damage counts direct DealDamage/CriticalDamage events by origin; indirect causal attribution is not inferred. "
             "Stamina failure seconds count ticks with an actual OutOfStamina event, not exact continuous waiting time.")
