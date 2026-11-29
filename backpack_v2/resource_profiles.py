"""Extract generic, conditional resource relations from the shipped item scripts.

No inventory/archetype classifier, placement score or neural input is defined here.
The Python ASTs are the existing mechanical translations of oracle item scripts;
both sources are hashed and each relation links back to an original method.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from gd_core_py._rt import _div as gd_div, round as gd_round

from backpack_ai.provenance import atomic_json,digest
from backpack_v2.semantics import get_catalog,D_ITEM_CONT,TYPE_INDEX

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"output/backpack_v2/stage1/resource-profiles.json"
RESOURCES=("armor","luck","regeneration","vampirism","spikes","mana","empower","heat","poison","blind","cold","stamina","health")
ALIASES={"Block":"armor","Lucky":"luck","Luck":"luck","Regeneration":"regeneration","Regen":"regeneration",
         "Vampirism":"vampirism","Spikes":"spikes","Mana":"mana","Empower":"empower","Heat":"heat",
         "Poison":"poison","Blind":"blind","Cold":"cold","Stamina":"stamina","Health":"health"}
# These are engine APIs, not item names. Their receiver/guard remains in the data.
APIS={}
for suffix,resource in ALIASES.items():
    for prefix,operation in (("give","Produce"),("gain","Produce"),("add","Produce"),
                             ("use","Consume"),("tryUse","Consume"),("check","Require"),
                             ("lose","Remove"),("remove","Remove"),("inflict","Produce")):
        APIS[prefix+suffix]=(operation,resource,0)
APIS.update(giveMana_capped=("Produce","mana",0),heal=("Produce","health",0),
            loseHealth=("Consume","health",0),giveMaxHealth=("Produce","max_health",0),
            addBonusDamageFactor=("Modify","damage_factor",0),reduceBonusDamageFactor=("ModifyDecrease","damage_factor",0),
            addBonusDamage=("Modify","damage_bonus",0),addSpeed=("Modify","speed",0),
            giveBuffPower=("Modify","buff_power",1),addDuration=("Modify","duration",0),
            makeInvulnerable=("Produce","invulnerability_seconds",0),emitCharge=("Produce","electrical_charge",0),
            advanceCooldown=("Modify","cooldown_advance",0))
GENERIC_APIS={"giveBuff":"Produce","giveStacks":"Produce","gainBuff":"Produce","gainStacks":"Produce",
              "inflict":"Produce","inflictDebuff":"Produce","useBuff":"Consume","useStacks":"Consume",
              "removeBuff":"Remove","loseStacks":"Remove"}
EXCLUDE=re.compile(r"(Shop|Bought|Sold|Drag|Hover|Preview|Pickup|Drop|Texture|Tooltip|Drawing|Sprite|Roll|Recipe|Sort|_init_fields|_readyInit)",re.I)


def method(call):
    return call.func.attr if isinstance(call.func,ast.Attribute) else call.func.id if isinstance(call.func,ast.Name) else ""


def text(node):
    return ast.unparse(node) if node is not None else ""


def source_path(resource):
    from tools.gd_to_py import py_file_rel
    rel=py_file_rel(resource.removeprefix("res://"))
    return ROOT/"gd_core_py"/rel


@lru_cache(maxsize=None)
def load_class(resource):
    path=source_path(resource)
    if not path.exists():return None
    tree=ast.parse(path.read_text())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    cls=next((n for n in classes if any(isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="resource_path" for t in a.targets)
                and isinstance(a.value,ast.Constant) and a.value.value==resource for a in n.body)),None)
    if cls is None:return None
    base=None
    for b in cls.bases:
        if isinstance(b,ast.Call) and b.args and isinstance(b.args[0],ast.Constant) and isinstance(b.args[0].value,str):
            base=b.args[0].value
    original=(ROOT/"oracle/Items"/resource.removeprefix("res://gd_core_items/")) if resource.startswith("res://gd_core_items/") else ROOT/resource.removeprefix("res://")
    return dict(resource=resource,path=path,original=original,base=base,cls=cls,
                methods={n.name:n for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))})


def hierarchy(resource):
    out=[];seen=set()
    while resource and resource not in seen:
        seen.add(resource);info=load_class(resource)
        if not info:break
        out.append(info);resource=info["base"]
    return out


def number(node,env,descr,depth=0):
    """Base descriptor evaluation only. Unknown combat state never becomes zero."""
    if node is None or depth>14:return None
    sub=lambda n:number(n,env,descr,depth+1)
    if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)) and not isinstance(node.value,bool):return node.value
    if isinstance(node,ast.Name):return env.get(node.id)
    if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=="self":return env.get(node.attr)
    if isinstance(node,ast.UnaryOp):
        v=sub(node.operand)
        return None if v is None else -v if isinstance(node.op,ast.USub) else v
    if isinstance(node,ast.BinOp):
        a,b=sub(node.left),sub(node.right)
        if a is None or b is None:return None
        try:
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):return a/b
            if isinstance(node.op,ast.FloorDiv):return a//b
            if isinstance(node.op,ast.Mod):return a%b
        except (ValueError,ZeroDivisionError,OverflowError):return None
    if isinstance(node,ast.Call):
        name=method(node);args=node.args
        if re.fullmatch(r"getP\d+",name):
            i=int(name[4:])-1;values=descr.get("params",[])
            return float(values[i]) if i<len(values) else None
        if name in ("getP","getP_m") and args and isinstance(args[0],ast.Constant):
            return descr.get("namedParams",{}).get(str(args[0].value))
        if name in ("getBlock","getStaminaCost","getCooldown","getBaseCooldown","getChance","getChance2") and not args:
            key={"getBlock":"block","getStaminaCost":"staminaCost","getCooldown":"cd","getBaseCooldown":"cd","getChance":"chance","getChance2":"chance2"}[name]
            return descr.get(key,0) or 0
        if name=="getGemPower":return 1.0  # Explicit base power; host changes are composed separately.
        values=[sub(a) for a in args]
        if any(v is None for v in values):return None
        try:
            if name=="_div":return gd_div(values[0],values[1])
            if name in ("float","int","round","ceil","floor","abs") and len(values)==1:
                return {"float":float,"int":int,"round":gd_round,"ceil":lambda x:float(math.ceil(x)),"floor":lambda x:float(math.floor(x)),"abs":abs}[name](values[0])
            if name=="min":return min(values)
            if name=="max":return max(values)
        except (ValueError,ZeroDivisionError,OverflowError):return None
    return None


def quantity(node,env,descr):
    value=number(node,env,descr)
    coefficient=1.0;dynamic=[]
    def factors(n):
        nonlocal coefficient
        v=number(n,env,descr)
        if v is not None:coefficient*=v
        elif isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mult):factors(n.left);factors(n.right)
        else:dynamic.append(text(n))
    if node is not None:factors(node)
    return dict(expression=text(node),base_value=value,base_coefficient=coefficient if node is not None else None,
                dynamic_factors=dynamic,gem_power_scaled=any(isinstance(n,ast.Call) and method(n)=="getGemPower" for n in ast.walk(node)) if node else False,
                scope="base descriptor; runtime modifiers/conditions may change the amount")


def field_environment(chain,descr):
    env={}
    for info in reversed(chain):
        for n in info["cls"].body:
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                env[n.targets[0].id]=number(n.value,env,descr)
        ready=info["methods"].get("_readyInit")
        if ready:
            for n in ast.walk(ready):
                if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Attribute):
                    env[n.targets[0].attr]=number(n.value,env,descr)
    return env


def target(call,name):
    recv=text(call.func.value) if isinstance(call.func,ast.Attribute) else ""
    if "opponent(" in recv or name.startswith(("inflict","remove")):return "opponent"
    if recv=="self" or "character(" in recv:return "self"
    return "affected_or_dynamic"


def original_evidence(info,fn):
    path=info["original"]
    lines=path.read_text().splitlines() if path.exists() else []
    line=next((i+1 for i,s in enumerate(lines) if re.match(r"\s*(?:static )?func "+re.escape(fn)+r"\(",s)),None)
    return dict(path=str(path.relative_to(ROOT)),method=fn,line=line,mirror=str(info["path"].relative_to(ROOT)))


def extract_item(key,entry,cat):
    resource=entry["script"]
    # Runtime trusted ports still have the original item mirror available.
    if resource.startswith("res://gd_core/"):
        filename=resource.rsplit("/",1)[-1]
        candidates=list((ROOT/"oracle/Items").rglob(filename))
        if len(candidates)==1:resource="res://gd_core_items/"+str(candidates[0].relative_to(ROOT/"oracle/Items"))
    chain=hierarchy(resource);descr=entry["descr"];sp=cat.spec_of(key)
    methods={}
    for info in reversed(chain):
        for name,fn in info["methods"].items():methods[name]=(info,fn)
    fields=field_environment(chain,descr)
    is_gem=any(i["resource"].endswith("/Gems/Gem.gd") for i in chain)
    contexts=("weapon","armor","other","loose") if is_gem else ("equipped",)
    effects=[];listeners=[];boosts=[];visited=set();unresolved=[]
    for context in contexts:
        if is_gem:
            suffix="Weapon" if context=="weapon" else "Armor" if context in ("armor","other") else "Inventory"
            roots=[n for n in ("prepare"+suffix,"combatStart"+suffix) if n in methods]
            if context=="loose" and "doCooldownEffect" in methods:roots.append("doCooldownEffect")
        else:
            roots=[n for n,(info,_) in methods.items() if not EXCLUDE.search(n) and n not in APIS and n not in GENERIC_APIS
                   and not info["resource"].endswith(("/Item.gd","/CoreItem.gd","/Gem.gd"))
                   and (n.startswith("on") or n in ("prepare","doCooldownEffect","doEffect","doCardEffect","tryActivate","buffEnded"))]
        def walk_method(name,stack=()):
            identity=(context,name)
            if identity in visited or name not in methods or len(stack)>12:return
            visited.add(identity)
            info,fn=methods[name];env=dict(fields)
            evidence=original_evidence(info,name)
            reserve={}
            for n in ast.walk(fn):
                if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Sub) and isinstance(n.left,ast.Call) and method(n.left)=="getCurrentHealth":
                    v=number(n.right,env,descr)
                    if v is not None:reserve["health"]=v
            def block(nodes,guards=(),loops=()):
                for node in nodes:
                    if isinstance(node,ast.If):
                        inspect(node.test,guards,loops)
                        block(node.body,guards+(text(node.test),),loops)
                        block(node.orelse,guards+("NOT ("+text(node.test)+")",),loops)
                        continue
                    if isinstance(node,(ast.For,ast.While)):
                        expr=node.iter if isinstance(node,ast.For) else node.test
                        inspect(expr,guards,loops)
                        block(node.body,guards,loops+(text(expr),))
                        continue
                    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                        env[node.targets[0].id]=number(node.value,env,descr)
                    inspect(node,guards,loops)
            def inspect(node,guards,loops):
                for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
                    api=method(call)
                    if api in ("connectForCombat","connectToOpponentDebuffs","connectToOpponentBuffs"):
                        strings=[a.value for a in call.args if isinstance(a,ast.Constant) and isinstance(a.value,str)]
                        listeners.append(dict(context=context,api=api,signals=strings,receiver=text(call.args[0]) if call.args else None,evidence=evidence))
                        for callback in strings:
                            if callback in methods:walk_method(callback,stack+(name,))
                    if api=="changeGemPower":
                        boosts.append(dict(operation="add",amount=quantity(call.args[0] if call.args else None,env,descr),guards=list(guards),loops=list(loops),receiver=text(call.func.value),evidence=evidence))
                    relation=APIS.get(api)
                    argindex=0
                    if not relation and api in GENERIC_APIS and call.args:
                        enum=call.args[0].attr if isinstance(call.args[0],ast.Attribute) else None
                        relation=(GENERIC_APIS[api],ALIASES.get(enum,"dynamic_stack"),1)
                    if relation:
                        operation,res,argindex=relation
                        if operation=="Remove" and res in RESOURCES[:11] and int(descr.get("usedStacks",0)) & (1<<RESOURCES.index(res)):
                            operation="Consume"
                        amount=call.args[argindex] if len(call.args)>argindex else None
                        if amount is None:
                            definition=methods.get(api)
                            if definition:
                                args=definition[1].args
                                positional=args.posonlyargs+args.args
                                index=argindex+int(bool(positional) and positional[0].arg=="self")
                                default=index-(len(positional)-len(args.defaults))
                                if 0<=default<len(args.defaults) and number(args.defaults[default],env,descr) is not None:
                                    amount=args.defaults[default]
                            if res=="stamina" and operation=="Consume":amount=ast.Constant(float(descr.get("staminaCost",0)))
                            elif res=="armor":amount=ast.Constant(float(descr.get("block",0)))
                            elif api=="heal" and "heal" in descr.get("namedParams",{}):amount=ast.Constant(float(descr["namedParams"]["heal"]))
                        side=target(call,api)
                        if res=="health" and side=="opponent" and operation=="Consume":operation="Remove"
                        if operation=="Remove" and res in RESOURCES:
                            for guard in guards:
                                try:tests=ast.walk(ast.parse(guard,mode="eval"))
                                except SyntaxError:continue
                                for test in tests:
                                    if isinstance(test,ast.Compare) and isinstance(test.left,ast.Call) and method(test.left).startswith("get"):
                                        expected=ALIASES.get(method(test.left)[3:])
                                        if expected==res and any(isinstance(op,(ast.GtE,ast.Gt)) for op in test.ops) and test.comparators:
                                            threshold=test.comparators[0]
                                            if text(threshold)==text(amount) or (number(threshold,env,descr) is not None and number(threshold,env,descr)==number(amount,env,descr)):
                                                operation="Consume"
                        modifier_resource=ALIASES.get(call.args[0].attr) if api=="giveBuffPower" and call.args and isinstance(call.args[0],ast.Attribute) else None
                        effects.append(dict(operation=operation,resource=res,modifier_resource=modifier_resource,target=side,context=context,
                            api=api,amount=quantity(amount,env,descr),guards=list(guards),loops=list(loops),
                            arguments=[text(a) for a in call.args],argument_base_values=[number(a,env,descr) for a in call.args],
                            guard_reserve=reserve,evidence=evidence,group=digest([context,name,guards,loops])))
                    elif isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=="self" and api in methods and not EXCLUDE.search(api):
                        walk_method(api,stack+(name,))
            block(fn.body)
        for root in roots:walk_method(root)
    # Root and callback traversal may share an edge; retain one relation per source expression.
    effects=list({digest(e):e for e in effects}.values())
    boosts=list({digest(b):b for b in boosts}.values())
    groups={}
    for effect in effects:
        value=effect["amount"]["base_value"]
        if effect["operation"]!="Consume" or effect["resource"] not in RESOURCES or effect["target"] not in ("self","opponent") or value is None or value<=0:continue
        gid=effect["group"]+"-"+effect["target"]
        group=groups.setdefault(gid,dict(id=gid,context=effect["context"],target=effect["target"],requirements={},
                 guards=effect["guards"],loops=effect["loops"],evidence=effect["evidence"],
                 meaning="Conditional base-cost group; observed shortages do not prove a failed check"))
        requirement=value+effect["guard_reserve"].get(effect["resource"],0)
        group["requirements"][effect["resource"]]=max(group["requirements"].get(effect["resource"],0),requirement)
    role_names=("is_card","is_deck","is_potion","is_charge_source","is_charge_relay","reacts_to_charge", "only_first_star","has_periodic_cd","has_combat_start_only")
    primitive_tags=[n for n in role_names if getattr(sp,n)]
    if any(sp.affects_empty):primitive_tags.append("empty_star_benefit")
    if any(any("activated" in s.lower() for s in x["signals"]) for x in listeners):primitive_tags.append("activation_dependency")
    sources={str(i["original"].relative_to(ROOT)):hashlib.sha256(i["original"].read_bytes()).hexdigest() for i in chain if i["original"].exists()}
    geometry_rules=[dict(expression=text(fn),evidence=original_evidence(info,name)) for name,(info,fn) in methods.items()
                    if not EXCLUDE.search(name) and any(isinstance(n,ast.Call) and method(n) in ("getNumEmptyAffectedCells","getEmptyAffectedCells") for n in ast.walk(fn))]
    return dict(key=key,script=resource,types=[t for t in TYPE_INDEX if sp.feat[D_ITEM_CONT+TYPE_INDEX[t]]],
                sockets=sp.sockets,is_gem=is_gem,mechanism_primitives=primitive_tags,
                spatial_contract=dict(affects_empty=list(sp.affects_empty),first_target_only=sp.only_first_star,
                    star_colors=list(sp.has_star_color),chain_parity_sensitive=sp.chain_parity_sensitive,
                    ordered_card_chain=sp.is_card or sp.is_deck,
                    target_predicates=[dict(expression=text(fn),evidence=original_evidence(info,name))
                        for name,(info,fn) in methods.items() if name in ("canAffect","canAffect_secondary","canAffect_tertiary","canAffect_global")]),
                static_activity_cue=dict(expected_rate=sp.expected_act_rate,
                    meaning="Existing static semantic cue, not a measured trigger rate"),
                effects=effects,consume_groups=list(groups.values()),listeners=list({digest(v):v for v in listeners}.values()),
                gem_power_modifiers=boosts,base_fields={k:v for k,v in fields.items() if v is not None},
                empty_star_formulas=geometry_rules,
                gem_context_formulas=[dict(context=context,expression=text(methods[name][1]),evidence=original_evidence(methods[name][0],name))
                    for context,name in sorted(visited) if is_gem and not EXCLUDE.search(name)],
                source_sha256=sources,mirror_sha256={str(i["path"].relative_to(ROOT)):hashlib.sha256(i["path"].read_bytes()).hexdigest() for i in chain},
                descriptor_stack_masks={k:descr.get(k,0) for k in ("gainedStacks","usedStacks","removedStacks")},
                gem_dispatch="weapon→Weapon; armor/other→Armor; loose→Inventory, from Gem.getGemMode" if is_gem else None,
                extraction_status="parsed" if chain else "missing_source")


def build(output=OUTPUT):
    runtime=json.loads((ROOT/"assets/gd_core_runtime.json").read_text())["items"]
    cat=get_catalog()
    profiles={k:extract_item(k,v,cat) for k,v in runtime.items()}
    operations=Counter(e["resource"] for p in profiles.values() for e in p["effects"])
    result=dict(schema=1,version="1.1.9b",items=profiles,resource_order=list(RESOURCES),
                inputs_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                    ("assets/gd_core_runtime.json","backpack_v2/semantics.py","backpack_v2/resource_profiles.py")},
                summary=dict(items=len(profiles),parsed=sum(p["extraction_status"]=="parsed" for p in profiles.values()),
                    effect_relations=sum(len(p["effects"]) for p in profiles.values()),resource_relations=dict(operations),
                    conditional_cost_groups=sum(len(p["consume_groups"]) for p in profiles.values()),
                    unresolved_amounts=sum(e["amount"]["base_value"] is None for p in profiles.values() for e in p["effects"])),
                source_semantics_sha256=hashlib.sha256((ROOT/"backpack_v2/semantics.py").read_bytes()).hexdigest(),
                interpretation="Conditions, random rolls, trigger loops, target side and unresolved formulas are retained. "
                    "This is a queryable mechanism table, not a deterministic supply forecast or placement score. "
                    "No model inputs or architecture are changed.")
    atomic_json(output,result)
    print(json.dumps(result["summary"],ensure_ascii=False),flush=True)
    return result


def socket_profile(table,gem_key,host_key):
    """Compose any gem with any host, using only generic slot dispatch and modifiers."""
    gem,host=table["items"][gem_key],table["items"][host_key]
    if not gem["is_gem"] or host["sockets"]<=0:raise ValueError("invalid gem/host")
    context="weapon" if "weapon" in host["types"] else "armor" if any(t in host["types"] for t in ("armor","shield","helmet")) else "other"
    modifiers=[b for b in host["gem_power_modifiers"] if not b["guards"] and b["amount"]["base_value"] is not None
               and any("getGemsNoNull" in loop for loop in b["loops"])]
    multiplier=max(0,1+sum(b["amount"]["base_value"] for b in modifiers))
    effects=[]
    for effect in gem["effects"]:
        if effect["context"]!=context:continue
        factor=multiplier if effect["amount"]["gem_power_scaled"] else 1
        effects.append(dict(effect=effect,effective_base_value=None if effect["amount"]["base_value"] is None else effect["amount"]["base_value"]*factor,
                            effective_base_coefficient=effect["amount"]["base_coefficient"]*factor if effect["amount"]["base_coefficient"] is not None else None))
    return dict(gem=gem_key,host=host_key,context=context,gem_power=multiplier,effects=effects,
                conditional_or_unresolved_modifiers=[b for b in host["gem_power_modifiers"] if b not in modifiers],
                power_scope="Base gem power plus known unconditional host modifiers; battle-wide modifiers are not evaluated")


def resource_offers(table,resource,inventory_keys):
    """List possible direct and gem/host supply relations. Does not rank or place them."""
    keys=set(inventory_keys)
    out=[]
    for key in sorted(keys):
        profile=table["items"][key]
        context="loose" if profile["is_gem"] else "equipped"
        for effect in profile["effects"]:
            if effect["context"]==context and effect["resource"]==resource and effect["operation"]=="Produce":
                out.append(dict(kind="item",item=key,effect=effect))
    gems=[k for k in keys if table["items"][k]["is_gem"]]
    hosts=[k for k in keys if table["items"][k]["sockets"] and not table["items"][k]["is_gem"]]
    for gem in sorted(gems):
        for host in sorted(hosts):
            combined=socket_profile(table,gem,host)
            effects=[e for e in combined["effects"] if e["effect"]["resource"]==resource and e["effect"]["operation"]=="Produce"]
            if effects:out.append(dict(kind="socket",gem=gem,host=host,context=combined["context"],gem_power=combined["gem_power"],effects=effects))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUTPUT)
    build(parser.parse_args().output)
