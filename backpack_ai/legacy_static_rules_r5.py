"""Conservative evaluation of side-effect-free item target predicates.

Only a small AST whitelist is supported. Unknown/dynamic conditions return
None, never a fabricated 'valid' relation. Full combat remains authoritative.
"""
from __future__ import annotations
import ast
import re


def _type_name(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


def predicate(item_db, source, target, color=0, bag=False):
    method = 'canApplyEffect' if bag else ('canAffect', 'canAffect_secondary',
                                          'canAffect_tertiary', 'canAffect_lightning')[color]
    methods = item_db[source].get('behavior', {}).get('methods', {})
    code = methods.get(method)
    if not code:
        return None
    try:
        func = ast.parse(code).body[0]
        if len(func.body) != 1 or not isinstance(func.body[0], ast.Return):
            return None
        def visit(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
                return node.value
            if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name):
                enums={'Rarity':{'Common':0,'Rare':1,'Epic':2,'Legendary':3,'Godly':4,'Unique':5},
                       'Stack':{'Block':1,'Lucky':2,'Regeneration':4,'Vampirism':8,'Spikes':16,'Mana':32,
                                'Empower':64,'Heat':128,'Poison':256,'Blind':512,'Cold':1024,'Buff':254,'Debuff':1792}}
                return enums.get(node.value.id,{}).get(node.attr)
            if isinstance(node,ast.Compare) and len(node.ops)==1:
                a,b=visit(node.left),visit(node.comparators[0])
                if a is None or b is None:return None
                if isinstance(node.ops[0],ast.GtE):return a>=b
                if isinstance(node.ops[0],ast.Gt):return a>b
                if isinstance(node.ops[0],ast.Eq):return a==b
                return None
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                v = visit(node.operand)
                return None if v is None else not v
            if isinstance(node, ast.BoolOp):
                vs = [visit(v) for v in node.values]
                if isinstance(node.op, ast.And):
                    return False if False in vs else (None if None in vs else True)
                return True if True in vs else (None if None in vs else False)
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                return None
            if not isinstance(node.func.value, ast.Name) or node.func.value.id not in ('item', 'toItem'):
                return None
            data = item_db[target]; method_name = node.func.attr
            canonical={'has_type':'hasType','has_cooldown':'hasCooldown','can_activate':'canActivate','can_damage':'canDamage',
                       'is_bag':'isBag','is_weapon':'isWeapon','can_be_empowered':'canBeEmpowered',
                       'can_heal_or_lifesteal':'canHealOrLifesteal','gains_stack':'gainsStack',
                       'uses_stack':'usesStack','removes_stack':'removesStack','gains_buffs':'gainsBuffs',
                       'uses_buffs':'usesBuffs','is_class_item':'isClassItem','get_rarity':'getRarity'}
            original=canonical.get(method_name,method_name)
            override=data.get('behavior',{}).get('methods',{}).get(original)
            if override:
                body=ast.parse(override).body[0].body
                if len(body)==1 and isinstance(body[0],ast.Return) and isinstance(body[0].value,ast.Constant):
                    return body[0].value.value
                # Per-instance trigger lists, gem mode and direction cannot be
                # inferred from an item name. Inherited base formulas are not
                # a substitute for an override.
                return None
            dependencies={'canDamage':('getBaseMinDamage','hasTag'),
                          'canBeEmpowered':('canDamage','getBaseMinDamage','hasTag','isWeapon')}
            if any(name in data.get('behavior',{}).get('methods',{}) for name in dependencies.get(original,())):
                return None
            # Pure descriptor queries copied from oracle/Items/Item.gd and
            # ItemDescriptor.gd. Never use approximate engine.Item inference.
            if method_name in ('gains_stack','gainsStack','uses_stack','usesStack','removes_stack','removesStack') and len(node.args)==1:
                bit=visit(node.args[0]);field='gained_stacks' if method_name.startswith('gain') else 'used_stacks' if method_name.startswith('use') else 'removed_stacks'
                return bool(int(data.get(field,0))&bit) if bit is not None else None
            if method_name=='has_method' and len(node.args)==1:
                name=visit(node.args[0])
                if name!='emitCharge':return None
                from engine.behavior import CLASS_METHODS
                behavior=data.get('behavior',{});sets=[behavior]
                sets.extend(CLASS_METHODS.get(c,{}) for c in behavior.get('extends_chain',[]))
                names={k for s in sets for group in ('methods','methods_raw') for k in s.get(group,{})}
                return name in names or re.sub(r'(?<!^)(?=[A-Z])','_',name).lower() in names
            if method_name in ('has_type', 'hasType') and len(node.args) == 1:
                arg = node.args[0]
                if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id == 'Type':
                    return _type_name(arg.attr) in data.get('types', [])
            if node.args or node.keywords:
                return None
            if method_name in ('can_activate', 'canActivate'):
                return bool(data.get('can_activate'))
            if method_name in ('has_cooldown', 'hasCooldown'):
                return float(data.get('cd', 0)) != 0
            if method_name in ('is_bag', 'isBag'):
                return 'bag' in data.get('types', [])
            if method_name in ('is_weapon','isWeapon'):
                return 'weapon' in data.get('types',[])
            if method_name in ('can_damage','canDamage','can_be_empowered','canBeEmpowered'):
                damage=float(data.get('min_dam',0))>0 or 'lifesteal' in data.get('tags',[])
                return damage and ('weapon' in data.get('types',[]) if 'mpower' in method_name else True)
            if method_name in ('can_heal_or_lifesteal','canHealOrLifesteal'):
                params={k.split('_',1)[0] for k in data.get('named_params',{})}
                return 'heal' in params or 'lifesteal' in params
            if method_name in ('is_class_item','isClassItem'):
                return int(data.get('classes') or 0) not in (0,127)
            if method_name=='isNeutral':return int(data.get('classes') or 0)==127
            if method_name in ('get_rarity','getRarity'):
                return {'Common':0,'Rare':1,'Epic':2,'Legendary':3,'Godly':4,'Unique':5}.get(data.get('rarity'))
            if method_name in ('gains_buffs','gainsBuffs'):return bool(int(data.get('gained_stacks',0))&254)
            if method_name in ('uses_buffs','usesBuffs'):return bool(int(data.get('used_stacks',0))&254)
            return None
        return visit(func.body[0].value)
    except (SyntaxError, IndexError, TypeError, ValueError):
        return None
