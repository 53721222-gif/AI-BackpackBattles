"""Conservative evaluation of side-effect-free item target predicates.

Only a small AST whitelist is supported. Unknown/dynamic conditions return
None, never a fabricated 'valid' relation. Full combat remains authoritative.
"""
from __future__ import annotations
import ast
import re


def _type_name(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


DESCRIPTOR_ALIASES = {
    'bananaDescriptor': 'Banana',
    'manananaDescriptor': 'Mananana',
    'bagOfStonesDescriptor': 'Bag of Stones',
    'garlicDescriptor': 'Garlic',
    'moonArmorDescriptor': 'Moon Armor',
    'moonShieldDescriptor': 'Moon Shield',
    'sunArmorDescriptor': 'Sun Armor',
    'sunShieldDescriptor': 'Sun Shield',
    'flyAgaricDescriptor': 'Fly Agaric',
    'doomCapDescriptor': 'Doom Cap',
    'magicRingDescriptor': 'Magic Ring',
    'superiorRingDescriptor': 'Superior Ring',
    'platinCardDescriptor': 'Platin Customer Card',
    'customerCardDescriptor': 'Customer Card',
    'cogDescriptor': 'Cog',
}

CLASS_BITS = {
    'Ranger': 0,
    'Reaper': 1,
    'Berserker': 2,
    'Pyromancer': 3,
    'Mage': 4,
    'Adventurer': 5,
    'Engineer': 6,
}


def _chain_owners(item_db, name):
    """Yield item_db keys or base class names along the inheritance chain."""
    yield name
    for sup in item_db.get(name, {}).get('behavior', {}).get('extends_chain', []):
        spaced = re.sub(r'(?<!^)(?=[A-Z])', ' ', sup)
        if sup in item_db:
            yield sup
        elif spaced in item_db:
            yield spaced
        else:
            yield sup


ABSTRACT_PREDICATES = {'Bag', 'Bow', 'Card', 'ChessPiece', 'Food', 'ForestFriend', 'Goobert', 'Potion'}


def _find_method_code(item_db, name, method, start_after=None):
    owners = list(_chain_owners(item_db, name))
    if start_after is not None:
        spaced = re.sub(r'(?<!^)(?=[A-Z])', ' ', start_after)
        for idx, owner in enumerate(owners):
            if owner in (start_after, spaced):
                owners = owners[idx + 1:]
                break
    for owner in owners:
        if owner in item_db:
            code = item_db[owner].get('behavior', {}).get('methods', {}).get(method)
            if code:
                return owner, code
        elif owner in ABSTRACT_PREDICATES:
            return owner, None
    return None, None


def _has_any_method(item_db, name, method_names):
    from engine.behavior import CLASS_METHODS
    beh = item_db.get(name, {}).get('behavior', {})
    for owner in _chain_owners(item_db, name):
        if owner in item_db:
            b = item_db[owner].get('behavior', {})
            for group in ('methods', 'methods_raw'):
                if any(m in b.get(group, {}) for m in method_names):
                    return True
        elif owner in CLASS_METHODS:
            b = CLASS_METHODS.get(owner, {})
            for group in ('methods', 'methods_raw'):
                if any(m in b.get(group, {}) for m in method_names):
                    return True
    return False


def affects_empty(item_db, source, color=0):
    """Return True if source's star slots of `color` benefit from empty bag cells."""
    if source not in item_db:
        return False
    owner, code = _find_method_code(item_db, source, 'affectsEmpty')
    if code:
        try:
            body = ast.parse(code).body[0].body
            if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant):
                return bool(body[0].value.value)
        except (SyntaxError, IndexError):
            return False
    return 'ChessPiece' in item_db[source].get('behavior', {}).get('extends_chain', [])


def predicate(item_db, source, target, color=0, bag=False, target_entry=None, runtime=None):
    method = 'canApplyEffect' if bag else ('canAffect', 'canAffect_secondary',
                                          'canAffect_tertiary', 'canAffect_lightning')[color]
    owner, code = _find_method_code(item_db, source, method)
    if not code:
        if bag and owner == 'Bag':
            return False
        if not bag and color == 0:
            t_types = item_db[target].get('types', [])
            if owner == 'Food':
                return ('food' in t_types) and (source != target)
            if owner == 'Potion':
                return 'potion' in t_types
            if owner == 'Card':
                # A placed card additionally needs its deck and chain position.
                # Type compatibility alone cannot certify a live connection.
                return None if 'card' in t_types else False
            if owner == 'ChessPiece':
                return (('chesspiece' in t_types or 'chess_piece' in t_types)
                        and (('White' in source) != ('White' in target)))
            if owner == 'Goobert':
                return bool(item_db[target].get('can_activate'))
            if owner == 'Bow':
                return 'weapon' in t_types
            if owner == 'ForestFriend':
                return ('pet' in t_types) or ('food' in t_types)
        return None
    try:
        func = ast.parse(code).body[0]
        if len(func.body) != 1 or not isinstance(func.body[0], ast.Return):
            return None
        def visit(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
                return node.value
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in ('_item', 'ItemBook') and node.attr in DESCRIPTOR_ALIASES:
                    return DESCRIPTOR_ALIASES[node.attr]
                enums = {'Rarity': {'Common': 0, 'Rare': 1, 'Epic': 2, 'Legendary': 3, 'Godly': 4, 'Unique': 5},
                         'Stack': {'Block': 1, 'Lucky': 2, 'Regeneration': 4, 'Vampirism': 8, 'Spikes': 16, 'Mana': 32,
                                   'Empower': 64, 'Heat': 128, 'Poison': 256, 'Blind': 512, 'Cold': 1024, 'Buff': 254, 'Debuff': 1792},
                         'Tag': {'Stone': 'stone', 'Dragon': 'dragon', 'Staff': 'staff', 'Lifesteal': 'lifesteal'}}
                return enums.get(node.value.id, {}).get(node.attr)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
                if isinstance(node.value.value, ast.Name) and node.value.value.id == 'Game' and node.value.attr == 'Classes_Full':
                    return CLASS_BITS.get(node.attr)
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                a, b = visit(node.left), visit(node.comparators[0])
                if a is None or b is None:
                    return None
                if isinstance(node.ops[0], ast.GtE):
                    return a >= b
                if isinstance(node.ops[0], ast.Gt):
                    return a > b
                if isinstance(node.ops[0], ast.Eq):
                    return a == b
                if isinstance(node.ops[0], ast.NotEq):
                    return a != b
                return None
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                v = visit(node.operand)
                return None if v is None else not v
            if isinstance(node, ast.BoolOp):
                vs = [visit(v) for v in node.values]
                if isinstance(node.op, ast.And):
                    return False if False in vs else (None if None in vs else True)
                return True if True in vs else (None if None in vs else False)
            if not isinstance(node, ast.Call):
                return None
            # Handle _item._behavior_call("isLamp", item) in Buy the Holy Light
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == '_item' and node.func.attr == '_behavior_call'
                    and len(node.args) == 2 and visit(node.args[0]) == 'isLamp'):
                return target in ('Oil Lamp', 'Djinn Lamp')
            # Handle _item._behavior_super('canAffect', 'SubClass')(item)
            if (isinstance(node.func, ast.Call) and isinstance(node.func.func, ast.Attribute)
                    and isinstance(node.func.func.value, ast.Name) and node.func.func.value.id == '_item'
                    and node.func.func.attr == '_behavior_super' and len(node.func.args) == 2):
                sup_method = visit(node.func.args[0])
                sub_cls = visit(node.func.args[1])
                if sup_method == method and isinstance(sub_cls, str):
                    _, sup_code = _find_method_code(item_db, source, method, start_after=sub_cls)
                    if sup_code:
                        sup_fn = ast.parse(sup_code).body[0]
                        if len(sup_fn.body) == 1 and isinstance(sup_fn.body[0], ast.Return):
                            return visit(sup_fn.body[0].value)
                return None
            if not isinstance(node.func, ast.Attribute):
                return None
            # Handle item.descriptor.isRangedWeapon() / item.descriptor.isMeleeWeapon()
            if (isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id in ('item', 'toItem') and node.func.value.attr == 'descriptor'):
                t_types = item_db[target].get('types', [])
                if node.func.attr == 'isRangedWeapon' and not node.args:
                    return 'ranged' in t_types and 'weapon' in t_types
                if node.func.attr == 'isMeleeWeapon' and not node.args:
                    return 'melee' in t_types and 'weapon' in t_types
                return None
            if not isinstance(node.func.value, ast.Name) or node.func.value.id not in ('item', 'toItem'):
                return None
            data = item_db[target]; method_name = node.func.attr
            canonical = {'has_type': 'hasType', 'has_cooldown': 'hasCooldown', 'can_activate': 'canActivate',
                         'can_damage': 'canDamage', 'is_bag': 'isBag', 'is_weapon': 'isWeapon',
                         'can_be_empowered': 'canBeEmpowered', 'can_heal_or_lifesteal': 'canHealOrLifesteal',
                         'gains_stack': 'gainsStack', 'uses_stack': 'usesStack', 'removes_stack': 'removesStack',
                         'gains_buffs': 'gainsBuffs', 'uses_buffs': 'usesBuffs', 'inflicts_debuffs': 'inflictsDebuffs',
                         'is_class_item': 'isClassItem', 'get_rarity': 'getRarity', 'can_block': 'canBlock',
                         'has_startof_battle': 'hasStartofBattle', 'can_modify_chance': 'canModifyChance',
                         'reacts_to_charges': 'reactsToCharges', 'has_inventory_duration': 'hasInventoryDuration',
                         'is_crafted': 'isCrafted', 'has_tag': 'hasTag', 'is_a': 'isA', 'has_script': 'hasScript'}
            original = canonical.get(method_name, method_name)
            _, override = _find_method_code(item_db, target, original)
            if override:
                body = ast.parse(override).body[0].body
                if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant):
                    return body[0].value.value
                # Per-instance trigger lists, gem mode and direction cannot be
                # inferred from an item name. Inherited base formulas are not
                # a substitute for an override.
                return None
            t_chain = data.get('behavior', {}).get('extends_chain', [])
            if 'Gem' in t_chain and original == 'hasCooldown':
                return None
            if 'Gem' in t_chain and original == 'canModifyChance':
                return False
            dependencies = {'canDamage': ('getBaseMinDamage', 'hasTag'),
                            'canBeEmpowered': ('canDamage', 'getBaseMinDamage', 'hasTag', 'isWeapon'),
                            'canBlock': ('getBlock',),
                            'canModifyChance': ('getBaseChance',)}
            if any(_find_method_code(item_db, target, name)[1] is not None for name in dependencies.get(original, ())):
                return None
            # Pure descriptor queries copied from oracle/Items/Item.gd and
            # ItemDescriptor.gd. Never use approximate engine.Item inference.
            if method_name in ('gains_stack', 'gainsStack', 'uses_stack', 'usesStack', 'removes_stack', 'removesStack') and len(node.args) == 1:
                bit = visit(node.args[0])
                field = 'gained_stacks' if method_name.startswith('gain') else 'used_stacks' if method_name.startswith('use') else 'removed_stacks'
                return bool(int(data.get(field, 0)) & bit) if bit is not None else None
            if method_name == 'has_method' and len(node.args) == 1:
                name = visit(node.args[0])
                if name != 'emitCharge':
                    return None
                return _has_any_method(item_db, target, ('emitCharge', 'emit_charge'))
            if method_name in ('has_type', 'hasType') and len(node.args) == 1:
                arg = node.args[0]
                if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id == 'Type':
                    return _type_name(arg.attr) in data.get('types', [])
            if method_name in ('has_tag', 'hasTag') and len(node.args) == 1:
                tag = visit(node.args[0])
                if isinstance(tag, str):
                    return tag in [t.lower() for t in data.get('tags', [])]
                return None
            if method_name in ('is_a', 'isA') and len(node.args) == 1:
                descr_name = visit(node.args[0])
                if isinstance(descr_name, str):
                    return target == descr_name
                return None
            if method_name in ('has_script', 'hasScript') and len(node.args) == 1:
                scr = visit(node.args[0])
                if isinstance(scr, str):
                    return data.get('script') == f'{scr}.gd' or scr in t_chain
                return None
            if method_name in ('is_class_item', 'isClassItem') and len(node.args) == 1:
                c_bit = visit(node.args[0])
                if isinstance(c_bit, int):
                    classes = int(data.get('classes') or 0)
                    return classes not in (0, 127) and bool(classes & (1 << c_bit))
                return None
            if node.args or node.keywords:
                return None
            if method_name in ('can_activate', 'canActivate'):
                return bool(data.get('can_activate'))
            if method_name in ('has_cooldown', 'hasCooldown'):
                return float(data.get('cd', 0)) != 0
            if method_name in ('is_bag', 'isBag'):
                return 'bag' in data.get('types', [])
            if method_name in ('is_weapon', 'isWeapon'):
                return 'weapon' in data.get('types', [])
            if method_name in ('can_damage', 'canDamage', 'can_be_empowered', 'canBeEmpowered'):
                damage = float(data.get('min_dam', 0)) > 0 or 'lifesteal' in data.get('tags', [])
                return damage and ('weapon' in data.get('types', []) if 'mpower' in method_name else True)
            if method_name in ('can_heal_or_lifesteal', 'canHealOrLifesteal'):
                params = {k.split('_', 1)[0] for k in data.get('named_params', {})}
                return 'heal' in params or 'lifesteal' in params
            if method_name in ('is_class_item', 'isClassItem'):
                return int(data.get('classes') or 0) not in (0, 127)
            if method_name == 'isNeutral':
                return int(data.get('classes') or 0) == 127
            if method_name in ('get_rarity', 'getRarity'):
                return {'Common': 0, 'Rare': 1, 'Epic': 2, 'Legendary': 3, 'Godly': 4, 'Unique': 5}.get(data.get('rarity'))
            if method_name in ('gains_buffs', 'gainsBuffs'):
                return bool(int(data.get('gained_stacks') or 0) & 254)
            if method_name in ('uses_buffs', 'usesBuffs'):
                return bool(int(data.get('used_stacks') or 0) & 254)
            if method_name in ('inflicts_debuffs', 'inflictsDebuffs'):
                return bool(int(data.get('gained_stacks') or 0) & 1792)
            if method_name in ('can_block', 'canBlock'):
                return float(data.get('block') or 0) > 0
            if method_name in ('can_modify_chance', 'canModifyChance'):
                raw = str(data.get('csv_chance') or '0').split(':', 1)[0].strip()
                try:
                    return float(raw or 0) > 0
                except ValueError:
                    return False
            if method_name in ('has_startof_battle', 'hasStartofBattle'):
                return _has_any_method(item_db, target, ('onCombatStart',))
            if method_name in ('reacts_to_charges', 'reactsToCharges'):
                return _has_any_method(item_db, target, ('onChargeReceived', 'onChargeLeft'))
            if method_name in ('has_attack_effect', 'hasAttackEffect'):
                return _has_any_method(item_db, target, ('onPreDealDamage_early', 'onPreDealDamage_late', 'onDealtDamage'))
            if method_name in ('hasInventoryDuration', 'has_inventory_duration'):
                params = {k.split('_', 1)[0] for k in data.get('named_params', {})}
                return 'dur' in params
            if method_name in ('is_crafted', 'isCrafted'):
                if target_entry is not None and 'crafted' in target_entry:
                    return bool(target_entry['crafted'])
                if runtime is not None:
                    descr = runtime.get('items', {}).get(target, {}).get('descr', {})
                    return bool(descr.get('originatingRecipes'))
                return None
            return None
        return visit(func.body[0].value)
    except (SyntaxError, IndexError, TypeError, ValueError):
        return None

