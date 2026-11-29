"""Explicit per-turn instance intents, checked against original recipe objects."""
from collections import Counter


def uid(entry):return entry.get('instance_id') or entry.get('_shop_uid')


def normalize(groups):
    result=[];seen=set()
    for group in groups or ():
        center=group['center_uid'];parts=list(group['ingredient_uids']);members=[center]+parts
        if not parts or any(not isinstance(u,str) or not u for u in members):raise ValueError('Fusion needs center and ingredient instance UIDs')
        if len(set(members))!=len(members) or seen.intersection(members):raise ValueError('Fusion groups must use distinct instances')
        seen.update(members);result.append(dict(center_uid=center,ingredient_uids=parts))
    return result


def match_original(center,ingredients):
    """Bipartite matching, including repeated bodies, type ingredients and catalysts."""
    for recipe in center.getRecipes():
        if len(recipe.ingredients)!=len(ingredients):continue
        def match(index,remaining):
            if index==len(recipe.ingredients):return []
            for j,other in enumerate(remaining):
                if recipe.fitsIngredient(other,recipe.ingredients[index]):
                    tail=match(index+1,remaining[:j]+remaining[j+1:])
                    if tail is not None:return [other]+tail
            return None
        ordered=match(0,list(ingredients))
        if ordered is not None:return recipe,ordered
    return None


def objects(rt):
    return {i.entry['_shop_uid']:i for i in rt.inventory.getItemsAndGems()+rt.storage.getItemsAndGems()}


def explicit_plans(rt):
    """Never let automatic matching choose a different recipe or a duplicate body."""
    rows=objects(rt);plans=[]
    for group in normalize(rt.env.active_fusions):
        members=[group['center_uid']]+group['ingredient_uids']
        if any(u not in rows for u in members):continue
        center=rows[members[0]];parts=[rows[u] for u in members[1:]]
        if any(i.entry.get('fusion_locked',True) for i in [center]+parts):continue
        found=match_original(center,parts)
        if found is None:continue
        recipe,ordered=found;neighbors=center.getCraftableNeighbors()
        if any(other not in neighbors for other in ordered):continue
        for other in ordered:rt.crafting.addIngredient(center,recipe,other)
        plans.append(dict(base=members[0],ingredients=[i.entry['_shop_uid'] for i in ordered],recipe=recipe,
                          priority=0 if center.isGem() else 1 if any(i.isGem() for i in ordered) else 2))
    return sorted(plans,key=lambda p:p['priority'])
