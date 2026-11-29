"""The same ordered augmenting-path matcher, with indexed candidate tokens."""
from functools import lru_cache
from collections import OrderedDict
_STOCK=OrderedDict()
def signature(stock):
    key=id(stock);cached=_STOCK.get(key)
    if cached is not None and cached[0] is stock:return cached[1]
    result=tuple((t['key'],tuple(sorted(t['types']))) for t in stock);_STOCK[key]=(stock,result)
    if len(_STOCK)>16:_STOCK.popitem(last=False)
    return result
@lru_cache(maxsize=512)
def index(sig):
    keys={};types={}
    for j,(key,ts) in enumerate(sig):
        keys.setdefault(key,[]).append(j)
        for t in ts:types.setdefault(t,[]).append(j)
    return keys,types
@lru_cache(maxsize=4096)
def matched(parts,sig):
    keys,types=index(sig);owners={}
    def assign(part,seen):
        key,ty=parts[part]
        for j in keys.get(key,()) if key else types.get(ty,()):
            if j in seen:continue
            seen.add(j)
            if j not in owners or assign(owners[j],seen):owners[j]=part;return True
        return False
    for i in sorted(range(len(parts)),key=lambda i:not bool(parts[i][0])):assign(i,set())
    return tuple((p,j) for j,p in owners.items())
def recipe_key(recipe):return tuple((p.get('key'),p.get('type')) for p in recipe['parts'])
def match_recipe(recipe,stock):return dict(matched(recipe_key(recipe),signature(stock)))
def appended(recipe,stock,token):return dict(matched(recipe_key(recipe),signature(stock)+((token['key'],tuple(sorted(token['types']))),)))
