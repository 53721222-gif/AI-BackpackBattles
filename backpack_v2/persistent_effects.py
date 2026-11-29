"""Resolve original persistent effect transport before placement/native packing.

Capability discovery uses original script methods, not item/build identifiers.
The packed combat API already accepts effect records, so its ABI is unchanged.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

from backpack_v2.shop_catalog import shop_catalog
from backpack_v2.shop_scripts import ACTIVE, compiled_scripts
from backpack_v2.shop_runtime import BitStream,GameBinding,setup_bindings


@lru_cache(maxsize=1)
def codecs():
    registry,_,_=compiled_scripts();setup_bindings()
    nested={cls for cls in registry.namespace.values() if isinstance(cls,type)
            and callable(getattr(cls,'setFromEncoded',None)) and callable(getattr(cls,'pushEncoded',None))}
    result={}
    for key,info in shop_catalog().runtime['items'].items():
        cls=registry.classes.get(info['script'].replace('res://gd_core_items/','res://Items/'))
        if cls is not None and callable(getattr(cls,'getDataPersistentBits',None)):
            count=int(info['descr']['namedParams']['effects'])
            probe=object.__new__(cls);probe.numEffects=count
            if probe.getDataPersistentBits()!=count*6 or len(nested)!=1:
                raise ValueError('Unrecognized persistent effect transport schema')
            result[key]=(count,next(iter(nested)))
    return result


@lru_cache(maxsize=32768)
def decode(key,encoded):
    if key not in codecs():raise ValueError('Persistent data has no supported source capability: '+key)
    count,cls=codecs()[key];stream=BitStream()
    if not stream.fromGodotString(encoded) or stream.last_bit!=count*6:
        raise ValueError('Malformed persistent effect payload')
    token=ACTIVE.set(SimpleNamespace(game=SimpleNamespace(EventType=GameBinding.EventType)))
    try:
        result=[]
        for _ in range(count):
            effect=cls();effect.setFromEncoded(stream)
            if not 0<=effect.triggerType<4 or not GameBinding.EventType.Lucky<=effect.stackType<=GameBinding.EventType.Cold:
                raise ValueError('Invalid persistent effect value')
            result.append((effect.triggerType,effect.stackType))
        return tuple(result)
    finally:ACTIVE.reset(token)


def resolve_board(board):
    changed=False;out=dict(board)
    for field in ('items','storage'):
        rows=[]
        for entry in board.get(field,[]):
            if entry.get('pd') is not None:
                expected=[dict(triggerType=t,stackType=s) for t,s in decode(entry['id'],entry['pd'])]
                if entry.get('effects') is not None and entry['effects']!=expected:
                    raise ValueError('Persistent payload and combat effects disagree')
                if entry.get('effects') is None:
                    entry=dict(entry,effects=expected);changed=True
            rows.append(entry)
        out[field]=rows
    return out if changed else board
