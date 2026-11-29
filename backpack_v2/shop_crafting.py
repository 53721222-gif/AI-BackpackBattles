"""Bindings for the original recipe matcher and crafting manager."""
from backpack_v2.shop_runtime import Descriptor,ScriptItem


class RecipeBinding:
    def __init__(self):
        self.baseItem=None;self.ingredients=[];self.catalyst=[];self.fusedItem=None;self.allIngredients=[]


class CraftingBinding:
    def __init__(self,rt):
        self.rt=rt;self.itemsAvailablePending=[];self.itemsRemovedPending=[];self.updatePending=False
        self.listeners=[]
    def connect(self,event,target,method,*args):
        row=(event,target,method)
        if row not in self.listeners:self.listeners.append(row)
    def emit_signal(self,event):
        for name,target,method in self.listeners:
            if name==event:getattr(target,method)()
    def resolve(self):
        self.itemsAvailablePending=self.rt.inventory.getItemsAndGems()
        # Synchronous equivalent of removing/reinserting a layout in this order.
        for item in self.itemsAvailablePending:
            item.bondedBaseItem=None;item.bondedIngredients=[];item.curRecipe=None;item.bound=False
        # ready callbacks register these original custom-crafting handlers.
        for item in self.rt.inventory.getItems():
            if item.has_method('onRecipesUpdated'):self.connect('recipes_updated',item,'onRecipesUpdated')
            elif item.has_method('findBondsWithAffectedItems') and getattr(type(item),'onFusingFinished',None) is not getattr(ScriptItem,'onFusingFinished',None):
                self.connect('recipes_updated',item,'findBondsWithAffectedItems')
        if hasattr(self,'_explicit'):del self._explicit
        if getattr(self.rt.env,'active_fusions',None):
            from backpack_v2.fusion_protocol import explicit_plans
            self._explicit=explicit_plans(self.rt)
        else:self.updateRecipes()
    def plans(self):
        if hasattr(self,"_explicit"):return list(self._explicit)
        plans=[]
        for item in self.rt.inventory.getItemsAndGems():
            ready=item.readyToFuse() if item.has_method('readyToFuse') else bool(item.curRecipe and item.isRecipeFinished())
            if not ready or any(i.entry.get('fusion_locked',True) for i in [item]+list(item.bondedIngredients)):continue
            plans.append(dict(base=item.entry['_shop_uid'],ingredients=[i.entry['_shop_uid'] for i in item.bondedIngredients],
                              recipe=item.curRecipe,priority=0 if item.isGem() else 1 if any(i.isGem() for i in item.bondedIngredients) else 2))
        return sorted(plans,key=lambda p:p['priority'])


def plan_record(plan):
    recipe=plan['recipe']
    return dict(base=plan['base'],ingredients=list(plan['ingredients']),priority=plan['priority'],
                fused=recipe.fusedItem.key if recipe else None)


def _remove(rt,item,*,return_gems=False):
    if return_gems:
        for value in item.entry.get('gems',[]):
            if value:rt.store(rt.item(rt.env._entry(value),ScriptItem.Owner.PlayerStorageBox))
        item.entry['gems']=[]
    socket=getattr(item,'socket',None) if item.isGem() else None
    if socket:
        socket.getItem().entry['gems'][socket.index]=None
    else:rt.remove(item)


def finish_plan(rt,plan):
    """Recipe.fuse's inventory/gem operations, independent of UI animations."""
    from backpack_v2.gems import socket_catalog
    base=rt.objects[plan['base']];bonds=[rt.objects[u] for u in plan['ingredients']]
    recipe=plan['recipe']
    if recipe is None:
        base.onFusingFinished(bonds)
        return
    consumed=[base];catalysts=[]
    for other in bonds:
        if recipe.isNeighborCatalyst(other):
            catalysts.append(other);other.bound=False;other.bondedBaseItem=None;other.fusing=False
            socket=getattr(other,'socket',None) if other.isGem() else None
            if socket and socket.getItem() is base:
                socket.getItem().entry['gems'][socket.index]=None
                rt.store(rt.item(rt.env._entry(other.entry['id']),ScriptItem.Owner.PlayerStorageBox))
        else:consumed.append(other)
    # Remove gem ingredients before collecting non-consumed gems of their hosts.
    for other in consumed[1:]:
        if other.isGem():_remove(rt,other)
    gems=[g for other in consumed if not other.isGem() for g in other.entry.get('gems',[]) if g]
    base_socket=getattr(base,'socket',None) if base.isGem() else None
    base_at=base.entry.get('at');base_rotation=base.entry.get('r',0)
    generate=base.allowGeneratingFusionItem() if base.has_method('allowGeneratingFusionItem') else True
    made=None
    if generate:
        key=recipe.fusedItem.key;entry=rt.env._entry(key)
        if not recipe.fusedItem.isGem():entry['crafted']=True
        counts=socket_catalog()[1]
        # Bags are stored by the original recipe path; their old gems go loose.
        limit=0 if recipe.fusedItem.isBag() else counts.get(key,0)
        entry['gems']=gems[:limit]
        for gem in gems[limit:]:rt.store(rt.item(rt.env._entry(gem),ScriptItem.Owner.PlayerStorageBox))
        made=rt.item(entry,ScriptItem.Owner.PlayerStorageBox)
        for other in consumed:
            if not other.isGem():other.entry['gems']=[]
        # Non-base gem ingredients were already removed before collecting
        # transferable host gems. Removing them again after their host has
        # gone would dereference a deleted socket host.
        for other in consumed:
            if other is base or not other.isGem():_remove(rt,other)
        if base_socket:
            if not recipe.fusedItem.isGem():raise ValueError('A socket recipe cannot produce non-gem equipment')
            base_socket.getItem().entry['gems'][base_socket.index]=key
        else:
            rt.store(made)
            if not recipe.fusedItem.isBag() and base_at is not None:
                if rt.env._place_fused(made.entry,base_at,base_rotation,made):made.addToInventory(rt.inventory,made.occupiedCells,False)
        if made.has_method('onCraftedFrom'):made.onCraftedFrom(base,bonds)
        # Original item_crafted listeners (for example generators) are generic
        # event callbacks; the event payload is the fused descriptor.
        rt.game.emit_signal('item_crafted',recipe.fusedItem)
    else:
        for other in consumed:_remove(rt,other,return_gems=True)
    base.curRecipe=None;base.bondedIngredients=[];base.fusing=False
    rt.env.ledger.append(dict(round=rt.env.progress.round,event='fusion',base=base.entry['id'],
                              ingredients=[b.entry['id'] for b in bonds],
                              catalysts=[b.entry['id'] for b in catalysts],fused=recipe.fusedItem.key,generated=generate))


def apply_plans(rt,plans):
    for plan in plans:
        rt.current_fusion=plan
        rt.objects[plan['base']].finishFusing()
    rt.current_fusion=None


def consume_raw_bonds(rt,bonds):
    for other in bonds:_remove(rt,other,return_gems=True)
