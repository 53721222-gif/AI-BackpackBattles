"""Headless bindings for original shop behavior; no build-selection policy."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import re
import math

from gd_core_py import _rt
from backpack_v2.shop_scripts import ACTIVE, Presentation, compiled_scripts,scene_fields,item_scene
from backpack_v2.gems import gem_id,socket_catalog


@lru_cache(maxsize=None)
def original_constant(path,key):
    from backpack_v2.shop_catalog import ROOT,constant
    return constant((ROOT/'oracle'/path).read_text(),key)


@lru_cache(maxsize=None)
def original_aliases(path):
    from backpack_v2.shop_catalog import ROOT
    return dict(re.findall(r'(\w+)\s*(?::=|=)\s*(?:ItemBook\.)?getDescriptor\("([^"]+)"\)',(ROOT/'oracle'/path).read_text()))


class Descriptor:
    def __init__(self, runtime, key):
        self.rt=runtime;self.identifier=key;self.key=key
        self.raw=runtime.env.catalog.raw[key];self.data=runtime.env.catalog.runtime['items'][key]['descr']
        self.info=runtime.env.catalog.items[key]
        self.itemIndex=int(self.raw['id'])
        self.price=self.info.price;self.rarity=self.info.rarity
        flag=self.raw['shop']
        class_part=flag.split('>',1)[0].split(' ',1)[0]
        self.classes=127 if flag in ('','unique','special') else 0 if flag=='no' else sum(
            self.StuffedClasses[name] for name in class_part.split(','))
        self.types=list(self.data['types'])
        self.startsSubclass=self.info.subclass;self.earliestRound=self.info.earliest;self.latestRound=self.info.latest
        self.shopChance=float((self.raw.get('shopChance') or '0').split(':')[0])
        self.randomUniquePool=self.raw['shop']=='unique'
        flag=self.raw['shop']
        self.shopItem=flag=='' or flag in runtime.env.catalog.classes
        self.requiredItem=None
        self.originatingRecipes=[];self.recipes=[];self.recipesAsIngredient=[];self.recipeTree=None
        self.baseIngredients=None
        self.releaseState=self.ReleaseState.Unreleased if self.raw['demo']=='nooo' else self.ReleaseState.Full if self.raw['demo']=='no' else self.ReleaseState.Demo
    def __deepcopy__(self,memo):return self
    def __getattr__(self,key):
        if key in self.data:return self.data[key]
        raise AttributeError(f'{self.key}: descriptor {key}')
    @property
    def gateItem(self):return self.rt.book.getDescriptor(self.info.gate) if self.info.gate else None
    @property
    def gatedItems(self):return [d for d in self.rt.book.descriptorList if d.info.gate==self.key]
    def getP(self,key):return self.data['params'][key] if isinstance(key,int) else self.data['namedParams'][key]
    def getPrice(self):return self.price
    def getName(self):return self.key
    def getRarity(self):return self.rarity
    def getSellPrice(self):return math.ceil(self.price*.5)
    getSalePrice=getSellPrice
    def getWeight(self):return self.info.weight
    def getThreshold(self):return self.info.threshold
    def getThresholdWeight(self,counts):
        delta=counts.get(self,0)-self.info.threshold
        return 1. if delta<0 else .4 if delta==0 else .2 if delta==1 else .1 if delta==2 else .02
    def hasType(self,t):return t in self.types
    def isReleased(self):return True
    def isBag(self):return 'bag' in self.info.types
    def isWeapon(self):return 'weapon' in self.info.types
    def isGem(self):return 'gem' in self.info.types
    def isStartingWeapon(self):return self.isWeapon() and self.key not in self.rt.env.catalog.starting_weapon_excluded
    def isCraftedItem(self):return self.key in self.rt.env.catalog.crafted
    def isGatedItem(self):return bool(self.info.gate)
    def isTreasure(self):return self.randomUniquePool
    def isSubclassItem(self):return bool(self.startsSubclass)
    def isNeutral(self):return self.classes==127
    def isShopItem(self):return self.shopItem or (not self.isCraftedItem() and not self.isGatedItem())
    def canOnlyExistOnce(self):return self.info.singular
    def isTransient(self):return 'Transient' in self.raw['tags'].split(',')
    def isAvailableFor(self,cls):return bool(self.classes&(1<<cls))
    isAvailableForStuffed=lambda self,mask:bool(self.classes&mask)
    @staticmethod
    def stuffClassIndex(value):return 1<<value


class RuleCounter:
    def __init__(self):self.dict={}
    def empty(self):return not self.dict
    def fromCounter(self,other):self.dict=dict(other.dict);return self
    def add(self,key,amount=1):self.dict[key]=self.dict.get(key,0)+amount
    def remove(self,key,amount=1):
        value=self.dict.get(key,0)-amount
        if value>0:self.dict[key]=value
        else:self.dict.pop(key,None)
    def has(self,key):return key in self.dict
    def __contains__(self,key):return key in self.dict
    def __iter__(self):return iter(self.dict)
    def get(self,key):return self.dict.get(key,0)
    def countAll(self):return sum(self.dict.values())
    def addCounter(self,other):
        for k,v in other.dict.items():self.add(k,v)
    def removeCounter(self,other):
        for k,v in other.dict.items():self.remove(k,v)


class WeightedBag:
    def __init__(self):self.weights=[]
    @classmethod
    def new(cls):return cls()
    def prepare(self,weights):self.weights=list(weights)
    def roll(self):return ACTIVE.get().weighted(list(range(len(self.weights))),self.weights)
    def rollOnce(self,weights):self.prepare(weights);return self.roll()


class ItemPool:
    def __init__(self):self.pool=[];self.topIndex=-1;self.sellPrice=False;self.deleteAfterDraw=False
    @classmethod
    def new(cls):return cls()
    def resetPool(self):self.pool.clear()
    def addItem(self,item):
        if item.isReleased():self.pool.append(item)
    def sortItems(self):self.pool.sort(key=lambda d:d.price);self.resetPrice()
    def resetPrice(self):self.topIndex=len(self.pool)-1
    def setPrice(self,price):
        while self.topIndex>0:
            item=self.pool[self.topIndex]
            if (item.getSellPrice() if self.sellPrice else item.price)<=int(price):break
            self.topIndex-=1
    def removeItem(self,index):
        self.pool.pop(index)
        if index<=self.topIndex:self.topIndex-=1
    def getItem(self,index):
        item=self.pool[index]
        if self.deleteAfterDraw or item.canOnlyExistOnce():self.removeItem(index)
        rt=ACTIVE.get()
        if item in rt.book.spiritCompanionDescriptors and not rt.book.isItemOwned(rt.book.spiritBellsDescriptor):
            for other in rt.book.spiritCompanionDescriptors:
                if other in self.pool:self.removeItem(self.pool.index(other))
        return item
    def getRandomItem(self):return self.getItem(ACTIVE.get().env.rng.randint(0,self.topIndex))
    def getRandomItemWithinQuantile(self,q):return self.getItem(ACTIVE.get().env.rng.randint(int(self.topIndex*q),self.topIndex))
    def getRandomItemTopHeavy(self,chance=.9,quantile=.5):
        return self.getRandomItemWithinQuantile(quantile) if ACTIVE.get().util.flip(chance) else self.getRandomItem()


class CombatInitializer:
    """Original Weapon creates its damage source at ready; combat is native."""
    def setItem(self,item):self.item=item;return self
    def unsetFlag(self,*args):pass
    def init(self,*args):return self


class BitStream:
    """Original six-bit text transport for data, with no item-specific codec."""
    def __init__(self):self.bits=[];self.currentBit=0;self.last_bit=0
    def pushBitsize(self,value,size):
        for bit in range(int(size)-1,-1,-1):self.bits.append((int(value)>>bit)&1)
        self.last_bit=len(self.bits)
    def push(self,value,rangeMax):self.pushBitsize(value,math.ceil(math.log2(rangeMax)))
    def pullBitsize(self,size):
        if self.currentBit+int(size)>self.last_bit:return -1
        result=0
        for _ in range(int(size)):
            result=(result<<1)+self.bits[self.currentBit];self.currentBit+=1
        return result
    def pull(self,rangeMax):return self.pullBitsize(math.ceil(math.log2(rangeMax)))
    def toGodotString(self):
        from backpack_v2.shop_catalog import constant,ROOT
        offset=constant((ROOT/'oracle/Utility/BitStream.gd').read_text(),'BASE64OFFSET')
        bits=''.join(map(str,self.bits));bits+='0'*((-len(bits))%6)
        return ''.join(chr(int(bits[i:i+6],2)+offset) for i in range(0,len(bits),6))
    def fromGodotString(self,value):
        from backpack_v2.shop_catalog import constant,ROOT
        offset=constant((ROOT/'oracle/Utility/BitStream.gd').read_text(),'BASE64OFFSET')
        for ch in value:
            v=ord(ch)-offset
            if not 0<=v<64:return False
            self.pushBitsize(v,6)
        return True


class ScriptItem:
    """Economic surface of Item.gd; combat remains in the frozen C++ engine."""
    resource_path='res://Items/Item.gd'
    def _init_fields(self): pass
    def __init__(self,rt,entry,owner=None):
        self.rt=rt;self.entry=entry;self.descriptor=rt.book.getDescriptor(entry['id'])
        self.inventory=rt.inventory;self.ownerType=owner if owner is not None else self.Owner.PlayerInventory
        self.name=entry['id'];self.pooled=False;self.wasJustCrafted=entry.get('crafted',False)
        self.bondedBaseItem=None;self.bondedIngredients=[];self.curRecipe=None
        self.dynamicTypes={};self.bound=False;self.locked=entry.get("fusion_locked",True);self.fusing=False;self.bondVisuals=[];self.placedByPlayer=True
        self.global_position=_rt.Vector2(0,0);self.sprite=Presentation();self.animation=Presentation()
        self.rotation=0.;self.rotation_degrees=0.
        self.ctx=SimpleNamespace(util=rt.util,rng=rt.util.rng)
        self._init_fields()
    def __deepcopy__(self,memo):return self
    def __getattr__(self,key):
        if key.startswith('getP') and key[4:].isdigit():return lambda:self.descriptor.data['params'][int(key[4:])-1]
        # These are presentation objects declared in the original Item base.
        if key in ('statDisplayOverrides','itemMetrics'):return [0]*64
        if key in ('damageSource','specificDragParticles','clickArea','shadow','shadows','cooldown','damageLabel','collisionShape','scaleTween','tooltip','polygons'):
            return Presentation()
        try:return original_constant('Items/Item.gd',key)
        except (ValueError,SyntaxError):pass
        raise AttributeError(f'{self.entry["id"]}: shop API/field {key}')
    def getP(self,key):return self.descriptor.getP(key)
    getP_m=getP
    def getShopChance(self):return self.descriptor.shopChance
    def canActivate(self):return self.descriptor.canActivate
    def rollShopChance(self,shopChance=None):return self.rt.util.flipPercent(self.getShopChance() if shopChance is None else shopChance)
    def isA(self,descr):return self.descriptor is descr
    def getTypes(self):return list(self.dynamicTypes)+list(self.descriptor.types)
    def hasType(self,t):return self.descriptor.hasType(t) or t in self.dynamicTypes
    def hasDynamicType(self,t,byItem):return byItem.get_instance_id() in self.dynamicTypes.get(t,[])
    def addDynamicType(self,t,byItem):
        if self.descriptor.hasType(t):return
        self.dynamicTypes.setdefault(t,[]).append(byItem.get_instance_id())
        if len(self.dynamicTypes[t])==1 and self.placed:self.inventory.onItemTypeChanged(self)
    def removeDynamicType(self,t,byItem):
        if not self.hasDynamicType(t,byItem):return
        self.dynamicTypes[t].remove(byItem.get_instance_id())
        if not self.dynamicTypes[t]:
            del self.dynamicTypes[t]
            if self.placed:self.inventory.onItemTypeChanged(self)
    def getDescriptor(self):return self.descriptor
    def getRecipeDescriptor(self):return self.descriptor
    def getName(self):return self.descriptor.identifier
    def getPrice(self):return self.descriptor.price
    def getSellPrice(self):return self.descriptor.getSellPrice()
    def getSalePrice(self):return self.descriptor.getSalePrice()
    def getSalesMultiplier(self):return 1.
    def getRarity(self):return self.descriptor.rarity
    def isBag(self):return self.descriptor.isBag()
    def isGem(self):return self.descriptor.isGem()
    def isWeapon(self):return self.descriptor.isWeapon()
    def isTreasure(self):return self.descriptor.isTreasure()
    def isSubclassItem(self):return self.descriptor.isSubclassItem()
    def isCrafted(self):return self.descriptor.isCraftedItem()
    def isClassItem(self):return self.descriptor.classes!=127
    def isOwnable(self):return self.ownerType in (self.Owner.Shop,self.Owner.PlayerInventory,self.Owner.PlayerStorageBox)
    def isOwnedByOpponent(self):return self.ownerType==self.Owner.Opponent
    @property
    def placed(self):return 'at' in self.entry and self.ownerType==self.Owner.PlayerInventory
    def getBaseCooldown(self):return self.descriptor.data.get('cd',0)
    def getBaseStaminaCost(self):return self.descriptor.staminaCost
    def getBaseCooldownIndex(self,index):return self.getBaseCooldown() if index==0 else self.descriptor.data['extraCds'][index-1]
    @property
    def occupiedCells(self):
        from simulator.gd_core_engine import _place_of
        row,col=self.entry.get('at',[0,0]);rot=self.entry.get('r',0)
        return [_rt.Vector2(*c) for c in _place_of(self.rt.env.catalog.runtime,self.entry['id'],row,col,rot)['occupied']]
    def getData(self):return None
    def setData(self,data):pass
    def has_method(self,name):return callable(getattr(type(self),name,None))
    def call(self,name,*args):return getattr(self,name)(*args)
    def call_deferred(self,name,*args):self.rt.defer(self,name,args)
    def get_script(self):return type(self)
    def get_instance_id(self):return self.entry['_shop_uid']
    def get_parent(self):return Presentation()
    def get_node(self,*a):return Presentation()
    get_node_or_null=get_node
    def create_tween(self):return Presentation()
    def add_child(self,*a):pass
    def connect(self,*a):pass
    def disconnect(self,*a):pass
    def is_connected(self,*a):return False
    def emit_signal(self,*a):pass
    def activate(self,*a):pass
    miniActivate=activate
    def popIn(self,*a):pass
    def createGemParticles(self):pass
    def showCooldownSmooth(self,*a):pass
    def show(self):pass
    def hide(self):pass
    def setTexture(self,*a):pass
    def updateShadowTexture(self,*a):pass
    def deactivateDragParticles(self,*a):pass
    def prepareReplacement(self):pass
    def finishReplacement(self):pass
    def activateExtendedAffectedCells(self):self.extendedAffectedCellsActive=True
    def deactivateExtendedAffectedCells(self):self.extendedAffectedCellsActive=False
    def discard(self,*a):self.rt.remove(self)
    def pushToStorage(self,*a):self.rt.store(self)
    def addToStorageBox(self,*a):self.rt.store(self)
    def giveGold(self,amount):self.rt.env._gold(int(amount),'item_income')
    def giveMaxHealth(self,amount,*a):self.rt.env.base_health+=int(amount)
    def character(self):return self.rt.game.PLAYER
    def getAllInInventoryOfType(self,descr):return self.rt.book.getItemsInInventoryOfType(descr)
    def getInventory(self):return self.inventory
    def getEffectiveOwnerType(self):return self.ownerType
    def isInInventory(self):return self.ownerType==self.Owner.PlayerInventory
    def getTouchedBags(self):
        if self.isBag() or not self.placed:return []
        cells=self.occupiedCells
        return [i for i in self.inventory.getItems() if i.isBag() and any(c in cells for c in i.occupiedCells)]
    def getAffectedItems(self,color=0):
        from simulator.gd_core_engine import _place_of
        row,col=self.entry.get('at',[0,0]);rot=self.entry.get('r',0)
        places=_place_of(self.rt.env.catalog.runtime,self.entry['id'],row,col,rot)['affected']
        cells=[_rt.Vector2(*c) for c in places.get(str(color),places.get(color,[]))]
        predicate={0:'canAffect',1:'canAffect_secondary',2:'canAffect_tertiary',3:'canAffect_lightning'}.get(color,'canAffect')
        return [i for i in self.inventory.getItemsInCells(cells) if i is not self and self.has_method(predicate) and getattr(self,predicate)(i)]
    def getItemsInAffectedCells_cached(self,color=0):
        from simulator.gd_core_engine import _place_of
        row,col=self.entry.get('at',[0,0]);rot=self.entry.get('r',0)
        places=_place_of(self.rt.env.catalog.runtime,self.entry['id'],row,col,rot)['affected']
        cells=[_rt.Vector2(*c) for c in places.get(str(color),places.get(color,[]))]
        return [i for i in self.inventory.getItemsInCells(cells) if i is not self]
    def getNumAffectedItems(self,color=0):return len(self.getAffectedItems(color))
    def getAffectedItems_nocache(self,color=0):return self.getAffectedItems(color)
    def getItemsInside(self):return self.inventory.getItemsInCells(self.occupiedCells)
    def createBondVisual(self,*args):pass
    def updateBondVisuals(self):pass
    def showProgressLabel(self):pass
    def playBondAnimation(self):pass
    def playBondFailedAnimation(self):pass
    def breakBondVisual(self,*args):pass
    def getNumSockets(self):return socket_catalog()[1].get(self.entry['id'],0)
    def pushGemsToStorage(self):
        for gem in self.entry.get('gems',[]):
            if gem:self.rt.store(self.rt.item(self.rt.env._entry(gem),self.Owner.PlayerStorageBox))
        self.entry['gems']=[]
    def getCraftingOffset(self,direction):return _rt.Vector2(0,0)
    def getFaceDirection(self):return self.entry.get('r',0)//90
    faceDirection=property(getFaceDirection)
    def setFaceDirectionInstant(self,direction):self.entry['r']=90*int(direction)
    def moveTo(self,*args):pass
    def finishFusing(self):
        from backpack_v2.shop_crafting import finish_plan
        return finish_plan(self.rt,self.rt.current_fusion)
    def onFusingFinished(self,bonds):
        from backpack_v2.shop_crafting import consume_raw_bonds
        consume_raw_bonds(self.rt,bonds);self.fusing=False
    def addToInventory(self,inventory,cells,placedByPlayer):
        self.inventory=inventory;self.ownerType=self.Owner.PlayerInventory;self.placedByPlayer=placedByPlayer
        if self.has_method('onAddToInventory'):self.onAddToInventory()
    def onRemoveFromInventory(self):pass
    def onAddedToStorageBox(self):pass
    def onItemAdded(self,*args):pass
    def onItemRemoved(self,*args):pass
    def onCraftedFrom(self,base,ingredients):pass
    def getBlock(self):return self.descriptor.data.get('block',0)
    def hasCooldown(self):return self.descriptor.data.get('cd',0)>0
    def canDamage(self):return self.isWeapon()
    def canBlock(self):return self.getBlock()>0
    def getGemsNoNull(self):
        return [self.rt.item(g,owner=self.ownerType) for g in self.rt.gem_entries(self.entry)]
    def isBaseItem(self):return self.entry.get('_fusion_base',False)
    def isBoundAsIngredient(self):return self.entry.get('_fusion_ingredient',False)
    def shopEntered(self,craft):self.onShopEntered()
    @staticmethod
    def wasAddedToInventory(result):return result in (ScriptItem.DropResult.AddedToInventory,ScriptItem.DropResult.Hotswap)
    @staticmethod
    def wasBought(result):return ScriptItem.wasAddedToInventory(result) or result in (ScriptItem.DropResult.AddedToStorageBox,ScriptItem.DropResult.Socketed,ScriptItem.DropResult.SocketHotswap)
    def getShopPriority(self):return self.Priority.Normal
    def setState(self,state,*args):
        if self.has_method('onStateChanged'):self.onStateChanged(state)
    def onShopEntered(self):pass
    def onBought(self):pass
    def onSold(self):pass
    def onGateItemRoll(self):
        if self.rollShopChance():self.rt.shop.addGateItem(self)
    def placeGeneratedItem(self,item,cells):return self.rt.place_generated(item,cells)


class ShopRuntime:
    def __init__(self,env):
        compiled_scripts()
        setup_bindings()
        self.env=env;self.objects={};self.gems={};self.descriptors={}
        self.deferred=[]
        self.game=GameBinding(self);self.util=UtilBinding(self);self.custom=CustomBinding()
        from backpack_v2.shop_crafting import CraftingBinding
        self.crafting=CraftingBinding(self)
        self.inventory=InventoryBinding(self,False);self.storage=InventoryBinding(self,True)
        with self.active():self.book=BookBinding(self)
        self.shop=ShopBinding(self)
        self.game.PLAYER=ShopPlayerBinding(self)
        self.game.STORAGEBOX=self.storage;self.game.shopSceneNode=self.shop
        from backpack_v2.shop_trade import SellBinding
        with self.active():self.game.SELLBOX=SellBinding(self)
        with self.active():self.book.updateClass()
    @contextmanager
    def active(self):
        token=ACTIVE.set(self)
        try:yield self
        finally:ACTIVE.reset(token)
    def construct_type(self,key):
        name=key.removesuffix('.gd').split('/')[-1]
        if name in ('WeightedBag','ItemPool'):return {'WeightedBag':WeightedBag,'ItemPool':ItemPool}[name]
        raise LookupError('Unbound original economic type: '+key)
    def weighted(self,values,weights):return self.env._weighted(values,weights)
    def defer(self,target,name,args=(),delay=0.):self.deferred.append((float(delay),len(self.deferred),target,name,args))
    def flush_deferred(self):
        count=0
        while self.deferred:
            self.deferred.sort(key=lambda row:(row[0],row[1]))
            _,_,target,name,args=self.deferred.pop(0)
            getattr(target,name)(*args);count+=1
            if count>1000:raise RuntimeError('Original deferred shop event cycle')
    def shuffle(self,values):self.env.rng.shuffle(values);return values
    def item(self,entry,owner=None):
        uid=entry.get('_shop_uid')
        if uid is None:
            uid=self.env._new_uid();entry['_shop_uid']=uid
        if uid in self.objects:
            obj=self.objects[uid]
            if owner is not None and '_socket_host' not in entry:obj.ownerType=owner
            return obj
        if owner is None:
            owner=ScriptItem.Owner.PlayerStorageBox if entry in self.env.storage else ScriptItem.Owner.PlayerInventory
        registry,_,_=compiled_scripts()
        script=self.env.catalog.items[entry['id']].script.replace('res://gd_core_items/','res://Items/')
        from backpack_v2.shop_catalog import ROOT
        cls=ScriptItem if not (ROOT/'oracle'/script.removeprefix('res://')).exists() else registry.C(script)
        obj=cls(self,entry,owner);self.objects[uid]=obj
        for name,value in scene_fields(item_scene(entry['id'])).items():
            if name in registry.exports.get(script,set()):setattr(obj,name,value)
        data=getattr(self.env,'script_data',{}).get(uid)
        if data is None:
            for parent in reversed(cls.__mro__):
                ready=parent.__dict__.get('_ready')
                if ready:ready(obj)
            if entry.get('pd') and obj.has_method('getDataPersistentBits'):obj.setData(entry['pd'])
        else:
            for key,value in data.items():setattr(obj,key,self.decode(value))
        obj.locked=entry.get('fusion_locked',True)
        if '_socket_host' in entry:
            obj.socket=SocketBinding(self,entry['_socket_host'],entry['_socket_index']);obj.ownerType=ScriptItem.Owner.Socket
        return obj
    def encode(self,value):
        if isinstance(value,Descriptor):return {'$descriptor':value.key}
        if isinstance(value,ScriptItem):return {'$item':value.entry['_shop_uid']}
        if isinstance(value,Presentation):return {'$presentation':True}
        if isinstance(value,WeightedBag):return {'$weighted':value.weights}
        if isinstance(value,CombatInitializer):return {'$combat_initializer':True}
        if isinstance(value,ItemPool):return {'$pool':{k:self.encode(v) for k,v in vars(value).items()}}
        if isinstance(value,_rt.Vector2):return {'$vector':[value.x,value.y]}
        if isinstance(value,_rt.Color):return {'$color':[value.r,value.g,value.b,value.a]}
        if isinstance(value,_rt.GodotObject):return {'$object':type(value).__name__,'fields':{k:self.encode(v) for k,v in vars(value).items() if not k.startswith('_gd')}}
        if isinstance(value,list):return [self.encode(v) for v in value]
        if isinstance(value,tuple):return {'$tuple':[self.encode(v) for v in value]}
        if isinstance(value,dict):return {'$dict':[[self.encode(k),self.encode(v)] for k,v in value.items()]}
        if value is None or isinstance(value,(int,float,str,bool)):return value
        raise TypeError('Unserialized shop state type '+type(value).__name__)
    def decode(self,value):
        if isinstance(value,list):return [self.decode(v) for v in value]
        if not isinstance(value,dict):return value
        if '$descriptor' in value:return self.book.getDescriptor(value['$descriptor'])
        if '$presentation' in value:return Presentation()
        if '$weighted' in value:
            bag=WeightedBag();bag.prepare(value['$weighted']);return bag
        if '$combat_initializer' in value:return CombatInitializer()
        if '$pool' in value:
            pool=ItemPool()
            for k,v in value['$pool'].items():setattr(pool,k,self.decode(v))
            return pool
        if '$vector' in value:return _rt.Vector2(*value['$vector'])
        if '$color' in value:return _rt.Color(*value['$color'])
        if '$object' in value:
            registry,_,_=compiled_scripts();obj=registry.namespace[value['$object']]()
            for k,v in value['fields'].items():setattr(obj,k,self.decode(v))
            return obj
        if '$tuple' in value:return tuple(self.decode(v) for v in value['$tuple'])
        if '$dict' in value:return {self.decode(k):self.decode(v) for k,v in value['$dict']}
        if '$item' in value:
            return next(self.item(e) for e in self.env.items+self.env.storage if e.get('_shop_uid')==value['$item'])
        raise ValueError('Unknown encoded shop state')
    def flush(self):
        self.flush_deferred()
        self.env.subclass=self.book.getPlayerSubclass()
        self.env.counted_items={d.key:value for d,value in self.book.itemCounter.items()}
        self.env.trade_record=self.game.SELLBOX.tradeNode.record()
        excluded={'rt','entry','descriptor','inventory','ctx','global_position','sprite','animation','ownerType','damageSource',
                  'bondedBaseItem','bondedIngredients','curRecipe','bound','bondVisuals','socket'}
        for uid,obj in self.objects.items():
            self.env.script_data[uid]={k:self.encode(v) for k,v in vars(obj).items() if k not in excluded}
            if hasattr(self.env,'item_data'):
                value=obj.getData()
                if value is not None:self.env.item_data[uid]=value
            if obj.has_method('getDataPersistentBits'):
                obj.entry['pd']=obj.getData()
                obj.entry['effects']=[dict(triggerType=int(e.triggerType),stackType=int(e.stackType)) for e in obj.effects]
    def gem_entries(self,entry):
        result=[]
        for i,g in enumerate(entry.get('gems',[])):
            if gem_id(g):
                key=(entry['_shop_uid'],i)
                if key not in self.gems or self.gems[key]['id']!=gem_id(g):self.gems[key]=dict(id=gem_id(g),gems=[],_shop_uid=f'gem:{(entry["_shop_uid"],i,gem_id(g))}',
                                                          _socket_host=entry['_shop_uid'],_socket_index=i)
                self.gems[key]['fusion_locked']=self.env.gem_fusion_locks.get(self.gems[key]['_shop_uid'],True)
                result.append(self.gems[key])
        return result
    def store(self,item):
        entry=item.entry
        if entry in self.env.items:
            item.onRemoveFromInventory();self.env.items.remove(entry)
            self.emit('onItemRemoved',item)
        entry.pop('at',None);entry.pop('r',None)
        if entry not in self.env.storage:self.env.storage.append(entry)
        item.ownerType=ScriptItem.Owner.PlayerStorageBox
        item.onAddedToStorageBox()
    def remove(self,item):
        for entries in (self.env.items,self.env.storage):
            if item.entry in entries:
                if entries is self.env.items:item.onRemoveFromInventory()
                entries.remove(item.entry)
                if entries is self.env.items:self.emit('onItemRemoved',item)
        self.book.updateClass()
    def emit(self,method,*args,storage=False):
        entries=list(self.env.storage if storage else self.env.items)
        for entry in entries:
            item=self.item(entry,ScriptItem.Owner.PlayerStorageBox if storage else ScriptItem.Owner.PlayerInventory)
            if item.has_method(method):getattr(item,method)(*args)
    def place_generated(self,item,cells):
        self.store(item)
        # Placement is supplied by the shared geometry adapter, not an item rule.
        placed=self.env._place_generated(item.entry,cells)
        if placed:item.addToInventory(self.inventory,item.occupiedCells,False)
        return placed


class InventoryBinding:
    def __init__(self,rt,storage):self.rt=rt;self.storage=storage;self.center=_rt.Vector2(0,0)
    def getItems(self):
        entries=self.rt.env.storage if self.storage else self.rt.env.items
        owner=ScriptItem.Owner.PlayerStorageBox if self.storage else ScriptItem.Owner.PlayerInventory
        return [self.rt.item(e,owner) for e in list(entries)]
    def getItemsAndGems(self):
        items=self.getItems();result=list(items)
        for item in items:result.extend(item.getGemsNoNull())
        return result
    def removeItem(self,item):self.rt.remove(item)
    def getAdjacentCells(self,cells):return self.rt.env._adjacent_cells(cells)
    def getItemsInCells(self,cells):
        found=[]
        for cell in cells:
            for item in self.getItems():
                if not item.isBag() and cell in item.occupiedCells and item not in found:found.append(item)
        return found
    def getAdjacentItems(self,item):return self.getItemsInCells(self.getAdjacentCells(item.occupiedCells))
    def replaceItem(self,old,new):
        old.onRemoveFromInventory()
        self.rt.env._replace_entry(old.entry,new.entry,new)
        if new.entry in self.rt.env.items:new.addToInventory(self,new.occupiedCells,False)
    def add_child(self,item):pass
    def onItemTypeChanged(self,item):pass


class SocketBinding:
    def __init__(self,rt,uid,index):self.rt=rt;self.uid=uid;self.index=index
    def getItem(self):return self.rt.item(next(e for e in self.rt.env.items+self.rt.env.storage if e['_shop_uid']==self.uid))


class ShopPlayerBinding:
    """Original shop stamina refresh; base stamina is not a bag bonus.

The frozen battle builder independently recomputes bag-derived maximum stamina.
Changing env.base_stamina here would count the same bag bonus twice.
"""
    def __init__(self,rt):
        self.rt=rt;self.INVENTORY=rt.inventory;self.playerId=self.ID.PLAYER
        self.staminaUpdateQueued=False;self.maxStamina=rt.env.base_stamina;self.temporaryMaxStamina=0
    baseMaxStamina=property(lambda self:self.rt.env.base_stamina)
    def getMaxHealth(self):return self.rt.env.base_health
    def getGold(self):return self.rt.env.progress.gold
    def call_deferred(self,name,*args):self.rt.defer(self,name,args)
    def emit_signal(self,*args):pass


class GameBinding:
    def __init__(self,rt):
        self.rt=rt;self.playerNode=Presentation();self.draggedItem=None
        classes=dict(rt.env.catalog.classes)
        self.Classes=self.Classes_Full=_rt.EnumDict('Classes',classes)
        self.State=_rt.EnumDict('State',dict(Shop=0,Combat=1))
        self.SELLBOX=SimpleNamespace(getLastSellRoll=lambda d:rt.env.sold_rolls.get(d.key,-999))
        self.itemsBeingCrafted=[]
    def __getattr__(self,key):
        try:return original_constant('Core/Game.gd',key)
        except (ValueError,SyntaxError):raise AttributeError('Original Game binding: '+key)
    @property
    def curClass(self):return self.rt.env.catalog.classes[self.rt.env.character]
    @property
    def curRound(self):return self.rt.env.progress.round
    @property
    def bagPityCounter(self):return self.rt.env.bag_pity
    @bagPityCounter.setter
    def bagPityCounter(self,value):self.rt.env.bag_pity=value
    @property
    def state(self):return self.State.Shop
    def getGold(self):return self.rt.env.progress.gold
    def spendGold(self,value):self.rt.env._gold(-int(value),'item_spend')
    def gainGold(self,value):self.rt.env._gold(int(value),'item_income')
    def fuseAll(self):
        from backpack_v2.shop_crafting import apply_plans
        self.rt.crafting.resolve();apply_plans(self.rt,self.rt.crafting.plans())
    def getNumClasses(self):return 7
    def isClassUnlocked(self,*args):return True
    def showExclusiveContent(self):return True
    loadExclusiveContent=showExclusiveContent
    def loadUnreleasedContent(self):return False
    def saveRunState(self):pass
    writeoutState=saveRunState
    def connect(self,event,target,method,binds=(),flags=0):
        if isinstance(target,ScriptItem):
            row=dict(event=event,uid=target.entry['_shop_uid'],method=method,binds=list(binds),once=bool(flags&4))
            if row not in self.rt.env.script_events:self.rt.env.script_events.append(row)
    def disconnect(self,event,target,method):
        self.rt.env.script_events=[r for r in self.rt.env.script_events if not(r['event']==event and r['uid']==target.entry['_shop_uid'] and r['method']==method)]
    def emit_signal(self,event,*args):
        entries=list(self.rt.env.items+self.rt.env.storage)+[o.data for o in self.rt.env.offers if o]
        for row in list(self.rt.env.script_events):
            if row['event']!=event:continue
            entry=next((e for e in entries if e['_shop_uid']==row['uid']),None)
            if entry is not None:getattr(self.rt.item(entry),row['method'])(*args,*row['binds'])
            if row['once']:self.rt.env.script_events.remove(row)
    def incrementItemStatistic(self,*args):pass


class CustomBinding:
    customRulesActive=False
    def getBonusUniqueChance(self):return 0
    def isRuleDefault(self,*args):return True
    def isSwitchMode(self):return False
    def isTeamSwitchMode(self):return False


class UtilBinding:
    def __init__(self,rt):self.rt=rt;self.rng=self
    def isItemDescriptor(self,item):return isinstance(item,Descriptor)
    def randf(self):return self.rt.env.rng.random()
    def randf_range(self,a,b):return self.rt.env.rng.uniform(a,b)
    def randi_range(self,a,b):return self.rt.env.rng.randint(a,b)
    def flip(self,chance=.5):return self.randf()<chance
    def flipPercent(self,chance):return self.flip(chance/100.)
    def flipWeighted(self,weights):return self.rt.weighted(list(range(len(weights))),weights)
    def flipRound(self,value):return int(value)+int(self.flip(value-int(value)))
    def pickRandomElement(self,values):return values[self.randi_range(0,len(values)-1)]
    def getArrayElement(self,values,index,default=None):return values[index] if index<len(values) else default
    def randInBox(self,*args):return _rt.Vector2(0,0)
    def randPitch(self):return 1.
    def createPulse(self,*args):pass
    def refreshTween(self,*args):return Presentation()
    def killTween(self,*args):pass
    def dictAdd(self,d,k,v=1,base=0):d[k]=d.get(k,base)+v;return d[k]
    def dictAddDict(self,d,other):
        for k,v in other.items():self.dictAdd(d,k,v)
    def dictAppend(self,d,k,v):d.setdefault(k,[]).append(v)
    def subtractArr(self,values,excluded):return [v for v in values if v not in excluded]
    def filterDuplicates(self,values):return list(dict.fromkeys(values))
    def descriptorsFromItems(self,values):return [v.descriptor for v in values]
    def bitIncludes(self,value,mask):return value&mask==mask
    def arrayAsIndexDict(self,values):return {v:i for i,v in enumerate(values)}
    def connectIfExists(self,*args):pass
    def tryDisconnect(self,*args):pass
    def callDelayed(self,target,name,delay,args=()):return self.rt.defer(target,name,args,delay)
    def setDelayed(self,target,name,delay,value):setattr(target,name,value)
    def eassert(self,condition=False,*args):
        # Original Utility/Util.gd:210 asserts only with OS editor features.
        # The shipped live game is release mode; domain invariants are checked
        # separately by LiveShopEnv / the placement and reward guards.
        if getattr(self.rt.env,'editor_assertions',False) and not condition:raise AssertionError(args)
    def eprint(self,*args):pass


class BookBinding:
    def __init__(self,rt):
        self.rt=rt;rt.book=self;self.descriptorList=[]
        for key in rt.env.catalog.raw:
            if key in rt.env.catalog.items:self.descriptorList.append(Descriptor(rt,key))
        ordered=list(self.descriptorList)
        self.items={d.key:d for d in ordered}
        self.descriptorList.sort(key=lambda d:d.itemIndex)
        self.itemCounter={self.items[k]:v for k,v in getattr(rt.env,'counted_items',{}).items()}
        self.weightFactor=1.;self.weightBonus=0.
        self.randomItemWeightedBag=WeightedBag();self.rarityWeightedBag=WeightedBag()
        self.classBadges={};self.curShopItems=[[] for _ in range(6)]
        from backpack_v2.shop_catalog import ROOT
        source=(ROOT/'oracle/Sheets/ItemBook.gd').read_text()
        for field,tail in re.findall(r'^var (\w+)([^\n]*)',source,re.M):
            if field in vars(self):continue
            if re.match(r'\s*:\s*Array\b',tail) or re.search(r'=\s*\[\s*\]',tail):setattr(self,field,[])
            elif re.match(r'\s*:\s*Dictionary\b',tail) or re.search(r'=\s*\{\s*\}',tail):setattr(self,field,{})
        self.bootstrapDescriptors()
        self.uniqueItems=[d for d in ordered if d.randomUniquePool]
        self.shopBags=[d for d in ordered if d.isBag() and d.rarity!=5]
        self.bagsForRarity=[[[] for _ in range(7)] for _ in range(6)]
        self.amulets=[d for d in self.descriptorList if d.info.gate==rt.env.catalog.aliases.get('amuletDescriptor')]
        for desc in ordered:
            if desc.isBag() and desc.shopItem:
                for cls in range(7):
                    if desc.isAvailableFor(cls):self.bagsForRarity[desc.rarity][cls].append(desc)
            if desc.info.required:desc.requiredItem=self.items[desc.info.required]
        self.nonGeneratableSkills={self.items[rt.env.catalog.aliases[k]]:True for k in ('justStatsDescriptor','moreStatsDescriptor','unidentifiedSkillDescriptor')}
        self.skills=[[],[]]
        for desc in ordered:
            if 'skill' in desc.info.types and ' ' in desc.info.shop:
                for stage in desc.info.shop.split(' ',1)[1].split(','):self.skills[int(stage)-1].append(desc)
        from backpack_v2.shop_crafting import RecipeBinding
        for key,row in rt.env.catalog.raw.items():
            if key not in self.items:continue
            for formula in row['recipes'].split(','):
                if '>' not in formula:continue
                left,fused=formula.strip().split('>')
                parts=[p.strip() for p in left.split('+')]
                ingredients=[p.removesuffix('*') for p in parts]
                if fused not in self.items or any(p not in self.items and p not in ScriptItem.Type for p in ingredients):continue
                RecipeBinding().init(self.items[key],ingredients,[p.endswith('*') for p in parts],self.items[fused])
        for desc in self.descriptorList:
            if desc.originatingRecipes:
                desc.baseIngredients=self.getBaseIngredients(desc)
                desc.recipeTree=self.getRecipeTree(desc)
        self.recipeIngredientsWeights={}
        self.typeToTextEffect={}
        self.addCauldronRecipes()
        for desc in sorted(self.descriptorList,key=lambda d:d.getCraftingDepth()):desc.calcClassAvailability()
        for desc in self.descriptorList:
            override=desc.raw['class_override']
            if override:desc.classes=sum(Descriptor.StuffedClasses[name.strip()] for name in override.split(','))
        self.addExtraRecipes()
    def __getattr__(self,key):
        alias=self.rt.env.catalog.aliases.get(key)
        if alias in self.items:return self.items[alias]
        try:return original_constant('Sheets/ItemBook.gd',key)
        except (ValueError,SyntaxError):raise AttributeError('Original ItemBook binding: '+key)
    def getDescriptor(self,key):return self.items[key] if isinstance(key,str) else key
    def getDescriptorFromIndex(self,index):return self.descriptorList[index]
    def getItemsInInventoryOfType(self,descr):return [i for i in self.getOwnedItems() if i.descriptor is descr and i.ownerType in (ScriptItem.Owner.PlayerInventory,ScriptItem.Owner.Socket)]
    def getItemsOnScreenOfType(self,descr):return [i for i in self.getOwnedItems()+self.rt.shop.getItemsNoNull() if i.descriptor is descr]
    def countItemsInInventoryOfType(self,descr):return len(self.getItemsInInventoryOfType(descr))
    countPlacedItemsInInventoryOfType=countItemsInInventoryOfType
    def getOwnedItems(self):return self.rt.inventory.getItemsAndGems()+self.rt.storage.getItemsAndGems()
    def getOwnedAndReservedItems(self):return self.getOwnedItems()+[s.item for s in self.rt.shop.slots if s.reserved and s.item]
    def countOwnedItemsOfType(self,descr):return sum(i.descriptor is descr for i in self.getOwnedItems())
    def isItemInInventory(self,descr):return bool(self.getItemsInInventoryOfType(descr))
    def isItemOwned(self,descr):return self.countOwnedItemsOfType(descr)>0
    def isItemOnScreen(self,descr):return self.isItemOwned(descr) or any(s.item and s.item.descriptor is descr for s in self.rt.shop.slots)
    def isItemStashed(self,descr):return any(o and o.item==descr.key for o in (self.rt.env.stashed or []))
    def isItemOwnedAndWillNotBeConsumed(self,descr):return any(i.descriptor is descr and not i.isBaseItem() and not i.isBoundAsIngredient() for i in self.getOwnedItems())
    def getInventoryAsDict(self):
        result={}
        for item in self.rt.inventory.getItemsAndGems():result.setdefault(item.descriptor,[]).append(item)
        return result
    def getNumItems(self):return len(self.descriptorList)
    def getItemIndex(self,item):return item.descriptor.itemIndex if isinstance(item,ScriptItem) else item.itemIndex
    def descriptorsFromItemList(self,items):return [i.descriptor for i in items]
    def emit_signal(self,event,*args):
        method={'pre_item_roll':'onItemRoll','item_rolled':'onItemRolled','items_counted':'onItemsCounted',
                'item_instantiated_deferred':'onItemInstantiated'}[event]
        return self.rt.emit(method,*args)
    def multiplyWeight(self,factor):self.weightFactor*=factor
    def addWeight(self,amount):self.weightBonus+=amount
    def instantiateItem(self,descr):
        descr=self.getDescriptor(descr)
        entry=self.rt.env._entry(descr.key)
        item=self.rt.item(entry,ScriptItem.Owner.Shop)
        self.rt.defer(self,'emit_signal',('item_instantiated_deferred',item))
        return item
    generateItem=instantiateItem
    def generateAndStorageItem(self,descr,*args):
        item=self.generateItem(descr);self.rt.store(item);return item
    def getGemOfRarity(self,r):return self.rt.util.pickRandomElement([d for d in self.items.values() if d.isGem() and d.rarity==r and d.isReleased()])
    def getFoodOfRarity(self,r):
        if r==2:r+=1 if self.rt.util.flip() else -1
        return self.rt.util.pickRandomElement([d for d in self.items.values() if d.hasType(ScriptItem.Type.Food) and d.rarity==r and d.isReleased()])
    def getRandomBagDescriptor(self):return self.rt.util.pickRandomElement([d for d in self.descriptorList if d.isBag() and not d.isCraftedItem() and not d.isGatedItem()])
    def getRandomRarity(self,weights):return self.rt.weighted(list(range(len(weights))),weights)
    def updateClass(self,*args):pass


class ShopBinding:
    def __init__(self,rt):
        self.rt=rt;self.slots=[SlotBinding(rt,i) for i in range(5)];self.gateItemCandidates=[]
        self.bonusSaleChance=0.;self.rolledUnique=None
        self.encounteredRoll=rt.env.encountered
        self.rarityOdds=rt.env.catalog.odds
        self.saleSlots=rt.env.sale_slots
    def __getattr__(self,key):
        alias=original_aliases('Core/Shop.gd').get(key) or self.rt.env.catalog.aliases.get(key)
        if alias:return self.rt.book.getDescriptor(alias)
        return original_constant('Core/Shop.gd',key)
    rollsThisRun=property(lambda s:s.rt.env.rolls,lambda s,v:setattr(s.rt.env,'rolls',v))
    rerollsThisRound=property(lambda s:s.rt.env.rerolls,lambda s,v:setattr(s.rt.env,'rerolls',v))
    saleAcc=property(lambda s:s.rt.env.sale_acc,lambda s,v:setattr(s.rt.env,'sale_acc',v))
    uniqueAcc=property(lambda s:s.rt.env.unique_acc,lambda s,v:setattr(s.rt.env,'unique_acc',v))
    chooseOneShop=property(lambda s:bool(s.rt.env.special))
    def getRarityOddsForCurRound(self):return self.rt.env.rarity_odds()
    def addGateItem(self,item):self.gateItemCandidates.append(item)
    def getItemsNoNull(self):return [s.item for s in self.slots if s.item]
    def spawnHighRollParticles(self,*args):pass
    def checkSalesAch(self):pass
    def emit_signal(self,event,*args):
        if event=='gate_item_roll':
            for item in self.rt.inventory.getItems():
                if item.has_method('getGatedDescriptor'):item.onGateItemRoll()
            self.rt.emit('onGateItemRoll_storage',storage=True)
        elif event=='roll_sale':
            self.rt.emit('onSaleRoll',*args);self.rt.emit('onSaleRoll_storage',*args,storage=True)
        elif event=='shop_refreshed':self.rt.game.SELLBOX.rollTrades()
        else:raise ValueError('Unbound original shop event '+event)


class SlotBinding:
    def __init__(self,rt,index):self.rt=rt;self.index=index;self.global_position=_rt.Vector2(0,0)
    @property
    def reserved(self):
        offer=self.rt.env.offers[self.index];return bool(offer and offer.locked)
    @property
    def bought(self):return self.rt.env.offers[self.index] is None
    @property
    def item(self):
        offer=self.rt.env.offers[self.index]
        return self.rt.item(offer.data,ScriptItem.Owner.Shop) if offer else None
    @property
    def onSale(self):
        offer=self.rt.env.offers[self.index];return bool(offer and offer.sale)
    def setItem(self,item,saleMode=None):
        self.rt.env._set_offer(self.rt,self.index,item,saleMode)
    def setReserved(self,reserved):
        if self.rt.env.offers[self.index]:self.rt.env.offers[self.index].locked=reserved
    def resetFull(self):self.rt.env.offers[self.index]=None


@lru_cache(maxsize=1)
def setup_bindings():
    from backpack_v2.shop_scripts import bind_original
    from backpack_v2.shop_catalog import ROOT
    registry,_,_=compiled_scripts()
    registry.namespace.update(ItemDescriptor=Descriptor,Counter=RuleCounter)
    # Bag.addToInventory is solely drawing/layer management around the same
    # engine operation. Subclass economic callbacks still dispatch normally.
    registry.classes['res://Items/Bag.gd'].addToInventory=ScriptItem.addToInventory
    from backpack_v2.shop_crafting import RecipeBinding,CraftingBinding
    registry.namespace['Recipe']=RecipeBinding
    bind_original(RecipeBinding,'Utility/Recipe.gd',('init','fitsIngredient','isBaseItem','hasBagIngredient','findBonds',
        'getNumIngredients','getProgress','checkNeighbor','isCatalystRecipe','isTypeIngredient','isNeighborCatalyst',
        'isDescriptorCatalyst','getAllIngredients'))
    bind_original(CraftingBinding,'Core/CraftingManager.gd',('updateRecipes','addIngredient'))
    bind_original(ScriptItem,'Items/Item.gd',('getNeighborItemsAndGems','getCraftableNeighbors','getBusyNeighbors',
        'canCombine','canStartNewRecipe','isAvailableForCrafting','isBusy','getRecipes','isBaseItem','isRecipeFinished',
        'isPlaced','isBoundAsIngredient','setBoundAsIngredient','considerAsBond','addBondedIngredient','addToBaseItem',
        'isCatalystBond','isLocked','getRecipeDescriptor','findBondsWithAffectedItems','removeAllIngredients','isClassItem',
        'getAffectedGoldValue','gainsBuffs'))
    tooltip=type('ShopDisplayEnums',(),{})
    bind_original(tooltip,'Interface/Tooltips/ItemTooltip.gd',())
    registry.namespace.update(ItemToolTip=tooltip,BitStream=BitStream)
    bind_original(Descriptor,'Items/ItemDescriptor.gd',('isNeutral','isReleased','isClassItem','isMeleeWeapon','isRangedWeapon',
        'getCraftingDepth','calcClassAvailability','canOnlyExistOnce','isTransient'))
    bind_original(GameBinding,'Core/Game.gd',('getBuffs','getDebuffs','isBuff','isDebuff','isStack'))
    bind_original(CombatInitializer,'Utility/DamageSource.gd',())
    from backpack_v2.shop_scripts import original_function
    character_source=(ROOT/'oracle/Core/Character.gd').read_text()
    recalc=original_function(character_source,'recalculateMaxStamina')
    # The original print is presentation only; retain its scalar updates.
    recalc=re.sub(r'^\tprint\([^\n]*\)\s*$', '\tpass',recalc,flags=re.M)
    bind_original(ShopPlayerBinding,'Core/Character.gd',('getBaseMaxStamina','getMaxStamina','changeBaseMaxStamina','recalculateMaxStamina'),
        fragments={'recalculateMaxStamina':recalc})
    bind_original(UtilBinding,'Utility/Util.gd',('subtractArr',))
    # Reuse the original selection and filtering branches, including recipe,
    # companion, treasure and cross-class exceptions. No Python item-name rules.
    names=('randomItemOfRarity','randomBagOfRarity','randomNonBagOfRarity','randomWeaponOfRarity',
           'getRandomTreasureDescriptor','getRandomUnique','getOnScreenUniques','getNumUniques',
           'getMaxUniques','getNumInventoryUniques','getTreasureCapacity','canBeGenerated','isSpiritCompanion',
           'canHaveMoreCompanions','isRing','updateClass','isAvailableForClasses','canGetForgingHammer',
           'getSkillPool','getRandomSkills','getRecipeCompletionWeight','isInRecipeTree','getReleventIngredients',
           'addBaseIngredients','getBaseIngredients','getRecipeTree','addIngredients',
           'countItems','addCauldronRecipes','getSubclass','getPlayerSubclass')
    book=bind_original(BookBinding,'Sheets/ItemBook.gd',names)
    from backpack_v2.shop_catalog import ROOT
    source=(ROOT/'oracle/Sheets/ItemBook.gd').read_text()
    start=re.search(r'^\t\w+ = getDescriptor\("',source,re.M).start()
    end=source.index('\n\tfor line in table.countRows()',start)
    fragment='func bootstrapDescriptors():\n'+source[start:end].rstrip()+'\n'
    bind_original(BookBinding,'Sheets/ItemBook.gd',('bootstrapDescriptors',),fragments={'bootstrapDescriptors':fragment})
    start=re.search(r'^\tfor recipe in \w+\.recipesAsIngredient:',source,re.M).start()
    end=source.index('\n\tfor descriptor in descriptorList:',start)
    fragment='func addExtraRecipes():\n'+source[start:end].rstrip()+'\n'
    bind_original(BookBinding,'Sheets/ItemBook.gd',('addExtraRecipes',),fragments={'addExtraRecipes':fragment})
    game_source=(ROOT/'oracle/Core/Game.gd').read_text()
    block=re.search(r'\tvar hasCogBoxOrBadge =[\s\S]*?\tvar craftOnShopEntered =[^\n]+',game_source).group()
    bind_original(GameBinding,'Core/Game.gd',('automaticCraftingEnabled',),fragments={
        'automaticCraftingEnabled':'func automaticCraftingEnabled():\n'+block+'\n\treturn craftOnShopEntered\n'})
    shop=bind_original(ShopBinding,'Core/Shop.gd',('getUniqueSlots','getSaleChance','getUniqueChance',
        'getNonReservedSlotIndices','getHighRollBuckets','getFreeSlot','rollItems','resetBagPity',
        'hasWeapon','isFirstShop','rollSale','addBonusSalesChance'))
    bind_original(ShopBinding,'Core/Shop.gd',('onItemBought',),tails={'onItemBought':'var replaceItem = null'})
    bind_original(CustomBinding,'Utility/CustomRules.gd',())
    from backpack_v2.shop_trade import TradeBinding,SellBinding
    bind_original(TradeBinding,'Interface/ChestnutTrade.gd',('startTrade','isTradeActive','isTradable','getTradeGiveData'))
    bind_original(SellBinding,'Interface/SellBox.gd',('getTradeChance','rollTrades'))
    return dict(book=book,shop=shop)
