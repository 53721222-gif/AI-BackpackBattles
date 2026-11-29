"""Original optional merchant swaps, including their displayed random data."""
import re

from backpack_v2.shop_scripts import Presentation,ROOT
from backpack_v2.shop_runtime import ScriptItem


class TradeBinding:
    def __init__(self,rt):
        self.rt=rt;self.wantItem=None;self.giveItem=None;self.active=False
        self.animation=Presentation();self.idleAnimations=[]
        self.wantItemNode=Presentation();self.giveItemNode=Presentation()
        source=(ROOT/'oracle/Interface/ChestnutTrade.gd').read_text()
        block=re.search(r'onready var tradeExcludeItems = (\{[\s\S]*?\n\})',source).group(1)
        self.tradeExcludeItems={getattr(rt.book,k):True for k in re.findall(r'ItemBook\.(\w+)',block)}
        record=getattr(rt.env,'trade_record',None)
        if record:
            self.active=record['active']
            self.wantItem=rt.item(record['want'],ScriptItem.Owner.BuildViewerIcon) if record.get('want') else None
            self.giveItem=rt.item(record['give'],ScriptItem.Owner.BuildViewerIcon) if record.get('give') else None
    def initItem(self,descr,parent):return self.rt.item(self.rt.env._entry(descr.key),ScriptItem.Owner.BuildViewerIcon)
    def clearItem(self,*args):pass
    def endTrade(self):self.active=False
    def record(self):return dict(active=bool(self.active),want=self.wantItem.entry if self.wantItem else None,
                                 give=self.giveItem.entry if self.giveItem else None)


class SellBinding:
    def __init__(self,rt):
        self.rt=rt;self.tradeChance=0.;self.tradeBonusValue=0
        self.tradeNode=TradeBinding(rt)
    def getLastSellRoll(self,descr):return self.rt.env.sold_rolls.get(descr.key,self.rt.book.NOT_SOLD)
    def emit_signal(self,event):
        if event!='calc_trade_chance':raise ValueError('Unknown merchant event '+event)
        self.rt.emit('onCalcTradeChance')
