"""Economic fixtures name original items; online code contains no build rules."""
from copy import deepcopy
from dataclasses import replace
import unittest

from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.late_oracle import _board
from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.shop_solver import physical_legal


def fixture(entries,*,stored=(),seed=0):
    env=LiveShopEnv(seed=seed);env.items=[];env.storage=[];env.script_data={};env.script_events=[]
    for e in _board(entries)['items']:
        env.items.append(dict(env._entry(e['id']),**{k:v for k,v in e.items() if k!='id'}))
    env.storage=[env._entry(key) for key in stored]
    env.adopt_layout(env.inventory_state())
    return env


def unlock_for_crafting(env):
    """Fixture opts into original automatic matching; production starts locked."""
    rt=ShopRuntime(env)
    with rt.active():
        from backpack_v2.fusion_protocol import objects
        ids=list(objects(rt))
    for uid in ids:env.set_fusion_locked(uid,False)


def advance(env,won=True):env.end_shop();return env.settle(won)


def offer(env,key):
    rt=ShopRuntime(env)
    with rt.active():
        rt.shop.slots[0].setItem(rt.book.generateItem(key),rt.game.SaleMode.NoSale)
        rt.flush()
    env.progress=replace(env.progress,gold=100)


class LiveShopChecks(unittest.TestCase):
    def test_initial_observation_and_first_weapon(self):
        for seed in range(8):
            env=LiveShopEnv(seed=seed)
            self.assertEqual(env.observe()['policy_scalars'],[1,0,5,13])
            self.assertTrue(any('weapon' in env.catalog.items[o.item].types for o in env.offers if o))
            self.assertFalse(any('bag' in env.catalog.items[o.item].types for o in env.offers if o))

    def test_lock_sale_and_cost(self):
        env=LiveShopEnv();env.progress=replace(env.progress,gold=100)
        env.lock(0);offer=deepcopy(env.offers[0]);prices=[]
        for _ in range(5):
            before=env.progress.gold;env.reroll();prices.append(before-env.progress.gold)
            self.assertEqual(env.offers[0],offer)
        self.assertEqual(prices,[1,1,1,1,2])

    def test_no_actions_after_fifth_loss(self):
        env=LiveShopEnv()
        for _ in range(5):advance(env,False)
        before=deepcopy(env.observe())
        self.assertEqual((env.progress.round,env.progress.hearts),(5,0))
        for action in (env.reroll,env.end_shop,lambda:env.buy(0),lambda:env.adopt_layout(before['inventory'])):
            with self.assertRaises(ValueError):action()
            self.assertEqual(before,env.observe())

    def test_eighteen_rounds_and_heart_awards(self):
        env=LiveShopEnv()
        outcomes=[False]*4+[True]*10+[False]+[True]*3
        for won in outcomes:advance(env,won)
        self.assertEqual((env.progress.rounds_played,env.progress.wins,env.progress.hearts),(18,13,2))
        self.assertTrue(env.progress.terminated)
        self.assertEqual(sum(env.rewards),13)

    def test_choose_one_restore_locked(self):
        env=LiveShopEnv();env.lock(0);locked=deepcopy(env.offers[0])
        advance(env);advance(env)
        self.assertEqual(env.special,'skill')
        self.assertEqual(len([o for o in env.offers if o]),5)
        env.buy(1)
        self.assertIsNone(env.special)
        self.assertEqual(env.offers[0],locked)

    def test_unidentified_skill_is_replaced(self):
        env=LiveShopEnv(seed=3);advance(env);advance(env)
        env.buy(3)
        self.assertFalse(any(e['id']=='Unidentified Skill' for e in env.items+env.storage))
        self.assertTrue(any('skill' in env.catalog.items[e['id']].types for e in env.storage))

    def test_subclass_once_and_sell_updates_state(self):
        env=LiveShopEnv()
        for _ in range(7):advance(env)
        self.assertEqual(env.special,'subclass');env.buy(0)
        self.assertTrue(env.subclass)
        i=next(i for i,e in enumerate(env.storage) if env.catalog.items[e['id']].subclass)
        env.sell('storage',i);self.assertEqual(env.subclass,'')

    def test_storage_income_is_inactive(self):
        env=fixture([],stored=('Piggybank',));before=env.progress.gold
        advance(env)
        self.assertEqual(env.progress.gold-before,env.catalog.income[1])

    def test_income_original_priority(self):
        env=fixture([('Piggybank',0,0),('Gold Armor',0,2)])
        rt=ShopRuntime(env)
        with rt.active():
            expected=sum(rt.item(e).getP1() if e['id']=='Piggybank' else rt.item(e).getP('gold') for e in env.items if e['id'] in ('Piggybank','Gold Armor'))
        before=env.progress.gold;advance(env)
        self.assertEqual(env.progress.gold-before,env.catalog.income[1]+expected)

    def test_recipe_adjacent_and_gems_preserved(self):
        env=fixture([('Wooden Sword',0,0,['Chipped Ruby']),('Whetstone',0,1),('Whetstone',1,1)])
        unlock_for_crafting(env);advance(env)
        hero=next(e for e in env.items if e['id']=='Hero Sword')
        self.assertEqual(hero['gems'],['Chipped Ruby'])
        self.assertEqual(env.owned()['Whetstone'],1)

    def test_recipe_not_adjacent(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',4,6),('Whetstone',4,7)])
        advance(env);self.assertEqual(env.owned()['Hero Sword'],0)

    def test_socket_and_neighbor_gems_fuse(self):
        env=fixture([('Wooden Sword',0,0,['Chipped Ruby']),('Chipped Ruby',0,1)])
        unlock_for_crafting(env);advance(env)
        sword=next(e for e in env.items if e['id']=='Wooden Sword')
        self.assertEqual(sword['gems'],['Flawed Ruby']);self.assertEqual(env.owned()['Chipped Ruby'],0)

    def test_surplus_bags_are_legal_in_storage(self):
        env=fixture([],stored=('Leather Bag',))
        self.assertTrue(physical_legal(env.inventory_state()));advance(env)
        self.assertEqual(len(env.storage),1)

    def test_selling_host_returns_gems(self):
        env=fixture([('Wooden Sword',0,0,['Chipped Ruby'])]);i=next(i for i,e in enumerate(env.items) if e['id']=='Wooden Sword')
        env.sell('items',i)
        self.assertEqual(env.owned()['Chipped Ruby'],1);self.assertEqual(env.storage[0]['id'],'Chipped Ruby')

    def test_selling_bag_stores_unsupported_equipment(self):
        env=LiveShopEnv();env.sell('items',0)
        self.assertTrue(physical_legal(env.inventory_state()))
        self.assertEqual(env.owned()['Fly Agaric'],1)
        self.assertTrue(any(e['id']=='Fly Agaric' for e in env.storage))

    def test_random_effects_persist_across_runtime_and_move(self):
        env=fixture([('Magic Ring',0,0)])
        before=deepcopy(next(e for e in env.items if e['id']=='Magic Ring'))
        env.adopt_layout(resolve_board(env.inventory_state()))
        after=next(e for e in env.items if e['id']=='Magic Ring')
        self.assertEqual(before['pd'],after['pd']);self.assertEqual(before['effects'],after['effects'])
        stripped=deepcopy(env.inventory_state())
        for e in stripped['items']:e.pop('effects',None)
        self.assertEqual(resolve_board(stripped)['items'],env.inventory_state()['items'])

    def test_egg_hatches_and_replacement_is_legal(self):
        env=fixture([('Ruby Egg',0,0)])
        rt=ShopRuntime(env)
        with rt.active():rounds=int(rt.item(next(e for e in env.items if e['id']=='Ruby Egg')).getP2())
        for _ in range(rounds):advance(env)
        self.assertEqual(env.owned()['Ruby Egg'],0);self.assertEqual(env.owned()['Ruby Whelp'],1)
        self.assertTrue(physical_legal(env.inventory_state()))

    def test_crafting_listener_fires_and_disconnects(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1),('Whetstone',1,1),('Anvil',3,4)])
        unlock_for_crafting(env);advance(env);self.assertEqual(env.owned()['Flame'],1)
        before=len(env.script_events);env.adopt_layout(env.inventory_state())
        self.assertEqual(len(env.script_events),before)
        env.sell('items',next(i for i,e in enumerate(env.items) if e['id']=='Anvil'))
        self.assertFalse(any(r['method']=='onCraft' for r in env.script_events))

    def test_trade_consumes_wanted_and_no_sell_gold(self):
        env=fixture([('Wooden Sword',0,0)])
        rt=ShopRuntime(env)
        with rt.active():
            t=rt.game.SELLBOX.tradeNode;t.wantItem=rt.book.generateItem('Wooden Sword');t.giveItem=rt.book.generateItem('Banana');t.active=True;rt.flush()
        gold=env.progress.gold
        env.sell('items',next(i for i,e in enumerate(env.items) if e['id']=='Wooden Sword'))
        self.assertEqual(env.progress.gold,gold);self.assertEqual(env.owned()['Banana'],1)
        self.assertFalse(env.trade_record['active'])

    def test_invalid_purchase_rolls_back_rng_and_economy(self):
        env=LiveShopEnv();before=deepcopy(env.observe());rng=env.rng.getstate()
        with self.assertRaises(ValueError):env.buy(9)
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng)

    def test_drop_replacements_use_original_callbacks(self):
        for key in ('Snowman','Amulet Unidentified','Hypercube','Lootbox'):
            with self.subTest(item=key):
                env=LiveShopEnv(seed=11);offer(env,key);env.buy(0)
                self.assertEqual(env.owned()[key],0)
                self.assertTrue(env.storage)
                if key=='Snowman':self.assertEqual(env.owned()['Snowball'],2)

    def test_catalyst_is_not_consumed(self):
        env=fixture([('Piggybank',0,0),('Hammer',0,2)])
        unlock_for_crafting(env);advance(env)
        self.assertEqual(env.owned()['Piggybank'],0)
        self.assertEqual(env.owned()['Hammer'],1)
        self.assertEqual(env.owned()['Coins'],1)

    def test_manual_crafting_suppresses_auto_and_selling_cog_crafts(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1),('Cog Badge',3,4)],stored=('Cog',))
        unlock_for_crafting(env);advance(env)
        self.assertEqual(env.owned()['Wooden Sword'],1);self.assertEqual(env.owned()['Hero Sword'],0)
        unlock_for_crafting(env);gold=env.progress.gold;env.sell('storage',next(i for i,e in enumerate(env.storage) if e['id']=='Cog'))
        self.assertEqual(env.progress.gold,gold);self.assertEqual(env.owned()['Hero Sword'],1)

    def test_raw_recombobulator_consumes_bonds_once(self):
        env=fixture([('Stable Recombobulator',2,2),('Whetstone',1,2)])
        self.assertEqual(env.owned()['Whetstone'],1)
        unlock_for_crafting(env);advance(env)
        self.assertEqual(env.owned()['Whetstone'],0)
        self.assertEqual(env.owned()['Stable Recombobulator'],1)
        self.assertTrue(env.storage)

    def test_card_high_rolls_skip_locked_slot(self):
        env=fixture([('Customer Card',0,0),('Customer Card',0,2)])
        env.lock(0);rt=ShopRuntime(env)
        with rt.active():
            buckets=rt.shop.getHighRollBuckets()
            self.assertEqual(sum(buckets),2);self.assertEqual(buckets[0],0)
            self.assertGreater(rt.game.SELLBOX.getTradeChance(),0)

    def test_sale_modifiers_and_skill_sale_penalty(self):
        env=fixture([('Extra Bags',0,0)]);rt=ShopRuntime(env)
        with rt.active():
            bag=rt.book.generateItem('Leather Bag');food=rt.book.generateItem('Banana')
            self.assertGreater(rt.shop.getSaleChance(bag),rt.shop.getSaleChance(food))
            skill=rt.book.generateItem('Just Stats');self.assertEqual(skill.getSalesMultiplier(),.2)

    def test_gate_is_activated_only_from_inventory(self):
        for active in (False,True):
            env=fixture([('Deck of Cards',0,0)] if active else [],stored=() if active else ('Deck of Cards',))
            rt=ShopRuntime(env)
            with rt.active():
                rt.util.flipPercent=lambda chance:True
                rt.shop.emit_signal('gate_item_roll')
                self.assertEqual(len(rt.shop.gateItemCandidates),int(active))

    def test_merchant_generation_has_original_price_difference(self):
        env=fixture([('Wooden Sword',0,0),('Customer Card',2,2)])
        rt=ShopRuntime(env)
        with rt.active():
            trade=rt.game.SELLBOX.tradeNode;trade.startTrade(0)
            self.assertTrue(trade.active)
            self.assertIn(trade.giveItem.getPrice()-trade.wantItem.getPrice(),(1,2))
            rt.flush()
        rt2=ShopRuntime(env)
        with rt2.active():self.assertTrue(rt2.game.SELLBOX.tradeNode.active)

    def test_same_seed_and_actions_reproduce_shop(self):
        envs=[LiveShopEnv(seed=105),LiveShopEnv(seed=105)]
        for env in envs:
            env.buy(0);env.lock(2);env.reroll();advance(env)
        self.assertEqual(envs[0].observe(),envs[1].observe())

    def test_ready_scope_does_not_certify_other_characters_or_old_prototype(self):
        from backpack_v2.shop_env import ShopEnv,UnsupportedShopMechanic
        self.assertTrue(LiveShopEnv().require_purchase_evaluation_ready())
        self.assertFalse(ShopEnv().observe()['purchase_evaluation_ready'])
        with self.assertRaises(UnsupportedShopMechanic):LiveShopEnv(character='Ranger').require_purchase_evaluation_ready()

    def test_new_bag_insertion_preserves_existing_footprints(self):
        from backpack_v2.shop_solver import _bag_subset
        env=LiveShopEnv();env.storage.append(env._entry('Leather Bag'))
        before={e['instance_id']:e['at'] for e in env.items if env.catalog.items[e['id']].types[0]=='bag'}
        working,parked,seed=_bag_subset(env.inventory_state(),.07)
        self.assertEqual(parked,[])
        self.assertEqual(sum(env.catalog.items[e['id']].types[0]=='bag' for e in working['items']),3)
        for entry in working['items']:
            if entry.get('instance_id') in before:self.assertEqual(entry['at'],before[entry['instance_id']])
        self.assertTrue(physical_legal(seed))


if __name__=='__main__':unittest.main()
