"""Step 3.2 objective, information-boundary, diversity and lifecycle checks."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from backpack_v2.purchase_policy import (Genome,EvolutionPolicy,GENOME_DIM,KINDS,STATE_DIM,
    legal_actions,state_features,load_archived_buyer)
from backpack_v2.purchase_archive import MapElites
from backpack_v2.purchase_pool import OpponentRepository,seed_for,epoch_of


def pool():
    boards=[]
    for i in range(50):
        for rnd in range(1,19):boards.append(dict(group=f'game:{i}',run=f'run:{i}',round=rnd,split='train',items=[]))
    return OpponentRepository(boards)


def evaluation(quality,niche=('core-a','direct'),epoch='epoch0',**extra):
    return dict(quality=quality,niche=list(niche),epoch=epoch,errors=[],all_terminal=True,**extra)


class GenomeChecks(unittest.TestCase):
    def test_checked_serialization_and_crossover_mutation(self):
        a,b=Genome.random(random.Random(1)),Genome.random(random.Random(2))
        self.assertEqual(Genome.from_record(a.to_record()),a)
        self.assertEqual(a.offspring(b,random.Random(3)),a.offspring(b,random.Random(3)))
        self.assertNotIn(a.offspring(b,random.Random(3)),(a,b))
        wrong=a.to_record();wrong['coefficients'][0]+=1
        with self.assertRaises(ValueError):Genome.from_record(wrong)

    def test_invalid_genome_rejected(self):
        for values in ((),(float('nan'),)*GENOME_DIM,(float('inf'),)*GENOME_DIM):
            with self.assertRaises(ValueError):Genome(values)

    def test_no_mutation_still_produces_new_offspring(self):
        a=Genome((0.,)*GENOME_DIM)
        self.assertNotEqual(a.offspring(a,random.Random(1),mutation_rate=0),a)

    def test_archive_loader_is_reproducible_and_checks_objective(self):
        a,b=Genome.random(random.Random(1)),Genome.random(random.Random(2))
        archive=dict(objective='actual_total_wins',champion=a.to_record(),cells=[
            dict(niche=['b','direct'],genome=b.to_record()),dict(niche=['a','direct'],genome=a.to_record())])
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/'archive.json';path.write_text(json.dumps(archive))
            self.assertEqual(load_archived_buyer(path,run_seed=8).genome,load_archived_buyer(path,run_seed=8).genome)
            self.assertEqual(load_archived_buyer(path,run_seed=8,mode='champion').genome,a)
            archive['objective']='gold';path.write_text(json.dumps(archive))
            with self.assertRaises(ValueError):load_archived_buyer(path,run_seed=8)


class PublicPolicyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backpack_v2.live_shop import LiveShopEnv
        cls.observation=LiveShopEnv(seed=10).observe()

    def test_required_real_scalars_and_schema(self):
        obs=deepcopy(self.observation)
        f=state_features(obs,0,12)
        self.assertEqual(f[1:4],(1/18,0,1))
        for field in ('round','wins','hearts','gold'):
            broken=deepcopy(obs);broken[field]+=1
            with self.assertRaises(ValueError):state_features(broken,0,12)

    def test_actions_have_no_unaffordable_or_invalid_targets(self):
        obs=deepcopy(self.observation);obs['gold']=0;obs['policy_scalars'][-1]=0
        for action in legal_actions(obs):
            if action['type']=='buy':self.assertEqual(obs['offers'][action['slot']]['price'],0)
            self.assertNotEqual(action['type'],'reroll')
        obs['special_shop']='skill'
        self.assertFalse(any(a['type']=='lock' for a in legal_actions(obs)))

    def test_all_five_action_types_reachable_without_item_rules(self):
        for kind in KINDS:
            values=[0.]*GENOME_DIM
            for k in KINDS:values[KINDS.index(k)*STATE_DIM]=-100.
            values[KINDS.index(kind)*STATE_DIM]=100.
            action=EvolutionPolicy(Genome(tuple(values))).choose(self.observation,rng=random.Random(1),step=0,max_actions=12)
            self.assertEqual(action['type'],kind)

    def test_life_input_can_change_spend_or_end_decision(self):
        values=[0.]*GENOME_DIM
        for kind in KINDS:values[KINDS.index(kind)*STATE_DIM]=-100.
        values[KINDS.index('buy')*STATE_DIM]=-10.
        values[KINDS.index('buy')*STATE_DIM+3]=20.
        values[KINDS.index('end')*STATE_DIM]=0.
        buyer=EvolutionPolicy(Genome(tuple(values)))
        low=deepcopy(self.observation);low['hearts']=1;low['policy_scalars'][2]=1
        self.assertEqual(buyer.choose(low,rng=random.Random(3),step=0,max_actions=12)['type'],'end')
        self.assertEqual(buyer.choose(self.observation,rng=random.Random(3),step=0,max_actions=12)['type'],'buy')

    def test_policy_does_not_mutate_public_state(self):
        obs=deepcopy(self.observation);before=deepcopy(obs)
        a=EvolutionPolicy(Genome.random(random.Random(5)))
        self.assertEqual(a.choose(obs,rng=random.Random(6),step=1,max_actions=12),a.choose(obs,rng=random.Random(6),step=1,max_actions=12))
        self.assertEqual(obs,before)

    def test_dead_and_combat_states_have_no_shopping_actions(self):
        for change in (dict(terminated=True),dict(phase='combat')):
            with self.assertRaises(ValueError):legal_actions(dict(self.observation,**change))


class ArchiveChecks(unittest.TestCase):
    def test_elites_compare_only_terminal_total_wins(self):
        archive=MapElites('epoch0');a,b=Genome.random(random.Random(1)),Genome.random(random.Random(2))
        archive.insert(a,evaluation(1,gold=100000,hearts=5))
        archive.insert(b,evaluation(2,gold=0,hearts=1))
        self.assertEqual(archive.champion().genome,b)
        self.assertFalse(archive.insert(a,evaluation(1)))

    def test_different_cores_and_sources_are_preserved(self):
        archive=MapElites('epoch0');a=Genome.random(random.Random(1))
        for niche in [('a','direct'),('b','direct'),('a','poison_pressure')]:archive.insert(a,evaluation(2,niche=niche))
        self.assertEqual(len(archive.cells),3)

    def test_old_epoch_failed_and_truncated_evaluations_are_rejected(self):
        archive=MapElites('epoch0');a=Genome.random(random.Random(1))
        for row in [dict(evaluation(100),epoch='epoch1'),dict(evaluation(100),all_terminal=False),dict(evaluation(100),errors=['failed'])]:
            with self.assertRaises(ValueError):archive.insert(a,row)

    def test_parent_sampling_is_per_niche_not_proportional_to_quality(self):
        archive=MapElites('epoch0');a,b=Genome.random(random.Random(1)),Genome.random(random.Random(2))
        archive.insert(a,evaluation(0,niche=('a','direct')));archive.insert(b,evaluation(18,niche=('b','direct')))
        rng=random.Random(10);count=sum(archive.parent(rng)==a for _ in range(1000))
        self.assertTrue(400<count<600)


class OpponentChecks(unittest.TestCase):
    def test_entire_games_are_disjoint_and_actual_fight_never_search_case(self):
        repository=pool()
        for purpose in ('fitness','confirmation'):
            for scenario in repository.scenarios([1,2,3],purpose=purpose):
                for actual,panel in zip(scenario.actual,scenario.search):
                    self.assertNotIn(actual.group,{o.group for o in panel})
                    self.assertTrue(all(actual.round==o.round for o in panel))
        groups=repository.groups
        self.assertFalse(groups['search']&groups['fitness']);self.assertFalse(groups['confirmation']&groups['fitness'])

    def test_sealed_placement_holdout_is_rejected(self):
        with self.assertRaises(ValueError):OpponentRepository([dict(group='x',round=1,split='test')])

    def test_history_snapshot_does_not_change_and_confirmation_cannot_feed_back(self):
        repository=pool();old=repository.scenarios([5]);signature=epoch_of(old)
        run=dict(purpose='fitness',terminated=True,error=None,seed=3,turns=[dict(round=1,board=dict(items=[],round=1))])
        repository.add_completed_training_run(run,'policy-a',0)
        self.assertEqual(epoch_of(old),signature)
        self.assertNotEqual(epoch_of(repository.scenarios([5],history_fraction=1)),signature)
        with self.assertRaises(ValueError):repository.add_completed_training_run(dict(run,purpose='confirmation'),'p',0)
        for s in repository.scenarios([5],purpose='confirmation',history_fraction=1):
            self.assertTrue(all(o.source=='human' for o in s.actual))

    def test_past_policy_history_can_be_restored_without_confirmation_feedback(self):
        repository=pool()
        run=dict(purpose='fitness',terminated=True,error=None,seed=3,
            turns=[dict(round=1,board=dict(items=[],storage=[],round=1))])
        repository.add_completed_training_run(run,'policy-a',0)
        record=repository.history_record();restored=pool();restored.restore_history(record)
        self.assertEqual(restored.history_record(),record)
        self.assertEqual(epoch_of(repository.scenarios([1],history_fraction=1)),epoch_of(restored.scenarios([1],history_fraction=1)))
        with self.assertRaises(ValueError):restored.restore_history(dict(record,purpose='network_training'))


class EpisodeContractChecks(unittest.TestCase):
    def test_fifth_loss_is_absorbing_and_inputs_track_actual_hearts(self):
        from backpack_v2.live_shop import LiveShopEnv
        from backpack_v2.purchase_rollout import run_episode,RolloutConfig
        calls=[]
        class EndPolicy:
            def choose(self,obs,**kwargs):
                calls.append(tuple(obs['policy_scalars']));return dict(type='end')
        def battle(env,opponent,seed):
            rnd=env.progress.round;outcome=env.settle(False)
            env.combat_log.append(dict(round=rnd,won=False,combat_time=1))
            return outcome
        with patch('backpack_v2.purchase_rollout.place_inventory',return_value=dict(shop_placement={})),patch.object(LiveShopEnv,'fight_against',battle):
            result=run_episode(EndPolicy(),pool().scenarios([20])[0],ctx=None,
                config=RolloutConfig(diagnostic=False))
        self.assertIsNone(result['error']);self.assertTrue(result['terminated'])
        self.assertEqual((result['rounds'],result['wins'],result['hearts']),(5,0,0))
        self.assertEqual([s[2] for s in calls],[5,4,3,2,1]);self.assertEqual(result['reward'],0)

    def test_invalid_action_is_an_error_never_an_artificial_zero_score(self):
        from backpack_v2.purchase_rollout import run_episode,RolloutConfig
        class BadPolicy:
            def choose(self,*args,**kwargs):return dict(type='buy',slot=999)
        result=run_episode(BadPolicy(),pool().scenarios([20])[0],ctx=None,config=RolloutConfig(diagnostic=False))
        self.assertTrue(result['error']);self.assertFalse(result['terminated']);self.assertNotIn('score',result)


class OriginalStaminaInterfaceChecks(unittest.TestCase):
    def test_active_bag_refresh_uses_original_formula_without_changing_base(self):
        from backpack_v2.live_shop import LiveShopEnv
        from backpack_v2.shop_runtime import ShopRuntime
        from native_sim.sim import get_simulator
        from backpack_v2.board_ops import assemble_for_sim
        env=LiveShopEnv()
        env.storage.append(env._entry('Stamina Sack'))
        sack=env.storage.pop();sack.update(at=[0,0],r=0);env.items.append(sack)
        env.adopt_layout(env.inventory_state())
        rt=ShopRuntime(env)
        with rt.active():
            rt.game.PLAYER.changeBaseMaxStamina();rt.flush()
            self.assertEqual(rt.game.PLAYER.getMaxStamina(),6)
            self.assertEqual(env.base_stamina,5)
        board=env.inventory_state();sim=get_simulator()
        result,log=sim.run_diagnostic(assemble_for_sim(board),assemble_for_sim(board),horizon_s=.1,
            live_deferred=True,formal_ev_gate=500000,seed=7)
        self.assertFalse(result.timed_out)
        self.assertEqual(log['resources']['self']['maximum']['stamina'],6)
        env.sell('items',len(env.items)-1)
        rt=ShopRuntime(env)
        with rt.active():
            rt.game.PLAYER.changeBaseMaxStamina();rt.flush()
            self.assertEqual(rt.game.PLAYER.getMaxStamina(),5)
            self.assertEqual(env.base_stamina,5)

    def test_socketed_recipe_ingredient_removed_once_before_host(self):
        from backpack_v2.test_live_shop import fixture,advance,unlock_for_crafting
        env=fixture([('Pan',0,0,['Corrupted Crystal'])])
        unlock_for_crafting(env);advance(env)
        self.assertEqual(env.owned()['Corrupted Crystal'],0)
        self.assertEqual(env.owned()['Pan'],0)
        self.assertEqual(env.owned()['Pandamonium'],1)

    def test_generic_affected_value_callback_works_on_inventory_add(self):
        from backpack_v2.test_live_shop import fixture
        from backpack_v2.shop_runtime import ShopRuntime
        env=fixture([('Lucky Cat',1,1),('Wooden Sword',1,3)])
        rt=ShopRuntime(env)
        with rt.active():
            cat=next(i for i in rt.inventory.getItems() if i.entry['id']=='Lucky Cat')
            self.assertGreaterEqual(cat.getAffectedGoldValue(),0)
            self.assertGreater(rt.shop.getSaleChance(),.1)

    def test_selling_linked_card_clears_deck_references_before_next_shop_action(self):
        from backpack_v2.test_live_shop import fixture
        from backpack_v2.shop_runtime import ShopRuntime
        env=fixture([('Deck of Cards',4,0),('The Lovers',2,0),('Ace of Spades',0,0)])
        env.sell('items',next(i for i,e in enumerate(env.items) if e['id']=='The Lovers'))
        # Reconstructing the runtime reads persisted item references. A stale
        # reference used to crash here on the next unrelated purchase/reroll.
        rt=ShopRuntime(env)
        with rt.active():
            deck=next(i for i in rt.inventory.getItems() if i.entry['id']=='Deck of Cards')
            self.assertEqual(deck.cards,[])
        env.reroll()

    def test_rejected_speculative_candidate_retains_actual_inventory(self):
        from backpack_v2.live_shop import LiveShopEnv
        from backpack_v2.shop_solver import place_inventory
        env=LiveShopEnv();before=env.owned();board=env.inventory_state()
        with patch('backpack_v2.shop_solver.solve_state',side_effect=ValueError('equipment instances or total gems changed')):
            result=place_inventory(env,[board],ctx=None,budget_s=.6,speed='quick')
        self.assertEqual(env.owned(),before)
        self.assertEqual(result['origin'],'shop_inventory_guard');self.assertIsNone(result['win_rate'])
        self.assertIn('rejected_search_candidate',result['shop_placement'])


if __name__=='__main__':unittest.main()
