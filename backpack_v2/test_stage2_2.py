"""Offline named fixtures test generic Stage2.2 mechanisms, never online rules."""
from copy import deepcopy
import random
import time
import unittest
from unittest.mock import patch

from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.resource_repair21 import (gem_bundle,focused_opportunities,focused_consensus,
                                          ResourceRepair22,profiles)
from backpack_v2.test_stage2_1 import empty_log


class Stage22Checks(unittest.TestCase):
    def board(self):
        b=_board([('War Scythe',0,0),('King Goobert',0,4),('Crown',4,4)])
        b['gem_pool']=['Chipped Topaz']*3+['Corrupted Crystal']*2+['Flawless Sapphire','Chipped Amethyst']
        return b

    def test_all_seven_owned_gems_can_be_installed_jointly(self):
        b=self.board();logs=[empty_log(b,12) for _ in range(4)]
        a,info=gem_bundle(b,logs,profiles(),{'armor':1},{12:1},'balanced',random.Random(2),
                          time.monotonic()+2,max_moves=None)
        self.assertIsNotNone(a,info);check_gem_inventory(a,b)
        self.assertEqual(info['moves'],7);self.assertEqual(a['gem_pool'],[])
        self.assertEqual(a['items'][12]['gems'].count('Chipped Topaz'),3)
        self.assertEqual(a['items'][13]['gems'].count('Corrupted Crystal'),2)

    def test_no_inventory_opportunity_skips_without_worker(self):
        b=_board([('Wooden Sword',0,0)])
        with patch('backpack_v2.resource_repair21.RepairWorker.ready',side_effect=AssertionError('must not start')):
            engine=ResourceRepair22(seed=17)
            self.assertEqual(engine.propose_early(b,[],deadline=time.monotonic()+2),[])
        self.assertEqual(engine.diagnostic_fights,0);self.assertEqual(engine.records[0]['attempted_bundles'],0)

    def test_all_four_fights_must_agree(self):
        b=self.board();logs=[empty_log(b,12) for _ in range(4)]
        for log in logs:
            log['items'][12]['activations']=4
            log['resources']={'opponent':{'maximum':{'health':150}}}
        self.assertTrue(focused_opportunities(b,profiles()))
        requests,_,core=focused_consensus(b,logs,profiles());self.assertTrue(requests);self.assertIn(12,core)
        bad=deepcopy(logs);bad[-1]['items'][12]['activations']=0
        self.assertEqual(focused_consensus(b,bad,profiles())[0],[])
        self.assertEqual(focused_consensus(b,logs[:3],profiles())[0],[])

    def test_distributed_damage_is_not_a_core_gap(self):
        b=self.board();logs=[empty_log(b,12) for _ in range(4)]
        # Several other attack weapons dilute the nominal whole-inventory gain.
        b['items'].extend([{'id':'War Scythe','at':[4,0],'r':0,'gems':[]}])
        logs=[empty_log(b,12) for _ in range(4)]
        for log in logs:
            log['items'][12]['activations']=4;log['items'][13]['damage']=90
            log['resources']={'opponent':{'maximum':{'health':150}}}
        self.assertFalse(focused_consensus(b,logs,profiles())[0])

    def test_small_absolute_damage_is_not_a_core_even_with_full_share(self):
        b=self.board();logs=[empty_log(b,12) for _ in range(4)]
        b['gem_pool']=[]
        for log in logs:
            log['items'][12]['activations']=4
            log['resources']={'opponent':{'maximum':{'health':500}}}
        with patch('backpack_v2.resource_repair21.focused_opportunities',return_value={12:dict(
                estimated_inventory_attack_gain=0,bag_gap=True)}):
            self.assertFalse(focused_consensus(b,logs,profiles())[0])

    def test_one_resistant_opponent_does_not_veto_median_magnitude(self):
        b=self.board();logs=[empty_log(b,12) for _ in range(4)]
        for log in logs:
            log['items'][12]['activations']=4
            log['resources']={'opponent':{'maximum':{'health':150}}}
        logs[0]['items'][12]['damage']=12
        with patch('backpack_v2.resource_repair21.focused_opportunities',return_value={12:dict(
                estimated_inventory_attack_gain=0,bag_gap=True)}):
            requests,_,_=focused_consensus(b,logs,profiles())
        self.assertTrue(requests);self.assertTrue(requests[0]['confirmed_bag_gap'])
        self.assertFalse(requests[0]['gem_gap'])

    def test_gem_gap_does_not_require_damage_before_missing_gems_are_installed(self):
        b=self.board();logs=[empty_log(b) for _ in range(4)]
        for log in logs:
            log['items'][12]['activations']=4
            log['resources']={'opponent':{'maximum':{'health':500}}}
        requests,_,_=focused_consensus(b,logs,profiles())
        self.assertTrue(requests);self.assertTrue(requests[0]['gem_gap'])
        self.assertFalse(requests[0]['confirmed_bag_gap'])

    def test_card_or_empty_star_failure_alone_does_not_trigger(self):
        b=self.board();logs=[empty_log(b) for _ in range(4)]
        for log in logs:log['resources']={'opponent':{'maximum':{'health':150}}}
        with patch('backpack_v2.resource_repair21.consensus',return_value=([{'kind':'card'}],{},{})):
            self.assertEqual(focused_consensus(b,logs,profiles())[0],[])


if __name__=='__main__':unittest.main()
