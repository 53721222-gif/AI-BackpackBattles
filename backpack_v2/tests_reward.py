import random
import unittest

import torch

from backpack_v2.board_ops import is_valid_layout_fast
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.late_ops import anchor_repairs
from backpack_v2.semantics import get_catalog
from backpack_v2.reward_policy import Action, Library, RewardPolicy, cold_inventory, mine, propose
from backpack_v2.reward_eval import contrast


class RewardTests(unittest.TestCase):
    def test_cold_input_drops_coordinates_order_and_storage_decision(self):
        b = _board([('Wooden Sword',0,0),('Healing Herbs',1,1)])
        entries = list(reversed(b['items']))
        shuffled = {**b,'items':entries[2:],'storage':entries[:2]}
        self.assertEqual(cold_inventory(b),cold_inventory(shuffled))

    def test_retrieval_preserves_relative_stars_and_never_indexes_target(self):
        b = _board([('Holy Spear',0,0),('Healing Herbs',0,2)])
        # Controlled seam with two separate Fanny Packs beneath the weapon.
        b['items'] = [{'id':'Fanny Pack','at':[r,0],'r':0,'gems':[]} for r in (0,1)]
        b['items'].append({'id':'Wooden Sword','r':0,'at':[0,0],'gems':[]})
        library = Library(mine([b]))
        expected = (('Wooden Sword',0,0,0),('Fanny Pack',0,0,0),('Fanny Pack',1,0,0))
        relations = library.matches((('Fanny Pack',2),('Wooden Sword',1)))
        self.assertTrue(any(members==expected for members,_,_ in relations))
        short = library.matches((('Fanny Pack',1),('Wooden Sword',1)))
        self.assertFalse(any(members==expected for members,_,_ in short))

    def test_stamina_sack_does_not_create_a_positional_target(self):
        board = {'items':[{'id':'Stamina Sack','at':[0,0]},
                          {'id':'Leather Bag','at':[0,1]},
                          {'id':'Wooden Sword','at':[0,1]}],'storage':[]}
        self.assertTrue(is_valid_layout_fast(board['items']))
        self.assertEqual(list(anchor_repairs(board,random.Random(7),get_catalog())),[])
        self.assertTrue(list(anchor_repairs(board,random.Random(7),get_catalog(),legacy_stamina=True)))

    def test_policy_gradient_reaches_sampled_choices(self):
        torch.manual_seed(17)
        b = _board([('Wooden Sword',0,0,['Chipped Topaz']),('Garlic',0,1)])
        model = RewardPolicy()
        result, path = propose(b,random.Random(17),Library([]),model)
        self.assertTrue(is_valid_layout_fast(result['items'],result['storage']))
        check_gem_inventory(result,b)
        (-torch.stack(path).sum()*.125).backward()
        self.assertGreater(model.net[-1].weight.grad.abs().sum().item(),0)

    def test_same_footprint_assignment_keeps_sockets_and_legal_layers(self):
        from backpack_v2.relation_assignment import Slots
        b = _board([('Wooden Sword',0,0,['Chipped Topaz']),('Garlic',0,2),('Healing Herbs',3,4)])
        slots = Slots(b)
        rng = random.Random(43)
        for _ in range(6):
            altered = slots.pack(slots.randomize(rng))
            self.assertTrue(is_valid_layout_fast(altered['items']))
            self.assertEqual([(e['id'],e['gems']) for e in b['items']],
                             [(e['id'],e['gems']) for e in altered['items']])

    def test_ordered_socket_host_representation(self):
        torch.manual_seed(12)
        net = RewardPolicy()
        torch.nn.init.normal_(net.net[-1].weight)
        def swap(gems):
            return Action('swap',[],[{'id':host,'gems':[gem]} for host,gem in zip(('Hammer','Corrupted Armor'),gems)])
        gems = ('Chipped Topaz','Chipped Emerald')
        values = net([swap(gems),swap(reversed(gems))],[],17,5)
        self.assertFalse(torch.isclose(*values).item())

    def test_bag_retiling_preserves_cells_items_and_stored_instances(self):
        from backpack_v2.bag_assignment import layers, retile
        board = _board([('Wooden Sword',0,0,['Chipped Topaz'])])
        board['items'] = [
            {'id':'Fanny Pack','at':[0,0],'r':0,'gems':[]},
            {'id':'Fanny Pack','at':[1,0],'r':0,'gems':[]}, board['items'][-1]]
        board['storage'] = [{'id':'Healing Herbs','gems':[]}]
        result = retile(board,{},random.Random(17))
        self.assertIsNotNone(result)
        self.assertEqual(result['items'][-1],board['items'][-1])
        self.assertEqual(result['storage'],board['storage'])
        for layout in (result, board):
            bags, _ = layers(layout)
            self.assertEqual(len(bags['Fanny Pack']),2)
        original, _ = layers(board)
        final, _ = layers(result)
        self.assertEqual(sum(mask for _,_,mask in original['Fanny Pack']),
                         sum(mask for _,_,mask in final['Fanny Pack']))

    def test_group_repair_restores_a_spear_star_and_keeps_distant_items(self):
        from backpack_v2.board_ops import get_placement_table
        from backpack_v2.core_repair import contact_features, repair
        cat = get_catalog()
        board = _board([('Healing Herbs',1,2), ('Garlic',4,7),
                        ('Holy Spear',2,2,['Chipped Topaz'])])
        anchor_index = len(board['items']) - 1
        spear = cat.spec_of('Holy Spear')
        target = next(p for p in get_placement_table().get(spear.idx) if (p.r,p.c,p.rot_deg)==(2,2,0))
        changed = repair(board, anchor_index, target, random.Random(17))
        self.assertIsNotNone(changed)
        self.assertEqual(contact_features(board, anchor_index, cat)[0], 3)
        self.assertEqual(contact_features(changed, anchor_index, cat)[0], 4)
        self.assertEqual(changed['items'][-2:], board['items'][-2:])
        self.assertTrue(is_valid_layout_fast(changed['items'], changed['storage']))
        check_gem_inventory(changed, board)

    def test_card_routes_connect_owned_cards_and_preserve_fixture_inventory(self):
        from backpack_v2.card_route_experiment import card_count, shorten
        from backpack_v2.card_routes import card_candidates
        board = _board([('Deck of Cards',4,0), ('Healing Herbs',3,0),
                        ('Wooden Sword',4,1), ('The Lovers',0,0)])
        board['storage'] = [{'id':'The Fool','gems':[]},{'id':'Darkest Lotus','gems':[]}]
        self.assertEqual(card_count(board),0)
        rebuilt, length, _, _ = next(card_candidates(board,random.Random(22)))
        self.assertEqual(card_count(rebuilt),length)
        self.assertEqual(length,3)
        self.assertTrue(is_valid_layout_fast(rebuilt['items'],rebuilt['storage']))
        shortened = shorten(rebuilt,1)
        self.assertEqual(card_count(shortened),1)
        check_gem_inventory(rebuilt,board)
        check_gem_inventory(shortened,board)

    def test_conditional_card_routes_leave_complete_chains_alone(self):
        import time
        from backpack_v2.card_repair_integrated import CardRepair
        from backpack_v2.card_route_experiment import card_count
        from backpack_v2.card_routes import card_candidates
        board = _board([('Deck of Cards',4,0), ('The Lovers',0,0)])
        board['storage'] = [{'id':'The Fool','gems':[]}]
        complete, _, _, _ = next(card_candidates(board,random.Random(22)))
        repair = CardRepair(board,17)
        self.assertEqual(list(repair(complete,time.monotonic()+5)),[])
        self.assertEqual(repair.parent_lengths,[])
        rebuilt = next(repair(board,time.monotonic()+5))
        self.assertEqual(card_count(rebuilt),2)
        self.assertEqual(repair.parent_lengths,[0])

    def test_spear_patch_increases_effective_stars_without_dropping_items(self):
        from backpack_v2.spear_repair import spear_candidates, spear_slots
        board = _board([('Healing Herbs',1,2), ('Garlic',4,7),
                        ('Holy Spear',2,2,['Chipped Topaz'])])
        i = len(board['items']) - 1
        result = next(spear_candidates(board,random.Random(17)))
        self.assertEqual(spear_slots(board,i),3)
        self.assertEqual(spear_slots(result,i),4)
        self.assertEqual([e['id'] for e in result['items']], [e['id'] for e in board['items']])
        self.assertEqual(result['storage'],board['storage'])
        check_gem_inventory(result,board)

    def test_unpaired_schedule_is_rejected(self):
        row = {'round':17,'group':'g','shortlist':8,'online':[0]*128,'schedule':'s'}
        with self.assertRaises(RuntimeError):
            contrast({'x':{'B':row,'A':{**row,'schedule':'t'}}},'B','A','online',16,18)


if __name__=='__main__':
    unittest.main()
