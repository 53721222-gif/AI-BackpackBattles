import copy
import unittest
import numpy as np
from backpack_ai.relations import features
from backpack_ai.combat_training import mutate
from backpack_ai.board import validate_layout
from engine.data import load_items
from simulator.gd_core_engine import runtime_data


class RelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=load_items();cls.runtime=runtime_data()
        cls.index={n:i+1 for i,n in enumerate(sorted(cls.db))}

    def state(self):
        return {'character':'Ranger','round':5,'health_override':70,'items':[
            {'id':'Leather Bag','at':[2,2],'r':0},
            {'id':'Pan','at':[2,2],'r':0},
            {'id':'Carrot','at':[2,2],'r':0}]}

    def test_translation_preserves_graph(self):
        a=self.state();b=copy.deepcopy(a)
        for e in b['items']:e['at']=[v+1 for v in e['at']]
        for x,y in zip(features(a,self.db,self.runtime,self.index),features(b,self.db,self.runtime,self.index)):
            np.testing.assert_array_equal(x,y)

    def test_exact_rotated_stars_and_bag_coverage(self):
        a=self.state();_,_,_,edges,_=features(a,self.db,self.runtime,self.index)
        self.assertEqual(edges[1,2,4],.5) # Carrot sits on Pan's primary star.
        self.assertEqual(edges[0,2,10],1) # Fully inside Leather Bag.
        b=copy.deepcopy(a);b['items'][1]['r']=180
        _,_,_,other,_=features(b,self.db,self.runtime,self.index)
        self.assertFalse(np.array_equal(edges,other))

    def test_local_search_keeps_bindings_and_support(self):
        import random
        a={'character':'Ranger','round':5,'items':[
            {'id':'Leather Bag','at':[2,2],'r':0},
            {'id':'Wooden Sword','at':[2,2],'r':0,'gems':[None,'Chipped Ruby']}]}
        b=mutate(a,self.db,random.Random(7),steps=500)
        self.assertTrue(validate_layout(b['items'],self.db).valid)
        self.assertEqual(b['items'][1]['gems'],a['items'][1]['gems'])
        self.assertEqual(len(b['items']),len(a['items']))

    def test_unsupported_cells_rejected(self):
        self.assertFalse(validate_layout([{'id':'Carrot','at':[1,1],'r':0}],self.db).valid)
