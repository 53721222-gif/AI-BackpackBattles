import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from backpack_ai.board import validate_layout
from backpack_ai.combat_training import choose_states, train_value, cold_start_candidates_for, replay_config_matches
from backpack_ai.inference import solve_layout
from backpack_ai.relations import features
from backpack_ai.value import LayoutValue, collate, VALUE_KIND
from engine.data import load_characters, load_items
from simulator.gd_core_engine import runtime_data


class ValuePipelineTests(unittest.TestCase):
    def test_replay_resume_accepts_only_worker_count_change(self):
        saved = {'workers': 6, 'seed': 521, 'candidates': 32}
        self.assertTrue(replay_config_matches(saved, {**saved, 'workers': 2}))
        self.assertFalse(replay_config_matches(saved, {**saved, 'seed': 522}))
        self.assertFalse(replay_config_matches(saved, {**saved, 'candidates': 16}))

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.db = load_items()
        cls.characters = load_characters()
        cls.runtime = runtime_data()
        cls.index = {n: i+1 for i, n in enumerate(sorted(cls.db))}

    def state(self):
        return {'version': 2, 'character': 'Ranger', 'round': 5, 'items': [
            {'id': 'Leather Bag', 'at': [2, 2], 'r': 0},
            {'id': 'Wooden Sword', 'at': [2, 2], 'r': 0, 'gems': ['Chipped Ruby']},
            {'id': 'Carrot', 'at': [2, 3], 'r': 0}]}

    def test_value_is_translation_and_permutation_invariant(self):
        a = self.state()
        b = copy.deepcopy(a)
        for item in b['items']:
            item['at'] = [v+1 for v in item['at']]
        b['items'].reverse()
        model = LayoutValue(len(self.index)).eval()
        with torch.no_grad():
            pred = model(*collate([features(s, self.db, self.runtime, self.index)
                                   for s in (a, b)], 'cpu'))
        torch.testing.assert_close(pred[0], pred[1], rtol=1e-5, atol=1e-6)

    def test_storage_inventory_is_encoded_and_separate_from_relations(self):
        a = self.state(); b = copy.deepcopy(a)
        stored = b['items'].pop()
        b['storage'] = [stored]
        fa = features(a, self.db, self.runtime, self.index)
        fb = features(b, self.db, self.runtime, self.index)
        self.assertEqual(len(fa[0]), len(fb[0]))
        self.assertEqual(fb[2][-1, 34], 0)
        self.assertEqual(float(fb[3][-1].sum()), 0)
        model = LayoutValue(len(self.index)).eval()
        with torch.no_grad():
            pa = model(*collate([fa], 'cpu'))
            pb = model(*collate([fb], 'cpu'))
        self.assertNotEqual(float(pa), float(pb))

    def test_solve_loads_value_and_preserves_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'value.pt'
            torch.save({'kind': VALUE_KIND, 'item_to_idx': self.index,
                        'model': LayoutValue(len(self.index)).state_dict()}, checkpoint)
            out = solve_layout(self.state(), self.db, self.characters,
                               value_checkpoint=str(checkpoint), count=4)
        self.assertEqual(out['status'], 'ok')
        self.assertTrue(out['search']['value_logits'])
        self.assertTrue(validate_layout(out['layout'], self.db).valid)
        self.assertCountEqual([e['id'] for e in out['layout']+out['storage']],
                              [e['id'] for e in self.state()['items']])
        sword = next(e for e in out['layout']+out['storage'] if e['id']=='Wooden Sword')
        self.assertEqual(sword['gems'], ['Chipped Ruby'])

    def test_solve_from_inventory_without_coordinates(self):
        from backpack_ai.inference import solve_layout
        state = self.state()
        for item in state['items']:
            item.pop('at'); item.pop('r')
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'value.pt'
            torch.save({'kind': VALUE_KIND, 'item_to_idx': self.index,
                        'model': LayoutValue(len(self.index)).state_dict()}, checkpoint)
            out = solve_layout(state, self.db, self.characters,
                               value_checkpoint=str(checkpoint), count=8)
        self.assertTrue(validate_layout(out['layout'], self.db).valid)
        self.assertTrue(all('at' in x for x in out['layout']))
        self.assertCountEqual([e['id'] for e in out['layout']+out['storage']],
                              [e['id'] for e in state['items']])
        self.assertIsNone(out['evaluation'])

    def test_no_silent_nested_contents_or_bad_gems(self):
        a = self.state();a['items'][1]['in'] = 0
        with self.assertRaisesRegex(ValueError, '容器'):
            solve_layout(a, self.db, self.characters)
        a = self.state();a['items'][1]['gems'] = ['Carrot']
        with self.assertRaisesRegex(ValueError, '不是宝石'):
            solve_layout(a, self.db, self.characters)

    def test_solve_ignores_input_layout_even_when_legal(self):
        a = self.state()
        b = copy.deepcopy(a)
        for e in b['items']:
            e.pop('at'); e.pop('r')
        first = solve_layout(a, self.db, self.characters, count=4, seed=72)
        second = solve_layout(b, self.db, self.characters, count=4, seed=72)
        self.assertEqual(first['layout'], second['layout'])
        self.assertEqual(first['storage'], second['storage'])
        self.assertTrue(first['search']['cold_start'])

    def test_distinct_runs_and_no_split_leakage(self):
        pool = [{'run': f'{split}-{run}', 'split': split, 'round': rnd}
                for split in ('train', 'validation') for run in range(10)
                for rnd in (3, 4, 5)]
        states = choose_states(pool, 4, 2, 3, 17)
        self.assertEqual(len({s['run'] for s in states}), 9)
        self.assertEqual(sum(s['stage_split']=='test' for s in states), 3)
        self.assertTrue(all(s['split']=='train' for s in states if s['stage_split']=='train'))

    def test_checkpoint_resume_and_source_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'manifest.json').write_text(json.dumps({'states':[{}, {}]}))
            for i, split in enumerate(('train', 'validation')):
                state = self.state()
                results = [{'layout': state, 'wins': 3, 'fights': 4}]
                (root/f'state-{i:05d}.json').write_text(json.dumps(
                    {'run':str(i), 'split':split, 'results':results}))
            checkpoint = root/'value.pt'
            train_value(root, checkpoint, epochs=1, device='cpu')
            train_value(root, checkpoint, epochs=1, device='cpu', resume=True)
            state = torch.load(checkpoint, weights_only=False, map_location='cpu')
            self.assertEqual(state['epoch'], 2)
            self.assertEqual(len(state['history']), 2)
            changed = root/'state-00000.json'
            changed.write_text(changed.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'content mismatch'):
                train_value(root, checkpoint, epochs=1, device='cpu', resume=True)

    def test_reservoir_restores_class_bucket_counts(self):
        from backpack_ai.pool import build_pool
        from backpack_ai.cli import _maps
        maps = _maps()
        gid = next(k for k,v in maps['index_to_name'].items() if v=='Leather Bag')
        rows = [{'corpus_key':f'pool-{i}', 'entry_version':'1.1.9', 'rating':400,
                 'class':0 if i<20 else 1,
                 'rounds':[{'health':30, 'stamina':5,
                            'items':[{'gid':int(gid),'x':0,'y':0,'f':0}]}]}
                for i in range(30)]
        with tempfile.TemporaryDirectory() as tmp, patch('backpack_ai.pool.iter_rows', return_value=iter(rows)):
            snapshots, audit = build_pool(Path(tmp), self.db, maps, capacity=2)
        self.assertEqual(sum(s['pool_weight'] for s in snapshots), 30)
        self.assertEqual(sum(s['pool_weight'] for s in snapshots if s['character']=='Ranger'), 20)
        self.assertLessEqual(len(snapshots), 8) # two splits, two classes, capacity two

    def test_cumulative_training_excludes_all_test_runs_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/'a', Path(tmp)/'b']
            for root in roots:
                root.mkdir()
                (root/'manifest.json').write_text(json.dumps({'states':[{}, {}, {}]}))
                for i, split in enumerate(('train','validation','test')):
                    # Test results are deliberately not encodable: reading them
                    # as training features would fail rather than leak silently.
                    results=([{'layout':self.state(),'wins':2,'fights':4}]
                             if split != 'test' else [{'layout':{'items':[{'id':'unknown'}]}}])
                    (root/f'state-{i:05d}.json').write_text(json.dumps(
                        {'run':f'{root.name}-{i}', 'split':split, 'results':results}))
            checkpoint=Path(tmp)/'combined.pt'
            train_value(','.join(map(str,roots)), checkpoint, epochs=1, device='cpu')
            meta=torch.load(checkpoint, weights_only=False, map_location='cpu')['metadata']
            self.assertEqual(meta['train_runs'],2)
            self.assertEqual(meta['validation_runs'],2)
            self.assertEqual(meta['test_runs_excluded'],2)
            path=roots[1]/'state-00002.json'
            row=json.loads(path.read_text());row['run']='a-0'
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'duplicate run'):
                train_value(','.join(map(str,roots)), checkpoint, epochs=1, device='cpu')

    def test_reference_requires_paired_evidence(self):
        from backpack_ai.search import select_with_reference
        human = {'layout': {'method':'human'}, 'wins':10, 'outcomes':[1]*10+[0]*14}
        small = {'layout': {'method':'mutation'}, 'wins':11, 'outcomes':[1]*11+[0]*13}
        chosen = select_with_reference([small, human])
        self.assertTrue(chosen['reference_guard']['kept_reference'])
        strong = {'layout': {'method':'mutation'}, 'wins':24, 'outcomes':[1]*24}
        chosen = select_with_reference([strong, human])
        self.assertFalse(chosen['reference_guard']['kept_reference'])

    def test_cold_candidates_ignore_human_coordinates(self):
        from simulator.gd_core_engine import runtime_data
        state = self.state()
        for item in state['items']:
            item.pop('at')
            item.pop('r')
        first = cold_start_candidates_for(state, self.db, self.runtime, self.index, 8, 91)
        with_coordinates = copy.deepcopy(state)
        for i,item in enumerate(with_coordinates['items']):
            item['at'] = [i, i]
            item['r'] = 90
        second = cold_start_candidates_for(with_coordinates, self.db, self.runtime, self.index, 8, 91)
        self.assertEqual([[(e['id'],e['at'],e['r']) for e in x['items']] for x in first],
                         [[(e['id'],e['at'],e['r']) for e in x['items']] for x in second])
        self.assertTrue(all(validate_layout(x['items'], self.db).valid for x in first))
        seen=[]
        def policy(entry, payload):
            seen.append((entry['id'], all('at' not in x for x in payload['items'])))
            return {}
        cold_start_candidates_for(with_coordinates, self.db, self.runtime, self.index,
                                  8, 91, policy)
        self.assertTrue(seen)
        self.assertTrue(all(no_coordinates for _,no_coordinates in seen))

    def test_cold_evaluation_includes_human_only_as_reference(self):
        from backpack_ai.combat_evaluation import summarize, with_state_context
        row = {'character':'Ranger','round':5,'results':[
            {'layout':{'method':'ai_value'},'wins':2,'fights':4,'win_rate':.5,'by_class':{}},
            {'layout':{'method':'human_reference'},'wins':3,'fights':4,'win_rate':.75,'by_class':{}}]}
        report = summarize([row])
        self.assertIn('human_reference', report['methods'])
        self.assertEqual(report['paired']['ai_value - human_reference']['mean_difference'],-.25)
        state={'character':'Ranger','round':5,'health_override':73,
               'snapshot_stamina':7,'class_modifiers':{'stamina':7},'items':[]}
        ref=with_state_context({'items':[{'id':'Sword','at':[0,0]}]},state,'human_reference')
        self.assertEqual(ref['health_override'],73)
        self.assertEqual(ref['snapshot_stamina'],7)

    def test_impossible_bag_area_is_explicit(self):
        from backpack_ai.search import propose_layout
        with self.assertRaisesRegex(ValueError, '全部背包占格'):
            propose_layout({'items':[{'id':'Leather Bag'} for _ in range(16)]}, self.db)

    def test_evaluation_pairs_against_mean_of_each_inventory(self):
        from backpack_ai.combat_evaluation import summarize
        def result(method, rate):
            return {'layout':{'method':method}, 'wins':int(rate*4),
                    'fights':4, 'win_rate':rate, 'by_class':{}}
        rows=[{'run':'a', 'character':'Ranger', 'round':5, 'results':[
            result('cold_random',0),result('cold_random',1),result('ai_value',.75)]},
              {'run':'b', 'character':'Ranger', 'round':5, 'results':[
            result('cold_random',0),result('ai_value',.25)]}]
        report=summarize(rows)
        self.assertEqual(report['paired']['ai_value - cold_random']['mean_difference'], .25)
        self.assertEqual(report['methods']['cold_random']['run_mean_win_rate'], .25)
        reversed_rows=copy.deepcopy(rows)
        reversed_rows[0]['results'].reverse()
        self.assertEqual(report, summarize(reversed_rows))


if __name__ == '__main__':
    unittest.main()
