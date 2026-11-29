"""Unit tests for zero-hardcoding, zero-leakage, and HumanPriorNet invariants."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from backpack_v2.human_prior_data import PRIOR_DIR, ROOT, V6_PROTOCOL, _simulate_results
from backpack_v2.human_prior_model import (
    PRIOR_CAND_DIM,
    PRIOR_GLOBAL_DIM,
    PRIOR_TOKEN_DIM,
    HumanPriorNet,
    PriorCatalog,
)
from backpack_v2.semantics import get_catalog


class HumanPriorTests(unittest.TestCase):
    def test_zero_hardcoded_item_literals(self):
        keys = {s.key for s in get_catalog().specs}
        hits = []
        for path in (ROOT / "backpack_v2").glob("human_prior_*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in keys:
                    hits.append((str(path.name), node.lineno, node.value))
        self.assertEqual(hits, [])

    def test_simulate_results_padding_and_termination(self):
        # 14-round loss run padded with 3s
        res = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 3, 3, 3, 3]
        ok, wins, hearts, alive, per_r = _simulate_results(res, 14)
        self.assertTrue(ok)
        self.assertEqual(wins, 8)
        self.assertEqual(hearts, 0)
        self.assertFalse(alive)
        self.assertEqual(len(per_r), 14)

        # 18-round surviving run
        res18 = [0] * 15 + [1] * 3
        ok18, wins18, hearts18, alive18, _ = _simulate_results(res18, 18)
        self.assertTrue(ok18)
        self.assertEqual(wins18, 15)
        self.assertGreater(hearts18, 0)
        self.assertTrue(alive18)

    def test_model_shapes_and_padding_invariance(self):
        torch.manual_seed(7)
        model = HumanPriorNet()
        model.eval()
        g = torch.randn(1, PRIOR_GLOBAL_DIM)
        tok = torch.randn(1, 4, PRIOR_TOKEN_DIM)
        tm = torch.tensor([[True, True, True, False]])
        tok_alt = tok.clone()
        tok_alt[0, 3] = 99.0  # Masked position must have zero effect

        with torch.no_grad():
            p1 = model.potential(g, tok, tm)
            p2 = model.potential(g, tok_alt, tm)
            w1, r1, b1, i1 = model.forward_value(g, tok, tm)
            cand = torch.randn(1, 5, PRIOR_CAND_DIM)
            sc = model.score_candidates(b1, cand)
            sl = model.score_sell(b1, i1)
        self.assertAlmostEqual(float(p1[0]), float(p2[0]), places=5)
        self.assertEqual(sc.shape, (1, 5))
        self.assertEqual(sl.shape, (1, 4))
        self.assertTrue(torch.isfinite(w1).all() and torch.isfinite(r1).all())

    def test_prior_catalog_encoding_has_no_nan(self):
        pcat = PriorCatalog()
        sample_keys = [pcat.reaper_pool[0], pcat.reaper_pool[min(5, len(pcat.reaper_pool) - 1)]]
        entries = [{"id": k, "at": [0, 0], "r": 0, "gems": []} for k in sample_keys]
        g, tokens, tkeys = pcat.encode_board(
            entries, round_no=1, prior_wins=0, hearts=5, stamina=5.0, rating_norm=0.9
        )
        self.assertEqual(g.shape, (PRIOR_GLOBAL_DIM,))
        self.assertEqual(tokens.shape, (2, PRIOR_TOKEN_DIM))
        self.assertEqual(len(tkeys), 2)
        self.assertTrue(np.isfinite(g).all() and np.isfinite(tokens).all())


if __name__ == "__main__":
    unittest.main()
