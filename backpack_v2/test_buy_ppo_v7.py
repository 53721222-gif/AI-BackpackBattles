"""Unit tests for v7 Anti-Collapse PPO: zero-hardcoding, R8 uniform KL, anchor KL, and PBRS."""
import ast
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from backpack_v2.buy_ppo_features import KINDS
from backpack_v2.buy_ppo_v3_features import ACTION_V3_DIM, GLOBAL_V3_DIM
from backpack_v2.buy_ppo_v4_features import TOKEN_DIM
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.buy_ppo_v7_train import (
    ConfigV7,
    _anchor_kl_terms,
    advantages_v7,
    config_at,
    update,
)
from backpack_v2.semantics import get_catalog

ROOT = Path(__file__).resolve().parents[1]


def _make_episodes(model, *, with_subclass: bool = True):
    result = []
    for e in range(2):
        rows = []
        for i in range(8):
            g = np.random.default_rng(100 + e * 8 + i).normal(size=GLOBAL_V3_DIM).astype(np.float32)
            a = np.random.default_rng(200 + i).normal(size=(5, ACTION_V3_DIM)).astype(np.float32)
            # Mark first 3 candidates as 'buy', last 2 as 'sell' / 'end'
            a[:, : len(KINDS)] = 0.0
            a[:3, KINDS.index("buy")] = 1.0
            a[3, KINDS.index("sell")] = 1.0
            a[4, KINDS.index("end")] = 1.0
            mask = np.ones(5, dtype=bool)
            tokens = np.random.default_rng(300 + e * 8 + i).normal(size=(3, TOKEN_DIM)).astype(np.float32)
            tm = np.ones(3, dtype=bool)
            with torch.no_grad():
                logits, value = model(*[torch.from_numpy(x) for x in (g, a, mask, tokens, tm)])
            rows.append(
                dict(
                    g=g,
                    a=a,
                    mask=mask,
                    tokens=tokens,
                    token_mask=tm,
                    index=0,
                    logp=float(Categorical(logits=logits).log_prob(torch.tensor([0]))),
                    value=float(value[0]),
                    round=i // 4 + 1,
                    reward=float((1 if e else -1) if i == 7 else 0),
                    shaping_reward=float(0.1 if i == 3 else 0.0),
                    done=i == 7,
                    is_subclass=bool(with_subclass and i == 4),
                )
            )
        result.append(rows)
    return result


class V7Tests(unittest.TestCase):
    def test_zero_hardcoded_item_literals_in_all_v7_and_prior_files(self):
        keys = {s.key for s in get_catalog().specs}
        hits = []
        for pat in ("human_prior_*.py", "buy_bc_v7*.py", "buy_ppo_v7*.py"):
            for path in (ROOT / "backpack_v2").glob(pat):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in keys:
                        hits.append((path.name, node.lineno, node.value))
        self.assertEqual(hits, [])

    def test_schedule_anneals_restrained_weights(self):
        c0 = config_at(1, 384)
        c1 = config_at(384, 384)
        self.assertAlmostEqual(c0.alpha_shape, 1.50)
        self.assertAlmostEqual(c1.alpha_shape, 0.25)
        self.assertAlmostEqual(c0.beta_bc, 0.020)
        self.assertAlmostEqual(c1.beta_bc, 0.001)
        self.assertAlmostEqual(c0.beta_r8, 0.060)
        self.assertAlmostEqual(c1.beta_r8, 0.005)

    def test_pbrs_advantages_add_scaled_shaping(self):
        rows = [
            dict(round=1, value=0.0, reward=0.0, shaping_reward=0.2, done=False),
            dict(round=1, value=0.0, reward=1.0, shaping_reward=0.2, done=True),
        ]
        adv, ret = advantages_v7(rows, ConfigV7(alpha_shape=1.5))
        self.assertAlmostEqual(float(adv[0]), 1.0 + 1.5 * 0.4, places=5)
        self.assertAlmostEqual(float(adv[1]), 1.0 + 1.5 * 0.2, places=5)

    def test_r8_kl_targets_only_buy_slots_not_sell_or_end(self):
        # Construct logits uniform over 3 buy slots (0..2) and -100 on sell/end (3..4) -> KL should be ~0
        logits = torch.tensor([[0.0, 0.0, 0.0, -50.0, -50.0]])
        cand = torch.zeros((1, 5, ACTION_V3_DIM))
        cand[0, :3, KINDS.index("buy")] = 1.0
        cand[0, 3, KINDS.index("sell")] = 1.0
        cand[0, 4, KINDS.index("end")] = 1.0
        mask = torch.ones((1, 5), dtype=torch.bool)
        inputs = (None, cand, mask, None, None)
        _, kl_r8 = _anchor_kl_terms(logits, inputs, anchor_model=None, is_sub=torch.tensor([True]))
        self.assertAlmostEqual(float(kl_r8), 0.0, places=5)

        # Collapsed onto slot 0 -> KL should be close to log(3)
        logits_col = torch.tensor([[10.0, -10.0, -10.0, -50.0, -50.0]])
        _, kl_col = _anchor_kl_terms(logits_col, inputs, anchor_model=None, is_sub=torch.tensor([True]))
        self.assertGreater(float(kl_col), 1.0)

    def test_critic_warmup_preserves_actor_and_joint_computes_anchor_kl(self):
        torch.manual_seed(42)
        model = BuyingModelV4()
        anchor = BuyingModelV4()
        anchor.load_state_dict(model.state_dict())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("actor")}
        eps = _make_episodes(model)
        res_warm = update(
            model, opt, eps, ConfigV7(epochs=2, minibatch=16), np.random.default_rng(1), critic_only=True, anchor_model=anchor
        )
        for n, p in model.named_parameters():
            if n in before:
                self.assertTrue(torch.equal(p, before[n]))
                self.assertFalse(opt.state.get(p))
        self.assertTrue(res_warm["critic_only"])

        res_joint = update(
            model, opt, eps, ConfigV7(epochs=2, minibatch=16), np.random.default_rng(2), critic_only=False, anchor_model=anchor
        )
        self.assertGreater(res_joint["kl_r8"], 0.0)
        self.assertTrue(np.isfinite(res_joint["kl_bc"]))


if __name__ == "__main__":
    unittest.main()
