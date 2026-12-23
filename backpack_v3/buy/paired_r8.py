"""Training-only continuations from identical, pre-choice R8 shop states."""

import random
import time

import torch
from torch.nn import functional as F

from backpack_v3.buy.buy_model import ACT_BUY_START, collate_shop_obs
from backpack_v3.buy.train_ladder_v4 import collect_rollout_round_gae
from backpack_v3.buy.vec_env import VecReaperShopEnv


def legal_choices(shop, mask, classes):
    slots = {}
    for slot, offer in enumerate(shop.offers):
        action = ACT_BUY_START + slot
        if offer is not None and mask[action]:
            key = shop.catalog.items[offer.item].subclass
            if key in slots:
                raise ValueError("Repeated subclass offer")
            slots[key] = action
    if set(slots) != set(classes) or int(mask.sum()) != len(classes):
        raise ValueError("Incomplete legal R8 choice set")
    return [slots[c] for c in classes]


def continuation_rows(batch, expected):
    """Only autonomous actions in the initial completed continuation enter PPO."""
    keep = batch["first_episode"].bool()
    if not keep.any() or not batch["fw_mask"][keep].bool().all():
        raise ValueError("Incomplete R8 continuation")
    if (batch["subclass_idx"][keep] < 0).any() or batch["global_x"][keep, 38].any():
        raise ValueError("Unassigned or forced choice in continuation")
    sub = batch["subclass_idx"][keep]
    if set(sub.tolist()) != set(range(expected)):
        raise ValueError("Missing post-choice actions")
    return {k: v[keep] for k, v in batch.items()}


def choice_loss(logits, slots, scores):
    """Fit the relative terminal returns using the original unforced observations."""
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite terminal returns")
    centered = scores - scores.mean(1, keepdim=True)
    informative = scores.amax(1) > scores.amin(1)
    if not informative.any():
        return None
    diff = centered[informative]
    scale = diff.square().mean().sqrt().clamp_min(1e-6)
    targets = torch.softmax(diff / scale, dim=1).detach()
    return F.cross_entropy(logits.gather(1, slots)[informative], targets)


def collect_pairs(roots, env_args, net, device, seed):
    if env_args["opp_bank"].split != "train" or not env_args["terminal_only"]:
        raise ValueError("Paired R8 requires terminal-only training opponents")
    start = time.monotonic()
    from backpack_v3.buy.buy_model import get_class_subclasses

    classes = get_class_subclasses("Reaper")
    n = len(classes)
    branch = VecReaperShopEnv(len(roots) * n, base_seed=seed, **env_args)
    if tuple(branch.encoder.subclasses) != tuple(classes):
        raise ValueError("Subclass order mismatch")
    observations, actions, seeds = [], [], []
    for j, state in enumerate(roots):
        if "rng_state" in state["shop"] or state["shop"]["special"] != "subclass":
            raise ValueError("Expected pre-choice snapshots without future shop RNG")
        origin = state["shop"]["seed"]
        seeds.append(origin)
        stream = random.Random(f"paired:{seed}:{origin}")
        shop_seed, fight_seed = stream.getrandbits(62), stream.getrandbits(62)
        for k, cls in enumerate(classes):
            i = j * n + k
            branch.restore_round(i, state, reseed=shop_seed)
            branch.ep_stats[i]["branch_seed"] = fight_seed
            shop = branch.envs[i]
            obs = branch.encode_env(i)
            slots = legal_choices(shop, obs["action_mask"], classes)
            if k == 0:
                observations.append(obs)
                actions.append(slots)
            if slots != actions[-1] or shop.progress.round != 8 or shop.subclass:
                raise ValueError("Mismatched branch root")
            # Execute the intervention before recording the action trajectory.
            branch.forced_subclass_idx[i] = k
            if branch.step_shop_action(i, slots[k]) or shop.subclass != cls:
                raise ValueError("R8 purchase did not match assigned class")
    aux, completed, _ = collect_rollout_round_gae(
        branch, net, 11, device, gamma=1, gae_lambda_round=1
    )
    first = [r for r in completed if r["was_forced_sub"]]
    by_key = {(r["seed"], r["subclass"]): r for r in first}
    if len(by_key) != n * len(roots) or len(by_key) != len(first):
        raise ValueError("Missing or duplicate R8 outcomes")
    outcomes = [[by_key[s, c] for c in classes] for s in seeds]
    scores = torch.tensor([[r["net_rt_cont"] for r in rs] for rs in outcomes])
    post = continuation_rows(aux, n)
    info = dict(
        r8_roots=len(roots), r8_source_seeds=seeds, r8_classes=list(classes),
        r8_scores=scores.tolist(), r8_post_actions=len(post["action"]),
        r8_late_rounds=sum(max(0, e["rounds_played"] - 12) for e in first),
        r8_seconds=time.monotonic() - start,
    )
    return post, (collate_shop_obs(observations, device=device),
                  torch.tensor(actions, device=device), scores.to(device)), info


def update_choice(net, opt, data):
    obs, slots, scores = data
    opt.zero_grad(set_to_none=True)
    loss = choice_loss(net(obs)[0].float(), slots, scores)
    if loss is None:
        return None
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()
    return loss.item()
