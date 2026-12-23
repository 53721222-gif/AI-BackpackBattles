"""Buy AI Arena runner & round-by-round history telemetry for web_tool."""
from __future__ import annotations

import gc
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_LOCK_START,
    ACT_REROLL,
    ACT_SELL_START,
    ACT_SHOPMOD_START,
    BuyTransformerV1,
    ShopEncoder,
    collate_shop_obs,
)
from backpack_v3.buy.vec_env import LADDER_TIERS, LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import UniversalCatalogV3, get_catalog_v3
from backpack_v3.legality import strip_entry_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

BUY_TIERS: List[dict] = [
    {"id": "bronze", "idx": 0, "zh": "青铜", "en": "Bronze", "emblem": "League_Bronze.png", "color": "#cd7f32"},
    {"id": "silver", "idx": 1, "zh": "白银", "en": "Silver", "emblem": "League_Silver.png", "color": "#cbd5e1"},
    {"id": "gold", "idx": 2, "zh": "黄金", "en": "Gold", "emblem": "League_Gold.png", "color": "#fbbf24"},
    {"id": "platinum", "idx": 3, "zh": "铂金", "en": "Platinum", "emblem": "League_Platinum.png", "color": "#2dd4bf"},
    {"id": "diamond", "idx": 4, "zh": "钻石", "en": "Diamond", "emblem": "League_Diamond.png", "color": "#60a5fa"},
    {"id": "master_plus", "idx": 5, "zh": "大师+", "en": "Master+", "emblem": "League_Master.png", "color": "#f472b6"},
]

BUY_MODES: List[dict] = [
    {"id": "balanced", "zh": "标准摆盘 (推荐 · R8+精排)", "desc": "R1-7极速 + R8后FastDirect-v2精排，约4-8秒/局"},
    {"id": "fast", "zh": "极速摆盘 (PPO-Fast)", "desc": "全回合极速直出摆盘，约2-4秒/局"},
    {"id": "rerank", "zh": "强力重排 (Online-Rerank)", "desc": "多候选 + 16场实时对战重选，约10-16秒/局"},
]

BUY_CKPT_DIR = ROOT / "output" / "backpack_v3" / "buy" / "checkpoints"

_CKPT_PREFERRED_ORDER: List[Tuple[str, str]] = [
    ("ladder_v3/phase2/best_surv18_master.pt", "ladder_v3 · Phase2 生存18大师最优 (最新)"),
    ("ladder_v3/phase2/latest.pt", "ladder_v3 · Phase2 最新检查点"),
    ("ladder_v3/phase1/best_late_wr.pt", "ladder_v3 · Phase1 后期胜率最优 (Imm18)"),
    ("ladder_v3/phase1/latest.pt", "ladder_v3 · Phase1 最新检查点"),
    ("ladder_v2/best_master_plus.pt", "ladder_v2 · 大师+最优"),
    ("ladder_v2/best_fair_diamond.pt", "ladder_v2 · 公平钻石最优"),
    ("ladder_v2/latest.pt", "ladder_v2 · 最新检查点"),
    ("ladder_v1/best_master_plus.pt", "ladder_v1 · 大师+最优"),
    ("ladder_v1/best_diamond.pt", "ladder_v1 · 钻石最优"),
    ("ladder_v1/best_platinum.pt", "ladder_v1 · 铂金最优"),
    ("ladder_v1/best_gold.pt", "ladder_v1 · 黄金最优"),
    ("ladder_v1/best_silver.pt", "ladder_v1 · 白银最优"),
    ("ladder_v1/best_bronze.pt", "ladder_v1 · 青铜最优"),
    ("buy_reaper_bc.pt", "BC 人类模仿预训练基线"),
]


def _ckpt_family(rel: str) -> str:
    low = rel.lower()
    if low.startswith("ladder_v3/"):
        return "ladder_v3"
    if low.startswith("ladder_v2/"):
        return "ladder_v2"
    if low.startswith("ladder_v1/"):
        return "ladder_v1"
    return "bc"


def discover_buy_checkpoints(ckpt_dir: Path = BUY_CKPT_DIR) -> List[dict]:
    """Return available Buy AI checkpoints ordered by recency/quality."""
    if not ckpt_dir.is_dir():
        return []
    found: List[dict] = []
    seen: set[str] = set()
    for rel, label in _CKPT_PREFERRED_ORDER:
        p = ckpt_dir / rel
        if p.is_file():
            found.append({"id": rel, "label": label, "family": _ckpt_family(rel), "path": str(p)})
            seen.add(rel)
    for p in sorted(ckpt_dir.rglob("*.pt")):
        rel = p.relative_to(ckpt_dir).as_posix()
        if rel not in seen:
            found.append({"id": rel, "label": rel, "family": _ckpt_family(rel), "path": str(p)})
            seen.add(rel)
    return found


def _clean_board_for_ui(board: dict) -> dict:
    """Return a clean JSON-safe board dict with placement/gems preserved and internal _shop_uid stripped."""
    return {
        "schema": int(board.get("schema", 2) or 2),
        "version": int(board.get("version", 2) or 2),
        "game_version": str(board.get("game_version") or "1.1.10"),
        "character": str(board.get("character") or "Reaper"),
        "round": int(board.get("round") or 1),
        "board": list(board.get("board") or [7, 9]),
        "items": [strip_entry_v3(e, keep_placement=True) for e in (board.get("items") or [])],
        "storage": [strip_entry_v3(e, keep_placement=False) for e in (board.get("storage") or [])],
    }


def _board_gold_value(board: dict, items_by_id: Dict[str, dict]) -> int:
    total = 0
    for e in list(board.get("items") or []) + list(board.get("storage") or []):
        meta = items_by_id.get(e.get("id", ""))
        if meta:
            total += int(meta.get("price") or 0)
        for g in (e.get("gems") or []):
            if isinstance(g, str) and g in items_by_id:
                total += int(items_by_id[g].get("price") or 0)
    return total


def _snapshot_offers(offers: list) -> List[Optional[dict]]:
    out: List[Optional[dict]] = []
    for o in offers:
        if o is None:
            out.append(None)
        else:
            out.append({
                "id": str(o.item),
                "price": int(o.price),
                "sale": bool(o.sale),
                "locked": bool(o.locked),
            })
    return out


class BuyArenaRuntime:
    """Lazy-initialized Buy AI runtime sharing AppRuntime's v5 placement models."""

    def __init__(
        self,
        *,
        cat_v3: Optional[UniversalCatalogV3],
        surrogate: Optional[V5SurrogateScorer],
        spatial_policy: Optional[SpatialPolicyRunner],
        affinity: Optional[FastAffinityPlacer],
        items_by_id: Dict[str, dict],
        n_threads: int = 4,
    ) -> None:
        self.items_by_id = items_by_id
        self.n_threads = max(1, int(n_threads))
        self.run_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._initialized = False

        self.cat_v3 = cat_v3
        self.surrogate = surrogate
        self.spatial_policy = spatial_policy
        self.affinity = affinity
        self.device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        self.placer: Optional[BatchDirectPlacer] = None
        self.dev_bank: Optional[LadderOpponentBank] = None
        self.train_bank: Optional[LadderOpponentBank] = None
        self.env_vec: Optional[VecReaperShopEnv] = None
        self.sim = None
        self.encoder: Optional[ShopEncoder] = None
        self._model_cache: Dict[str, BuyTransformerV1] = {}
        self._model_order: List[str] = []

    def ensure_ready(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            t0 = time.monotonic()
            if self.cat_v3 is None:
                self.cat_v3 = get_catalog_v3()
            ck_dir = ROOT / "output" / "backpack_v3" / "checkpoints"
            if self.spatial_policy is None:
                p_path = ck_dir / "spatial_policy_v5_r5.pt"
                if not p_path.exists():
                    p_path = ck_dir / "spatial_policy_v5_fast.pt"
                pm, pdev, _ = load_spatial_policy(p_path, device=self.device)
                self.spatial_policy = SpatialPolicyRunner(pm, pdev, self.cat_v3)
            else:
                self.device = self.spatial_policy.device
            if self.surrogate is None:
                s_path = ck_dir / "v5_r5_best.pt"
                if not s_path.exists():
                    s_path = ck_dir / "v5_r3_best.pt"
                self.surrogate = V5SurrogateScorer.from_checkpoints([s_path], device=self.device, cat=self.cat_v3)
            if self.affinity is None:
                a_path = ck_dir / "affinity_r5_best.pt"
                self.affinity = FastAffinityPlacer.from_checkpoint(a_path, cat=self.cat_v3, use_causal_physics=True)

            self.placer = BatchDirectPlacer(self.spatial_policy, self.surrogate, self.affinity, cat=self.cat_v3, chunk_b=64)
            self.dev_bank = LadderOpponentBank("dev")
            self.sim = get_v3_simulator()
            self.encoder = ShopEncoder("Reaper", cat=self.cat_v3)
            self.env_vec = VecReaperShopEnv(
                n_envs=1,
                placer=self.placer,
                opp_bank=self.dev_bank,
                tier_idx=5,
                prior_mix=0.0,
                force_symmetric=False,
                n_sim_threads=min(10, max(2, self.n_threads)),
                alpha_pbrs=0.0,
                base_seed=1000,
            )
            self._initialized = True
            print(f"[buy_arena] Initialized in {time.monotonic() - t0:.2f}s (device={self.device})")

    def _get_train_bank(self) -> LadderOpponentBank:
        if self.train_bank is None:
            self.train_bank = LadderOpponentBank("train")
        return self.train_bank

    def _get_model(self, ckpt_id: str) -> Tuple[BuyTransformerV1, str]:
        self.ensure_ready()
        assert self.encoder is not None
        ckpts = discover_buy_checkpoints()
        if not ckpts:
            raise FileNotFoundError("未找到任何购买 AI 模型检查点（output/backpack_v3/buy/checkpoints）。")
        chosen = next((c for c in ckpts if c["id"] == ckpt_id), None) or ckpts[0]
        cid = chosen["id"]
        if cid in self._model_cache:
            return self._model_cache[cid], cid

        ck = torch.load(chosen["path"], map_location="cpu", weights_only=False)
        cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
        model = BuyTransformerV1(
            self.encoder.cat.n_items,
            self.encoder.feat_table,
            d_model=int(cfg.get("d_model", 256)),
            n_heads=int(cfg.get("n_heads", 8)),
            n_layers=int(cfg.get("n_layers", 6)),
            d_ff=int(cfg.get("d_model", 256)) * 4,
        ).to(self.device)
        model.load_state_dict(ck["model_state"])
        model.eval()

        # Keep at most 2 cached buy checkpoints in memory
        while len(self._model_order) >= 2:
            evict_id = self._model_order.pop(0)
            self._model_cache.pop(evict_id, None)
            gc.collect()
        self._model_cache[cid] = model
        self._model_order.append(cid)
        return model, cid

    def _describe_and_step_action(self, act: int) -> Tuple[Optional[dict], bool]:
        """Record human-readable action telemetry then step VecReaperShopEnv(0, act)."""
        assert self.env_vec is not None
        e = self.env_vec.envs[0]
        gold_before = int(e.progress.gold)
        rec: Optional[dict] = None

        if ACT_BUY_START <= act < ACT_BUY_START + 5:
            slot = act - ACT_BUY_START
            off = e.offers[slot]
            if off is not None:
                rec = {
                    "type": "buy",
                    "slot": slot,
                    "item_id": str(off.item),
                    "price": int(off.price),
                    "sale": bool(off.sale),
                }
        elif ACT_LOCK_START <= act < ACT_LOCK_START + 5:
            slot = act - ACT_LOCK_START
            off = e.offers[slot]
            if off is not None:
                rec = {
                    "type": "lock",
                    "slot": slot,
                    "item_id": str(off.item),
                    "locked_after": not bool(off.locked),
                }
        elif act == ACT_REROLL:
            rec = {"type": "reroll", "cost": int(e.reroll_cost())}
        elif act == ACT_END_SHOP:
            rec = {"type": "end_shop"}
        elif ACT_SELL_START <= act < ACT_SELL_START + 48:
            idx = act - ACT_SELL_START
            owned = self.env_vec.cached_owned[0]
            if idx < len(owned):
                rec = {"type": "sell", "item_id": str(owned[idx]["id"])}
        elif ACT_CRAFT_START <= act < ACT_CRAFT_START + 8:
            cidx = act - ACT_CRAFT_START
            craftables = self.env_vec.cached_craftables[0]
            if cidx < len(craftables):
                grp = craftables[cidx]
                rec = {
                    "type": "craft",
                    "center_id": str(grp["center_id"]),
                    "ingredient_ids": [str(x) for x in grp["ingredient_ids"]],
                    "fused_id": str(grp["fused_id"]),
                    "active_after": not bool(grp.get("active", False)),
                }
        elif ACT_SHOPMOD_START <= act < ACT_SHOPMOD_START + 48:
            idx = act - ACT_SHOPMOD_START
            owned = self.env_vec.cached_owned[0]
            if idx < len(owned):
                uid = owned[idx]["_shop_uid"]
                was_on_board = any(it.get("_shop_uid") == uid for it in e.items)
                rec = {
                    "type": "shop_mod",
                    "item_id": str(owned[idx]["id"]),
                    "active_after": not was_on_board,
                }

        done_shop = self.env_vec.step_shop_action(0, act)
        gold_after = int(e.progress.gold)
        if rec is not None:
            rec["gold_before"] = gold_before
            rec["gold_after"] = gold_after
            rec["gold_delta"] = gold_after - gold_before
            if rec["type"] == "reroll":
                rec["offers_after"] = _snapshot_offers(e.offers)
        return rec, done_shop

    @torch.no_grad()
    def run_episode(
        self,
        *,
        tier_id: str = "diamond",
        ckpt_id: str = "",
        mode: str = "balanced",
        rule_mode: str = "ranked",
        temperature: float = 0.0,
        seed: Optional[int] = None,
        enrich_fn: Callable[[dict, dict], dict],
        on_round_done: Optional[Callable[[dict, dict], None]] = None,
    ) -> dict:
        """Run one complete Reaper arena run against unseen dev opponents of the chosen tier."""
        with self.run_lock:
            model, used_ckpt = self._get_model(ckpt_id)
            assert self.env_vec is not None and self.placer is not None and self.dev_bank is not None
            assert self.cat_v3 is not None and self.sim is not None

            tier_id = tier_id if tier_id in LADDER_TIERS else "diamond"
            tier_idx = LADDER_TIERS.index(tier_id)
            tier_meta = BUY_TIERS[tier_idx]
            mode = mode if mode in ("fast", "balanced", "rerank") else "balanced"
            below_master = (tier_idx < 5) if rule_mode == "ranked" else False
            run_seed = int(seed) if seed is not None else random.SystemRandom().randint(100000, 9999999)
            rng = random.Random(run_seed ^ 0x42A1B3)
            if temperature > 0.0:
                torch_gen = torch.Generator(device="cpu").manual_seed(run_seed ^ 0x9E3779B1)
            else:
                torch_gen = None

            train_bank = self._get_train_bank() if mode == "rerank" else None

            self.env_vec.tier_idx = tier_idx
            self.env_vec.force_symmetric = (rule_mode != "ranked")
            self.env_vec.reset_all(base_seed=run_seed)

            e = self.env_vec.envs[0]
            rounds_history: List[dict] = []
            t_run_start = time.perf_counter()
            done = False

            while not done:
                rnd = int(e.progress.round)
                hearts_before = int(e.progress.hearts)
                wins_before = int(e.progress.wins)
                losses_before = int(e.progress.losses)
                survival_before = bool(e.progress.survival)
                sub_heart_before = bool(e.progress.subclass_heart_granted)
                gold_start = int(e.progress.gold)
                special_shop = e.special
                offers_initial = _snapshot_offers(e.offers)

                shop_actions: List[dict] = []
                for _step in range(80):
                    obs = self.env_vec.encode_env(0)
                    batch = collate_shop_obs([obs], device=self.device)
                    use_bf16 = self.device.type == "cuda"
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits, _, _, _ = model(batch)
                    logits_f = logits.float().squeeze(0).cpu()
                    if temperature > 1e-6:
                        probs = torch.softmax(logits_f / float(temperature), dim=-1)
                        act = int(torch.multinomial(probs, 1, generator=torch_gen).item())
                    else:
                        act = int(logits_f.argmax(dim=-1).item())
                    act_rec, ended = self._describe_and_step_action(act)
                    if act_rec is not None:
                        shop_actions.append(act_rec)
                    if ended:
                        break
                else:
                    # Force END_SHOP if safety cap hit
                    act_rec, _ = self._describe_and_step_action(ACT_END_SHOP)
                    if act_rec is not None:
                        shop_actions.append(act_rec)

                gold_end = int(e.progress.gold)
                offers_final = _snapshot_offers(e.offers)
                subclass_now = e.subclass or None

                # Place board using chosen strength mode
                raw_board = {
                    "character": e.character,
                    "round": rnd,
                    "rating": 400.0 if (not below_master) else 200.0,
                    "items": e.items,
                    "storage": e.storage,
                }
                if mode == "fast" or (mode == "balanced" and rnd < 8):
                    pres = self.placer.place_batch(
                        [raw_board],
                        k_per_state=6,
                        lns_waves=1,
                        repairs_per_wave=4,
                        do_bag_polish=False,
                        do_gem_polish=False,
                        active_fusions_list=[e.active_fusions],
                        keep_storage_uids_list=[e.keep_storage_uids],
                        require_active_uids_list=[e.require_active_uids],
                        seed=rng.randrange(1 << 30),
                    )[0]
                elif mode == "balanced":
                    pres = self.placer.place_batch(
                        [raw_board],
                        k_per_state=12,
                        lns_waves=2,
                        repairs_per_wave=6,
                        do_bag_polish=True,
                        do_gem_polish=True,
                        active_fusions_list=[e.active_fusions],
                        keep_storage_uids_list=[e.keep_storage_uids],
                        require_active_uids_list=[e.require_active_uids],
                        seed=rng.randrange(1 << 30),
                    )[0]
                else:
                    # online_rerank: 4 diverse FastDirect-v2 candidates reranked against 16 train opps
                    cands = []
                    for _ in range(4):
                        cands.append(
                            self.placer.place_batch(
                                [raw_board],
                                k_per_state=8,
                                lns_waves=2,
                                repairs_per_wave=6,
                                do_bag_polish=True,
                                do_gem_polish=True,
                                active_fusions_list=[e.active_fusions],
                                keep_storage_uids_list=[e.keep_storage_uids],
                                require_active_uids_list=[e.require_active_uids],
                                seed=rng.randrange(1 << 30),
                            )[0]
                        )
                    max_sat = max(c["satisfied_fusions"] for c in cands)
                    elig = [c for c in cands if c["satisfied_fusions"] == max_sat]
                    if len(elig) == 1 or train_bank is None:
                        pres = elig[0]
                    else:
                        n_rr = 16
                        rr_opps = train_bank.sample_opponents(tier_idx, rnd, n_rr, rng, prior_mix=0.0)
                        opp_hs = [train_bank.get_handle(o) for o in rr_opps]
                        opts = [
                            self.sim.make_options(
                                seed=rng.randrange(1 << 30),
                                round_id=rnd,
                                below_master=below_master,
                                formal_ev_gate=500000,
                                max_time=90.0,
                            )
                            for _ in range(n_rr)
                        ]
                        pairs_rr = []
                        for cand in elig:
                            cb_cand = {
                                "character": e.character,
                                "round": rnd,
                                "rating": 400.0 if (not below_master) else 200.0,
                                "health_override": int(e.base_health),
                                "base_max_stamina": 5,
                                "snapshot_stamina": float(e.base_stamina),
                                "class_modifiers": {"stamina": float(e.base_stamina)},
                                "prior_wins": wins_before,
                                "items": cand["board"]["items"],
                                "storage": cand["board"].get("storage", []),
                            }
                            ch = self.sim.pack_side(assemble_for_sim_v3(cb_cand, self.cat_v3.bag_keys), strict=True)
                            for oh, opt in zip(opp_hs, opts):
                                pairs_rr.append((ch, oh, opt))
                        rr_out = self.sim.run_batch(pairs_rr, n_threads=min(12, max(2, self.n_threads)), training=True)
                        best_c = elig[0]
                        best_wr = -1.0
                        for ci, cand in enumerate(elig):
                            seg = rr_out[ci * n_rr : (ci + 1) * n_rr]
                            wr = sum(int(r.player_wins) for r in seg) / float(n_rr)
                            if wr > best_wr + 1e-9 or (abs(wr - best_wr) <= 1e-9 and cand["surr_score"] > best_c["surr_score"]):
                                best_wr = wr
                                best_c = cand
                        pres = best_c

                e.adopt_layout(pres["board"])
                cb = e.end_shop()
                player_clean_board = _clean_board_for_ui(cb)

                # Fight 1 unseen dev opponent of the selected tier
                opp = self.dev_bank.sample_opponents(tier_idx, rnd, 1, rng, prior_mix=0.0)[0]
                ch = self.sim.pack_side(assemble_for_sim_v3(cb, self.cat_v3.bag_keys), strict=True)
                oh = self.dev_bank.get_handle(opp)
                opt = self.sim.make_options(
                    seed=rng.randrange(1 << 30),
                    round_id=rnd,
                    below_master=below_master,
                    formal_ev_gate=500000,
                    max_time=90.0,
                )
                rsim = self.sim.run_batch([(ch, oh, opt)], n_threads=min(4, self.n_threads), training=True)[0]
                won = bool(rsim.player_wins)
                battle_stats = {
                    "player_wins": won,
                    "timed_out": bool(rsim.timed_out),
                    "combat_time": round(float(rsim.combat_time), 2),
                    "player_hp": round(float(rsim.player_hp), 1),
                    "player_max_hp": round(float(rsim.player_max_hp), 1),
                    "player_block": round(float(rsim.player_block), 1),
                    "opponent_hp": round(float(rsim.opponent_hp), 1),
                    "opponent_max_hp": round(float(rsim.opponent_max_hp), 1),
                    "opponent_block": round(float(rsim.opponent_block), 1),
                    "player_damage_dealt": round(float(rsim.player_damage_dealt), 1),
                    "opponent_damage_dealt": round(float(rsim.opponent_damage_dealt), 1),
                    "player_healing_done": round(float(rsim.player_healing_done), 1),
                    "opponent_healing_done": round(float(rsim.opponent_healing_done), 1),
                    "player_crits": int(rsim.player_crits),
                    "opponent_crits": int(rsim.opponent_crits),
                    "player_misses": int(rsim.player_misses),
                    "opponent_misses": int(rsim.opponent_misses),
                }

                _, _, done = e.settle(won)
                self.env_vec.last_won[0] = 1.0 if won else 0.0
                self.env_vec.last_surr_score[0] = float(pres["surr_score"])
                self.env_vec.actions_this_round[0] = 0
                self.env_vec.locked_toggled_slots[0].clear()
                self.env_vec.shop_mod_toggled_uids[0].clear()
                self.env_vec.craft_toggled_count[0] = 0
                self.env_vec.cached_craftables[0] = e.list_craftable_recipes(max_groups=8)

                events: List[str] = ["win" if won else "heart_lost"]
                if not survival_before and bool(e.progress.survival):
                    events.append("survival_entered")
                if not sub_heart_before and bool(e.progress.subclass_heart_granted):
                    events.append("subclass_round_heart")
                if done:
                    events.append("run_ended")

                opp_clean_board = _clean_board_for_ui(opp)
                player_sol = enrich_fn(
                    player_clean_board,
                    {
                        "win_rate": float(pres.get("surr_score", 0.5)),
                        "mean_margin": 0.0,
                        "total_sims": 0,
                        "elapsed_s": 0.0,
                        "origin": f"buy:{used_ckpt}:{mode}",
                        "method": "buy_v1",
                    },
                )
                opp_sol = enrich_fn(
                    opp_clean_board,
                    {
                        "win_rate": 0.0,
                        "mean_margin": 0.0,
                        "total_sims": 0,
                        "elapsed_s": 0.0,
                        "origin": f"dev:{tier_id}",
                        "method": "opponent",
                    },
                )

                round_rec = {
                    "round": rnd,
                    "won": won,
                    "events": events,
                    "wins_before": wins_before,
                    "losses_before": losses_before,
                    "wins_after": int(e.progress.wins),
                    "losses_after": int(e.progress.losses),
                    "hearts_before": hearts_before,
                    "hearts_after": int(e.progress.hearts),
                    "survival_before": survival_before,
                    "survival_after": bool(e.progress.survival),
                    "subclass": subclass_now,
                    "special_shop": special_shop,
                    "gold_start": gold_start,
                    "gold_end": gold_end,
                    "rerolls_total": int(e.rerolls),
                    "craft_sat": int(pres.get("satisfied_fusions", 0)),
                    "craft_req": int(pres.get("total_fusions", 0)),
                    "surr_score": round(float(pres.get("surr_score", 0.0)), 4),
                    "shop_offers_initial": offers_initial,
                    "shop_offers_final": offers_final,
                    "shop_actions": shop_actions,
                    "player_gold_value": _board_gold_value(player_clean_board, self.items_by_id),
                    "opponent_gold_value": _board_gold_value(opp_clean_board, self.items_by_id),
                    "player_board": player_sol,
                    "opponent": {
                        "name": str(opp.get("name") or opp.get("run") or f"{tier_meta['zh']}对手"),
                        "character": str(opp.get("character") or "Unknown"),
                        "rating": round(float(opp.get("rating") or 0.0), 1),
                        "subclass": opp.get("subclass") or opp.get("sub") or None,
                        "health_override": int(opp.get("health_override") or battle_stats["opponent_max_hp"]),
                    },
                    "opponent_board": opp_sol,
                    "battle": battle_stats,
                }
                rounds_history.append(round_rec)

                summary_now = {
                    "tier": tier_id,
                    "tier_zh": tier_meta["zh"],
                    "tier_emblem": tier_meta["emblem"],
                    "tier_color": tier_meta["color"],
                    "character": "Reaper",
                    "character_zh": "收割者",
                    "subclass": subclass_now,
                    "ckpt": used_ckpt,
                    "ckpt_family": _ckpt_family(used_ckpt),
                    "mode": mode,
                    "rule_mode": rule_mode,
                    "temperature": float(temperature),
                    "seed": run_seed,
                    "wins": int(e.progress.wins),
                    "losses": int(e.progress.losses),
                    "hearts": int(e.progress.hearts),
                    "rounds_played": len(rounds_history),
                    "survival": bool(e.progress.survival),
                    "cleared_10": int(e.progress.wins) >= 10,
                    "wins_15plus": int(e.progress.wins) >= 15,
                    "termination_reason": e.progress.termination_reason,
                    "elapsed_s": round(time.perf_counter() - t_run_start, 2),
                }
                if on_round_done is not None:
                    on_round_done(round_rec, summary_now)

            return {
                "summary": summary_now,
                "rounds": rounds_history,
            }
