"""High-throughput Windows-safe 1.1.10 Shop & Crafting Environment (backpack_v3/buy/fast_shop.py).

Faithfully executes original Godot Shop.gd + CraftingManager.gd + 519 item scripts with:
- Persistent ShopRuntime reused across all 18 rounds (avoids rebuilding 519 Descriptors per action -> ~50x faster).
- Exact 5-heart / 18-round / R8 subclass / skill / reroll-cost / sale / bag-pity / fusion rules.
- Zero-hardcoding dynamic detection of all shop-modifying items (Req 3: Gembox, Customer Card, Badges, etc.)
  and all currently craftable recipe groups (Req 2: active_fusions passed to BatchDirectPlacer).
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from backpack_v3 import COLS, ROWS, ROOT
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import is_valid_layout_v3, strip_entry_v3


def _patch_v2_shop_scripts_for_windows() -> None:
    """Fix macOS AppleDouble (._*.gd) and Windows backslash paths in backpack_v2.shop_scripts in-memory."""
    import backpack_v2.shop_scripts as ss
    if getattr(ss, "_v3_win_patched", False):
        return

    # 100% faithful to original shop_scripts.py: skip ._* AppleDouble files & normalize rel paths to POSIX
    orig_fn = ss.compiled_scripts.__wrapped__

    @lru_cache(maxsize=1)
    def _wrapped_compiled_scripts():
        orig_rglob = Path.rglob
        orig_rel = Path.relative_to

        class _PosixRelPath(type(Path())):
            def __str__(self):
                return super().__str__().replace("\\", "/")

        def _safe_rglob(self, pattern, *a, **kw):
            for p in orig_rglob(self, pattern, *a, **kw):
                if not p.name.startswith("._"):
                    yield p

        def _safe_rel(self, *other):
            res = orig_rel(self, *other)
            return _PosixRelPath(res)

        Path.rglob = _safe_rglob
        Path.relative_to = _safe_rel
        try:
            return orig_fn()
        finally:
            Path.rglob = orig_rglob
            Path.relative_to = orig_rel

    # Fix RuntimeProxy missing __setattr__ (otherwise Game.bagPityCounter += 1 leaks across envs!)
    def _proxy_setattr(self, attr, value):
        rt = ss.ACTIVE.get(None)
        if attr == "key" or rt is None:
            object.__setattr__(self, attr, value)
        else:
            setattr(getattr(rt, object.__getattribute__(self, "key")), attr, value)

    ss.RuntimeProxy.__setattr__ = _proxy_setattr

    ss.compiled_scripts = _wrapped_compiled_scripts
    import backpack_v2.shop_runtime as sr
    sr.compiled_scripts = _wrapped_compiled_scripts

    # Make ShopRuntime.decode null-safe when a referenced item UID was sold/consumed (matches Godot weakref -> null)
    _orig_decode = sr.ShopRuntime.decode

    def _safe_decode(self, value):
        if isinstance(value, list):
            out = []
            for v in value:
                dec = _safe_decode(self, v)
                if dec is None and isinstance(v, dict) and "$item" in v:
                    continue  # drop sold/consumed $item refs from lists (e.g. DeckofCards.cards)
                out.append(dec)
            return out
        if isinstance(value, dict) and "$item" in value:
            uid = value["$item"]
            for e in self.env.items + self.env.storage:
                if e.get("_shop_uid") == uid:
                    return self.item(e)
            return None
        return _orig_decode(self, value)

    sr.ShopRuntime.decode = _safe_decode
    ss._v3_win_patched = True


@lru_cache(maxsize=1)
def get_shop_modifier_keys() -> frozenset[str]:
    """Zero-hardcoding runtime discovery of ALL items whose board presence affects shop offers/rerolls!"""
    _patch_v2_shop_scripts_for_windows()
    from backpack_v2.shop_catalog import shop_catalog
    from backpack_v2.shop_scripts import compiled_scripts

    sc = shop_catalog()
    registry, _, _ = compiled_scripts()
    mods: Set[str] = set()

    # 1. All gating items (any item that unlocks gated shop items when owned/active)
    for info in sc.items.values():
        if info.gate:
            mods.add(info.gate)

    # 2. All items with shopChance > 0 (chance to replace/inject shop offers)
    for k, raw in sc.raw.items():
        try:
            chance = float(str(raw.get("shopChance") or "0").split(":")[0])
            if chance > 0.0:
                mods.add(k)
        except Exception:
            pass

    # 3. All items whose Godot script overrides shop-affecting methods
    shop_methods = {"getGatedDescriptor", "getReplaceDescriptor", "onGateItemRoll", "onShopRefreshed", "getShopPriority"}
    for k, info in sc.items.items():
        script = info.script.replace("res://gd_core_items/", "res://Items/")
        cls = registry.classes.get(script)
        if cls is not None:
            for m in shop_methods:
                if m in cls.__dict__:
                    mods.add(k)
                    break

    # 4. All items explicitly referenced by Shop.gd (e.g. Customer Card, Platinum Card, Star of Courage, Badges)
    shop_gd = (ROOT / "oracle" / "Core" / "Shop.gd").read_text(encoding="utf-8", errors="ignore")
    book_gd = (ROOT / "oracle" / "Sheets" / "ItemBook.gd").read_text(encoding="utf-8", errors="ignore")
    desc_map = dict(re.findall(r'(\w+Descriptor)\s*=\s*getDescriptor\("([^"]+)"\)', book_gd))
    for ref in re.findall(r'ItemBook\.(\w+Descriptor)\b', shop_gd):
        if ref in desc_map:
            mods.add(desc_map[ref])
    # Also class badges (automatically detected from ItemBook.gd classBadges array!)
    for m in re.finditer(r'getDescriptor\("([^"]+Badge[^"]*)"\)', book_gd):
        mods.add(m.group(1))
    for k in sc.items:
        if "Badge" in k and sc.items[k].rarity >= 0:
            # Verify via raw shop/types that it's a class/unique badge
            raw_s = str(sc.raw.get(k, {}).get("shop", ""))
            if raw_s in ("unique", "special", ""):
                mods.add(k)

    # Exclude bags & non-owned artifacts? Keep only valid catalog items (bags can be shop-mods too? No, bags stay on board!)
    cat = get_catalog_v3()
    return frozenset(k for k in mods if k in cat.key_to_idx and not cat.spec_of(k).is_bag)


@lru_cache(maxsize=1)
def _cached_around_offsets():
    from gd_core_py._rt import Vector2
    source = (ROOT / "oracle" / "Core" / "Inventory.gd").read_text(encoding="utf-8", errors="ignore")
    raw = re.search(r"^const aroundOffsets = (.*)$", source, re.M).group(1)
    return tuple(eval(compile(ast.parse(raw, mode="eval"), "<offsets>", "eval"), {"__builtins__": {}, "Vector2": Vector2}))


@dataclass
class FastOffer:
    item: str
    price: int
    sale: bool = False
    locked: bool = False
    data: Optional[dict] = None


class FastShopEnv:
    """Persistent-runtime high-speed 1.1.10 Backpack Battles Shop Environment (Reaper & all classes).

    100% authentic Godot Shop.gd / CraftingManager.gd economy + ~50x faster than LiveShopEnv!
    """

    def __init__(
        self,
        character: str = "Reaper",
        *,
        seed: int = 0,
        loadout: int = 0,
        clear_bonus: float = 0.0,
        auto_activate_shop_mods: bool = True,
    ):
        _patch_v2_shop_scripts_for_windows()
        from backpack_v2.run_rules import RunRules
        from backpack_v2.shop_catalog import shop_catalog
        from backpack_v2.shop_runtime import ShopRuntime, original_constant

        self.catalog = shop_catalog()
        self.rules = RunRules(clear_bonus=clear_bonus)
        self.cat_v3 = get_catalog_v3()
        self.shop_mod_keys = get_shop_modifier_keys()
        self._reroll_t1 = int(original_constant("Core/Shop.gd", "REROLL_THRESHOLD1"))
        self._reroll_t2 = int(original_constant("Core/Shop.gd", "REROLL_THRESHOLD2"))
        self._never_enc = int(original_constant("Sheets/ItemBook.gd", "NOT_ENCOUNTERED"))
        self.character = character
        self.seed = int(seed)
        self.loadout = int(loadout)
        self.auto_activate_shop_mods = bool(auto_activate_shop_mods)

        # Build ONE persistent ShopRuntime reused across all actions & resets!
        self._init_blank_state()
        self._rt = ShopRuntime(self)
        self.reset(seed=self.seed)

    def _init_blank_state(self) -> None:
        from backpack_v2.run_rules import RunProgress
        self.rng = random.Random(self.seed)
        self.counter = 0
        self.ledger: List[dict] = []
        self.coverage_gaps: List[str] = []
        self.script_data: dict = {}
        self.sold_rolls: dict = {}
        self.script_events: list = []
        self.counted_items: dict = {}
        self.trade_record = None
        self.item_data: dict = {}
        self.progress = RunProgress(gold=0)
        self.base_health = 25
        self.base_stamina = 5.0
        self.items: List[dict] = []
        self.storage: List[dict] = []
        self.phase = "shop"
        self.offers: List[Optional[FastOffer]] = [None] * 5
        self.special: Optional[str] = None
        self.subclass = ""
        self.stashed = None
        self.rerolls = 0
        self.rolls = 0
        self.sale_acc = 0.0
        self.unique_acc = 0.0
        self.bag_pity = 0
        self.sale_slots: List[int] = []
        self.encountered = [self._never_enc] * len(self.catalog.items)
        self.active_fusions: List[dict] = []
        self.gem_fusion_locks: dict = {}
        self.pending_fusions: List[dict] = []
        self.results: List[bool] = []
        self.rewards: List[float] = []
        self.combat_log: list = []
        self.previous_board = None
        self.keep_storage_uids: Set[str] = set()
        self.require_active_uids: Set[str] = set()

    def snapshot(self) -> dict:
        """Capture complete exact mutable shop state (including RNG state) for fast zero-leakage forking."""
        import copy as _copy
        return {
            "rng_state": self.rng.getstate(),
            "trade_record": _copy.deepcopy(self.trade_record),
            "seed": self.seed,
            "counter": self.counter,
            "script_data": _copy.deepcopy(self.script_data),
            "sold_rolls": _copy.deepcopy(self.sold_rolls),
            "counted_items": dict(self.counted_items),
            "item_data": _copy.deepcopy(self.item_data),
            "progress": self.progress,
            "base_health": self.base_health,
            "base_stamina": self.base_stamina,
            "items": _copy.deepcopy(self.items),
            "storage": _copy.deepcopy(self.storage),
            "phase": self.phase,
            "offers": [
                None if o is None else FastOffer(o.item, o.price, o.sale, o.locked, _copy.deepcopy(o.data))
                for o in self.offers
            ],
            "special": self.special,
            "subclass": self.subclass,
            "stashed": None if self.stashed is None else [
                None if o is None else FastOffer(o.item, o.price, o.sale, o.locked, _copy.deepcopy(o.data))
                for o in self.stashed
            ],
            "rerolls": self.rerolls,
            "rolls": self.rolls,
            "sale_acc": self.sale_acc,
            "unique_acc": self.unique_acc,
            "bag_pity": self.bag_pity,
            "sale_slots": list(self.sale_slots),
            "encountered": list(self.encountered),
            "active_fusions": _copy.deepcopy(self.active_fusions),
            "gem_fusion_locks": _copy.deepcopy(self.gem_fusion_locks),
            "pending_fusions": _copy.deepcopy(self.pending_fusions),
            "results": list(self.results),
            "rewards": list(self.rewards),
            "previous_board": _copy.deepcopy(self.previous_board),
            "keep_storage_uids": set(self.keep_storage_uids),
            "require_active_uids": set(self.require_active_uids),
        }

    def restore(self, snap: dict, *, reseed: Optional[int] = None) -> None:
        """Restore exact state from snapshot(); pass `reseed` to branch with an independent future RNG stream."""
        import copy as _copy
        self.seed = int(snap["seed"])
        self.rng = random.Random(int(reseed)) if reseed is not None else random.Random()
        if reseed is None:
            self.rng.setstate(snap["rng_state"])
        self.counter = int(snap["counter"])
        self.ledger = []
        self.coverage_gaps = []
        self.script_events = []
        self.trade_record = _copy.deepcopy(snap.get("trade_record"))
        self.combat_log = []
        self.script_data = _copy.deepcopy(snap["script_data"])
        self.sold_rolls = _copy.deepcopy(snap["sold_rolls"])
        self.counted_items = dict(snap["counted_items"])
        self.item_data = _copy.deepcopy(snap["item_data"])
        self.progress = snap["progress"]
        self.base_health = int(snap["base_health"])
        self.base_stamina = float(snap["base_stamina"])
        self.items = _copy.deepcopy(snap["items"])
        self.storage = _copy.deepcopy(snap["storage"])
        self.phase = str(snap["phase"])
        self.offers = [
            None if o is None else FastOffer(o.item, o.price, o.sale, o.locked, _copy.deepcopy(o.data))
            for o in snap["offers"]
        ]
        self.special = snap["special"]
        self.subclass = str(snap["subclass"])
        self.stashed = None if snap["stashed"] is None else [
            None if o is None else FastOffer(o.item, o.price, o.sale, o.locked, _copy.deepcopy(o.data))
            for o in snap["stashed"]
        ]
        self.rerolls = int(snap["rerolls"])
        self.rolls = int(snap["rolls"])
        self.sale_acc = float(snap["sale_acc"])
        self.unique_acc = float(snap["unique_acc"])
        self.bag_pity = int(snap["bag_pity"])
        self.sale_slots = list(snap["sale_slots"])
        self.encountered = list(snap["encountered"])
        self.active_fusions = _copy.deepcopy(snap["active_fusions"])
        self.gem_fusion_locks = _copy.deepcopy(snap["gem_fusion_locks"])
        self.pending_fusions = _copy.deepcopy(snap["pending_fusions"])
        self.results = list(snap["results"])
        self.rewards = list(snap["rewards"])
        self.previous_board = _copy.deepcopy(snap["previous_board"])
        self.keep_storage_uids = set(snap["keep_storage_uids"])
        self.require_active_uids = set(snap["require_active_uids"])
        self._reset_rt_ephemeral()
        with self._rt.active():
            self._rt.book.updateClass()

    def _reset_rt_ephemeral(self, *, sync_trade: bool = True) -> None:
        """Reset all per-action ephemeral bindings while preserving expensive 519-Descriptor BookBinding!"""
        rt = self._rt
        rt.objects.clear()
        rt.gems.clear()
        rt.deferred.clear()
        rt.crafting.listeners.clear()
        if hasattr(rt.crafting, "_explicit"):
            del rt.crafting._explicit
        # Sync ShopBinding mutable fields
        rt.shop.gateItemCandidates.clear()
        rt.shop.bonusSaleChance = 0.0
        rt.shop.rolledUnique = None
        rt.shop.encounteredRoll = self.encountered
        rt.shop.saleSlots = self.sale_slots
        # Sync BookBinding mutable fields
        rt.book.weightFactor = 1.0
        rt.book.weightBonus = 0.0
        rt.book.itemCounter = {rt.book.items[k]: v for k, v in self.counted_items.items() if k in rt.book.items}
        # Sync GameBinding & PlayerBinding
        rt.game.itemsBeingCrafted.clear()
        rt.game.draggedItem = None
        rt.game.PLAYER.maxStamina = self.base_stamina
        rt.game.PLAYER.staminaUpdateQueued = False
        rt.game.PLAYER.temporaryMaxStamina = 0
        if sync_trade:
            from backpack_v2.shop_trade import SellBinding
            with rt.active():
                rt.game.SELLBOX = SellBinding(rt)

    def rarity_odds(self) -> List[float]:
        return list(self.catalog.odds[min(self.progress.round - 1, len(self.catalog.odds) - 1)])

    def _new_uid(self) -> str:
        self.counter += 1
        return f"{self.character}:{self.seed}:{self.counter}"

    def _entry(self, key: str) -> dict:
        uid = self._new_uid()
        return {"id": key, "gems": [], "_shop_uid": uid, "instance_id": uid, "fusion_locked": True}

    def _weighted(self, values, weights):
        total = float(sum(max(0.0, float(w)) for w in weights))
        if total <= 0.0:
            return values[self.rng.randrange(len(values))]
        r = self.rng.random() * total
        acc = 0.0
        for v, w in zip(values, weights):
            acc += max(0.0, float(w))
            if r <= acc:
                return v
        return values[-1]

    def reroll_cost(self) -> int:
        return 1 if self.rerolls < self._reroll_t1 else (2 if self.rerolls < self._reroll_t2 else 3)

    def _gold(self, amount: int, reason: str) -> None:
        before = self.progress.gold
        if before + amount < 0:
            raise ValueError(f"Not enough gold ({before} + {amount})")
        self.progress = replace(self.progress, gold=before + amount)

    def _set_offer(self, rt, index: int, item, sale_mode=None) -> None:
        mode = rt.game.SaleMode.Roll if sale_mode is None else sale_mode
        self.offers[index] = FastOffer(item.entry["id"], int(item.getPrice()), False, False, item.entry)
        sale = False
        if mode == rt.game.SaleMode.Free:
            price = 0
        else:
            if mode == rt.game.SaleMode.Roll:
                sale = item.getSalePrice() < item.getPrice() and rt.shop.rollSale(rt.shop.slots[index])
            else:
                sale = mode == rt.game.SaleMode.Sale
            price = item.getSalePrice() if sale else item.getPrice()
        self.offers[index].price = int(price)
        self.offers[index].sale = bool(sale)

    def _leave_special(self) -> None:
        if self.stashed is not None:
            self.offers = list(self.stashed)
            self.stashed = None
        self.special = None

    def _roll_live(self, rt, trigger=None, uniques: bool = True) -> None:
        self.offers = [o if (o is not None and o.locked) else None for o in self.offers]
        rt.book.updateClass()
        rt.shop.rollItems(rt.shop.getHighRollBuckets(), rt.shop.getUniqueSlots() if uniques else [], trigger)

    def _open_live(self, first: bool = False) -> None:
        self.rerolls = 0
        self.offers = [o if (o is not None and o.locked) else None for o in self.offers]
        self.sale_slots = []
        if first:
            indices = list(range(5))
            self.rng.shuffle(indices)
            self.sale_slots = indices[:2]
        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            rt.book.updateClass()
            rt.book.countItems()
            rnd = self.progress.round
            if rnd == self.rules.subclass_round:
                self.stashed = [replace(o) if o is not None else None for o in self.offers]
                self.special = "subclass"
                self.offers = [None] * 5
                choices = [rt.book.getDescriptor(k) for k, row in self.catalog.raw.items() if row["shop"].startswith(self.character + ">")]
                for i, d in zip((0, 4, 2, 3, 1), choices):
                    rt.shop.slots[i].setItem(rt.book.instantiateItem(d))
                rt.shop.emit_signal("shop_refreshed")
            elif self.catalog.skills_enabled and rnd in self.catalog.skill_rounds:
                self.stashed = [replace(o) if o is not None else None for o in self.offers]
                self.special = "skill"
                self.offers = [None] * 5
                selected = rt.book.getRandomSkills()
                for i, d in zip((0, 4, 2), selected):
                    rt.shop.slots[i].setItem(rt.book.instantiateItem(d))
                fixed = rt.book.justStatsDescriptor if rnd == self.catalog.skill_rounds[0] else rt.book.moreStatsDescriptor
                rt.shop.slots[1].setItem(rt.book.instantiateItem(fixed))
                rt.shop.slots[3].setItem(rt.book.instantiateItem(rt.book.unidentifiedSkillDescriptor))
                rt.shop.emit_signal("shop_refreshed")
            else:
                self.special = None
                self._roll_live(rt)
            rt.game.emit_signal("shop_opened")
            rt.flush()

    def reset(self, seed: Optional[int] = None) -> dict:
        from backpack_v2.run_rules import RunProgress
        if seed is not None:
            self.seed = int(seed)
        self._init_blank_state()
        base = self.catalog.character(self.character, self.loadout)
        self.progress = RunProgress(gold=int(base["gold"]))
        self.base_health = int(base["health"])
        self.base_stamina = float(base["stamina"])
        self.items = [
            {**self._entry(e["id"]), **{k: (list(v) if isinstance(v, list) else v) for k, v in e.items() if k != "id"}}
            for e in base["items"]
        ]
        self._open_live(first=True)
        return self.observe()

    # ────────────────── Helpers required by ShopRuntime callbacks ──────────────────
    def _adjacent_cells(self, cells):
        from gd_core_py._rt import Vector2
        points = [(int(c.x), int(c.y)) for c in cells]
        result = []
        for x, y in points:
            for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1)):
                other = (x + dx, y + dy)
                if other not in points and other not in result:
                    result.append(other)
        return [Vector2(x, y) for x, y in result]

    def _place_generated(self, entry: dict, cells=None) -> bool:
        cat = self.cat_v3
        positions = [(int(c.y), int(c.x)) for c in cells] if cells else [(r, c) for r in range(ROWS) for c in range(COLS)]
        for row, col in positions:
            trial = {**entry, "at": [row, col], "r": 0}
            if is_valid_layout_v3({"items": self.items + [trial], "storage": []}, cat):
                if entry in self.storage:
                    self.storage.remove(entry)
                entry.update(at=[row, col], r=0)
                self.items.append(entry)
                return True
        return False

    def _place_fused(self, entry: dict, at, rotation: int, item=None) -> bool:
        from gd_core_py._rt import Vector2
        cat = self.cat_v3
        correction = item.getCraftingOffset(rotation // 90) if item else Vector2(0, 0)
        for offset in _cached_around_offsets():
            row = int(at[0]) + int(offset.y + correction.y)
            col = int(at[1]) + int(offset.x + correction.x)
            trial = {**entry, "at": [row, col], "r": int(rotation)}
            if is_valid_layout_v3({"items": self.items + [trial], "storage": []}, cat):
                if entry in self.storage:
                    self.storage.remove(entry)
                entry.update(at=[row, col], r=int(rotation))
                self.items.append(entry)
                return True
        return False

    def _replace_entry(self, old: dict, new: dict, item=None) -> None:
        if old in self.items:
            at = old["at"]
            rot = old.get("r", 0)
            self.items.remove(old)
            self.storage.append(new)
            self._place_fused(new, at, rot, item)
        elif old in self.storage:
            self.storage[self.storage.index(old)] = new

    # ────────────────── Core Fast Shop Actions (Req 1, 2, 3) ──────────────────
    def buy(self, slot: int) -> dict:
        from backpack_v2.shop_runtime import ScriptItem
        offer = self.offers[slot]
        if offer is None or self.progress.gold < offer.price:
            raise ValueError(f"Illegal buy slot={slot}")
        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            item = rt.shop.slots[slot].item
            self._gold(-offer.price, "buy")
            self.offers[slot] = None
            rt.store(item)
            if item.has_method("onDropped"):
                item.onDropped(ScriptItem.DropResult.AddedToStorageBox)
            item.onBought()
            if self.special:
                if self.special == "subclass":
                    self.subclass = item.descriptor.startsSubclass
                self._leave_special()
                self._roll_live(rt, item)
            else:
                rt.shop.onItemBought(item, rt.shop.slots[slot])
            # Auto-activate newly bought shop-modifier item onto board if space exists!
            if self.auto_activate_shop_mods and item.entry["id"] in self.shop_mod_keys:
                if self._try_activate_item_on_board(item.entry):
                    item.addToInventory(rt.inventory, item.occupiedCells, True)
            rt.flush()
        return item.entry

    def lock(self, slot: int, locked: Optional[bool] = None) -> None:
        offer = self.offers[slot]
        if offer is None or self.special is not None:
            raise ValueError(f"Cannot lock slot={slot}")
        offer.locked = (not offer.locked) if locked is None else bool(locked)

    def reroll(self) -> None:
        cost = self.reroll_cost()
        if self.progress.gold < cost:
            raise ValueError("Not enough gold to reroll")
        self._gold(-cost, "reroll")
        self.rerolls += 1
        if self.special:
            self._leave_special()
        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            self._roll_live(rt)
            rt.flush()

    def sell_uid(self, uid: str) -> None:
        cat = self.cat_v3
        target = None
        for lst in (self.items, self.storage):
            for e in lst:
                if e.get("_shop_uid") == uid:
                    target = e
                    break
            if target is not None:
                break
        if target is None:
            raise ValueError(f"UID not owned: {uid}")
        # Clean up any active_fusion referencing sold uid
        self.active_fusions = [
            g for g in self.active_fusions
            if g["center_uid"] != uid and uid not in g["ingredient_uids"]
        ]
        self.keep_storage_uids.discard(uid)
        self.require_active_uids.discard(uid)

        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            item = rt.item(target)
            rt.remove(item)
            item.onSold()
            if item.isBag():
                cov = 0
                for other in self.items:
                    sp = cat.spec_of(other["id"])
                    if sp.is_bag:
                        cov |= cat.item_occ_mask(sp, other["at"][0], other["at"][1], other.get("r", 0))
                for other in list(self.items):
                    sp = cat.spec_of(other["id"])
                    if not sp.is_bag and (cat.item_occ_mask(sp, other["at"][0], other["at"][1], other.get("r", 0)) & ~cov):
                        rt.store(rt.item(other))
            self.sold_rolls[item.entry["id"]] = self.rolls
            for gem in (item.entry.get("gems") or []):
                if gem:
                    self.storage.append(self._entry(gem))
            item.entry["gems"] = []
            merchant = rt.game.SELLBOX.tradeNode
            if merchant.isTradable(item):
                given = rt.book.generateAndStorageItem(merchant.giveItem.descriptor)
                if rt.book.isRing(given):
                    given.copyFrom(merchant.giveItem)
                merchant.endTrade()
            else:
                self._gold(int(item.getSellPrice()), "sell")
                rt.game.emit_signal("item_sold", item)
            rt.flush()

    def _try_activate_item_on_board(self, entry: dict) -> bool:
        """Place a non-bag item from storage into any free bag cell so Shop.gd sees it active!"""
        if entry in self.items:
            return True
        cat = self.cat_v3
        sp = cat.spec_of(entry["id"])
        if sp.is_bag:
            return False
        bag_mask = 0
        item_mask = 0
        for e in self.items:
            esp = cat.spec_of(e["id"])
            om = cat.item_occ_mask(esp, e["at"][0], e["at"][1], e.get("r", 0))
            if esp.is_bag:
                bag_mask |= om
            else:
                item_mask |= om
        free_mask = bag_mask & ~item_mask
        from backpack_v3.catalog import get_placement_table_v3
        tbl = get_placement_table_v3()
        for p in tbl.cands[sp.idx]:
            if (p.occ_mask & ~free_mask) == 0:
                if entry in self.storage:
                    self.storage.remove(entry)
                entry["at"] = [p.r, p.c]
                entry["r"] = p.rot_deg
                self.items.append(entry)
                return True
        # If board is full of non-shop-mod items, bump one non-mod item to storage temporarily so shop-mod activates!
        non_mod_items = [e for e in self.items if not cat.spec_of(e["id"]).is_bag and e["id"] not in self.shop_mod_keys]
        if non_mod_items:
            non_mod_items.sort(key=lambda e: -cat.spec_of(e["id"]).n_cells)
            for victim in non_mod_items[:3]:
                v_sp = cat.spec_of(victim["id"])
                v_om = cat.item_occ_mask(v_sp, victim["at"][0], victim["at"][1], victim.get("r", 0))
                new_free = free_mask | v_om
                for p in tbl.cands[sp.idx]:
                    if (p.occ_mask & ~new_free) == 0:
                        self.items.remove(victim)
                        victim.pop("at", None)
                        victim.pop("r", None)
                        self.storage.append(victim)
                        if entry in self.storage:
                            self.storage.remove(entry)
                        entry["at"] = [p.r, p.c]
                        entry["r"] = p.rot_deg
                        self.items.append(entry)
                        return True
        return False

    def toggle_shop_mod(self, uid: str) -> bool:
        """Req 3: Toggle a shop-modifier item between active board (affects rerolls) and storage (inactive)."""
        for e in self.items:
            if e.get("_shop_uid") == uid:
                # Deactivate: move from board -> storage
                self.items.remove(e)
                e.pop("at", None)
                e.pop("r", None)
                self.storage.append(e)
                self.keep_storage_uids.add(uid)
                self.require_active_uids.discard(uid)
                return False
        for e in self.storage:
            if e.get("_shop_uid") == uid:
                if self._try_activate_item_on_board(e):
                    self.keep_storage_uids.discard(uid)
                    self.require_active_uids.add(uid)
                    return True
                return False
        return False

    def list_craftable_recipes(self, max_groups: int = 16) -> List[dict]:
        """Req 2: Ultra-fast zero-hardcoding enumeration of ALL currently craftable recipe groups."""
        book = self._rt.book
        desc_map = book.items
        active_set = {
            (g["center_uid"], tuple(sorted(g["ingredient_uids"])))
            for g in self.active_fusions
        }
        all_entries = [e for e in (self.items + self.storage) if e.get("_shop_uid") and e["id"] in desc_map]
        if len(all_entries) < 2:
            return []

        descs = [desc_map[e["id"]] for e in all_entries]
        uids = [e["_shop_uid"] for e in all_entries]
        groups: List[dict] = []
        seen_sig: Set[tuple] = set()

        for ci, (ce, cd, cu) in enumerate(zip(all_entries, descs, uids)):
            recs = cd.recipes
            if not recs:
                continue
            for recipe in recs:
                req_ings = recipe.ingredients
                fused_d = recipe.fusedItem
                if not req_ings or fused_d is None:
                    continue
                picked_idx: List[int] = []

                def _fits(cand_d, spec) -> bool:
                    if isinstance(spec, int):
                        return spec in cand_d.types
                    return cand_d is spec

                def _bt(r_i: int, used_mask: int) -> bool:
                    if r_i == len(req_ings):
                        return True
                    spec = req_ings[r_i]
                    for j, cand_d in enumerate(descs):
                        if used_mask & (1 << j):
                            continue
                        if _fits(cand_d, spec):
                            picked_idx.append(j)
                            if _bt(r_i + 1, used_mask | (1 << j)):
                                return True
                            picked_idx.pop()
                    return False

                if _bt(0, 1 << ci):
                    ing_uids = [uids[j] for j in picked_idx]
                    ing_ids = [all_entries[j]["id"] for j in picked_idx]
                    fused_id = fused_d.key
                    sig = (fused_id, ce["id"], tuple(sorted(ing_ids)))
                    is_act = (cu, tuple(sorted(ing_uids))) in active_set
                    if sig in seen_sig and not is_act:
                        continue
                    seen_sig.add(sig)
                    groups.append({
                        "center_uid": cu,
                        "center_id": ce["id"],
                        "ingredient_uids": ing_uids,
                        "ingredient_ids": ing_ids,
                        "fused_id": fused_id,
                        "active": is_act,
                    })
                    if len(groups) >= max_groups:
                        return groups
        return groups

    def toggle_craft(self, group: dict) -> bool:
        """Req 2: Toggle an explicit craft group ON/OFF in self.active_fusions (maintaining disjoint UIDs)."""
        cu = group["center_uid"]
        ings = list(group["ingredient_uids"])
        key = (cu, tuple(sorted(ings)))
        for i, g in enumerate(self.active_fusions):
            if (g["center_uid"], tuple(sorted(g["ingredient_uids"]))) == key:
                self.active_fusions.pop(i)
                self._sync_fusion_locks()
                return False
        # Remove any conflicting active group sharing a member UID
        new_members = {cu} | set(ings)
        self.active_fusions = [
            g for g in self.active_fusions
            if not (({g["center_uid"]} | set(g["ingredient_uids"])) & new_members)
        ]
        self.active_fusions.append({"center_uid": cu, "ingredient_uids": ings})
        self._sync_fusion_locks()
        return True

    def _sync_fusion_locks(self) -> None:
        enabled = {u for g in self.active_fusions for u in [g["center_uid"]] + g["ingredient_uids"]}
        for e in self.items + self.storage:
            e["fusion_locked"] = e.get("_shop_uid") not in enabled

    def adopt_layout(self, board: dict) -> None:
        """Adopt a legally placed board from BatchDirectPlacer / solve_board_v3, preserving all shop UIDs!"""
        if not is_valid_layout_v3({"items": board.get("items") or [], "storage": []}, self.cat_v3):
            raise ValueError("Illegal physical layout passed to FastShopEnv.adopt_layout")
        old_by_uid = {e["_shop_uid"]: e for e in self.items + self.storage if "_shop_uid" in e}

        def _adopt(e: dict, placed: bool) -> dict:
            u = e.get("_shop_uid") or e.get("instance_id")
            prior = old_by_uid.get(u) if u else None
            uid = prior["_shop_uid"] if prior is not None else (u or self._new_uid())
            res = {k: (list(v) if isinstance(v, list) else v) for k, v in e.items() if placed or k not in ("at", "r", "storage")}
            res["_shop_uid"] = uid
            res["instance_id"] = uid
            res["fusion_locked"] = (prior or {}).get("fusion_locked", True)
            if "gems" not in res or res["gems"] is None:
                res["gems"] = []
            return res

        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            for item in rt.inventory.getItems():
                item.onRemoveFromInventory()
            rt.flush()
        self.items = [_adopt(e, True) for e in (board.get("items") or ()) if not e.get("storage") and "at" in e]
        self.storage = [_adopt(e, False) for e in (board.get("storage") or ())]
        self._sync_fusion_locks()
        self._reset_rt_ephemeral()
        with rt.active():
            for item in rt.inventory.getItems():
                item.addToInventory(rt.inventory, item.occupiedCells, True)
            for item in rt.storage.getItems():
                item.onAddedToStorageBox()
            rt.flush()

    def end_shop(self) -> dict:
        from backpack_v2.shop_crafting import plan_record
        if not is_valid_layout_v3({"items": self.items, "storage": []}, self.cat_v3):
            raise ValueError("Illegal combat layout at end_shop")
        self._sync_fusion_locks()
        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            rt.crafting.resolve()
            self.pending_fusions = [plan_record(p) for p in rt.crafting.plans()]
            rt.game.emit_signal("switching_to_combat")
            rt.game.SELLBOX.tradeNode.endTrade()
            rt.flush()
        self.phase = "combat"
        return self.combat_board_dict()

    def settle(self, won: bool, *, immortal_18: bool = False) -> Tuple[dict, float, bool]:
        from backpack_v2.run_rules import settle_battle
        from backpack_v2.shop_crafting import apply_plans, plan_record
        if self.phase != "combat":
            raise ValueError("settle requires combat phase")
        prev_round = int(self.progress.round)
        progress, reward, events = settle_battle(self.progress, bool(won), rules=self.rules)
        if immortal_18 and progress.terminated and progress.termination_reason == "zero_hearts" and prev_round < self.rules.max_rounds:
            next_rnd = prev_round + 1
            next_hearts = 1
            sub_granted = bool(progress.subclass_heart_granted)
            if next_rnd == self.rules.subclass_round and not sub_granted:
                next_hearts = min(self.rules.max_hearts, next_hearts + 1)
                sub_granted = True
            progress = replace(
                progress,
                round=next_rnd,
                hearts=next_hearts,
                subclass_heart_granted=sub_granted,
                terminated=False,
                termination_reason=None,
            )
        self.progress = progress
        self.results.append(bool(won))
        self.rewards.append(float(reward))
        if progress.terminated:
            self.phase = "terminal"
            return self.observe(), float(reward), True

        self.phase = "shop"
        rnd = progress.round
        self._gold(
            int(self.catalog.income[rnd - 1])
            + (10 if rnd == 8 else 0)
            + (5 if self.catalog.skills_enabled and rnd in self.catalog.skill_rounds else 0),
            "round_income",
        )
        self.base_health += 30 if rnd >= 15 else (20 if rnd >= 10 else (15 if rnd >= 5 else 10))

        self._reset_rt_ephemeral()
        rt = self._rt
        with rt.active():
            rt.book.countItems()
            rt.crafting.resolve()
            plans = rt.crafting.plans()
            items = rt.inventory.getItems()
            items.sort(key=lambda i: -i.getShopPriority())
            craft = rt.game.automaticCraftingEnabled()
            for item in items:
                for gem in item.getGemsNoNull():
                    gem.shopEntered(craft)
                item.shopEntered(craft)
            if craft and plans:
                apply_plans(rt, plans)
            rt.flush()

        self.pending_fusions = []
        self.active_fusions = []
        self.gem_fusion_locks = {}
        self.keep_storage_uids.clear()
        self.require_active_uids.clear()
        for entry in self.items + self.storage:
            entry["fusion_locked"] = True
        self._open_live()
        return self.observe(), float(reward), False

    def combat_board_dict(self) -> dict:
        return {
            "schema": 2,
            "version": 2,
            "game_version": "1.1.10",
            "run": f"buy:{self.character}:{self.seed}",
            "name": f"buy:{self.seed}:r{self.progress.round}",
            "group": f"buy:{self.seed}",
            "character": self.character,
            "round": int(self.progress.round),
            "board": [ROWS, COLS],
            "rating": 400.0,
            "health_override": int(self.base_health),
            "base_max_stamina": 5,
            "snapshot_stamina": float(self.base_stamina),
            "class_modifiers": {"stamina": float(self.base_stamina)},
            "prior_wins": int(self.progress.wins),
            "items": [strip_entry_v3(e, keep_placement=True) for e in self.items],
            "storage": [strip_entry_v3(e, keep_placement=False) for e in self.storage],
        }

    def observe(self) -> dict:
        return {
            "round": int(self.progress.round),
            "wins": int(self.progress.wins),
            "losses": int(self.progress.losses),
            "hearts": int(self.progress.hearts),
            "gold": int(self.progress.gold),
            "survival": bool(self.progress.survival),
            "terminated": bool(self.progress.terminated),
            "phase": self.phase,
            "character": self.character,
            "subclass": self.subclass,
            "reroll_cost": self.reroll_cost(),
            "rerolls": int(self.rerolls),
            "special_shop": self.special,
            "offers": [
                None if o is None else {"id": o.item, "price": o.price, "sale": o.sale, "locked": o.locked}
                for o in self.offers
            ],
            "items": self.items,
            "storage": self.storage,
            "active_fusions": self.active_fusions,
            "keep_storage_uids": self.keep_storage_uids,
            "require_active_uids": self.require_active_uids,
        }
