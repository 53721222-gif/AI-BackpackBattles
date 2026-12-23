"""Exact v1.1.9 semantic compiler for items, bags, stars, lightning, and spatial boards."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backpack_v2 import COLS, ROTATIONS, ROWS

ROOT = Path(__file__).resolve().parents[1]
CATALOG_CACHE = ROOT / "output" / "backpack_v2" / "semantic_catalog.npz"

TYPE_VOCAB = (
    "bag", "weapon", "melee", "ranged", "armor", "shield", "helmet", "boots",
    "gloves", "accessory", "potion", "food", "pet", "gem", "card", "rune",
    "book", "nature", "magic", "holy", "dark", "fire", "ice", "vampiric",
    "treasure", "effect", "effect2", "skill", "unique", "musical",
)
TYPE_INDEX = {t: i for i, t in enumerate(TYPE_VOCAB)}

TAG_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)  # bit positions present in item descriptors
STACK_TYPES = (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110)  # block..cold (CoreConst)

STAR_COLORS = (0, 1, 2, 3)  # 0=Primary, 1=Secondary, 2=Tertiary, 3=Lightning
CHAR_CLASSES = ("Ranger", "Reaper", "Berserker", "Pyromancer", "Mage", "Adventurer", "Engineer")
CHAR_TO_ID = {c: i for i, c in enumerate(CHAR_CLASSES)}

# Compact item feature indices
NAMED_PARAM_KEYS = (
    "speed", "heal", "mana", "dam", "regen", "stamina", "buffs", "luck",
    "heat", "empower", "dur", "spikes", "vampirism", "cold", "poison",
    "lifesteal", "healamp", "bonusdam", "cleanse", "damreduction", "block",
    "speed2", "max", "activations", "damblock", "debuffs",
)
NAMED_PARAM_SCALES = (
    100.0, 20.0, 10.0, 20.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 10.0, 5.0, 5.0, 5.0, 10.0,
    50.0, 100.0, 20.0, 5.0, 50.0, 30.0,
    100.0, 10.0, 10.0, 20.0, 5.0,
)

D_ITEM_CONT = 22
D_ITEM_CAT = len(TYPE_VOCAB)
D_ITEM_STACKS = 3 * 12  # gained (12) + removed (12) + used (12)
D_ITEM_PARAMS = len(NAMED_PARAM_KEYS)  # 26
D_ITEM_ROLES = 32
D_ITEM_FEAT = D_ITEM_CONT + D_ITEM_CAT + D_ITEM_STACKS + D_ITEM_PARAMS + D_ITEM_ROLES  # 146


@dataclass(frozen=True)
class ItemSpec:
    idx: int
    key: str
    is_bag: bool
    sockets: int
    occ_cells: Tuple[Tuple[Tuple[int, int], ...], ...]   # [4][(r_off, c_off)]
    bbox_hw: Tuple[Tuple[int, int], ...]                 # [4](height, width)
    aff_cells: Tuple[Tuple[Tuple[Tuple[int, int], ...], ...], ...]  # [4][4][(r_off, c_off)]
    feat: np.ndarray                                     # (D_ITEM_FEAT,) float32
    has_cooldown: bool
    can_activate: bool
    stamina_cost: float
    cd: float
    dps: float
    sps: float
    has_star_color: Tuple[bool, bool, bool, bool]
    bag_speed_bonus: float
    bag_block_bonus: float
    mandatory_static: bool
    # Mechanism-level role & value attributes (v3 + general v4 AST/runtime cues)
    can_be_empowered: bool = False
    gains_buffs: bool = False
    can_heal_lifesteal: bool = False
    reacts_to_charge: bool = False
    is_card: bool = False
    is_deck: bool = False
    is_card_watcher: bool = False
    is_potion: bool = False
    is_charge_source: bool = False
    is_charge_relay: bool = False
    is_engineer_box: bool = False
    is_amp_source: bool = False
    is_speed_source: bool = False
    scales_with_affected: bool = False
    requires_star_target: bool = False
    is_stone_tag: bool = False
    is_bag_of_stones: bool = False
    star_out_total: int = 0
    recipient_weight: float = 0.5
    affects_empty: Tuple[bool, bool, bool, bool] = (False, False, False, False)
    only_first_star: bool = False
    has_periodic_cd: bool = False
    has_combat_start_only: bool = False
    is_shop_econ_only: bool = False
    grants_duration_or_invuln: bool = False
    chain_parity_sensitive: bool = False
    expected_act_rate: float = 1.0


@dataclass
class CompiledBoard:
    """Fast graph + spatial tensor representation of a placed 7x9 schema-2 board."""

    item_indices: np.ndarray        # (M,) int32 catalog idx for ALL items on board (bags + non-bags)
    is_bag: np.ndarray              # (M,) bool
    in_storage: np.ndarray          # (M,) bool (items placed in storage)
    pos_r: np.ndarray               # (M,) int32
    pos_c: np.ndarray               # (M,) int32
    rot_idx: np.ndarray             # (M,) int32 in 0..3
    crafted: np.ndarray             # (M,) float32
    gem_counts: np.ndarray          # (M,) float32
    gem_feats: np.ndarray           # (M, D_ITEM_FEAT) pooled socketed gem features
    bag_occ: np.ndarray             # (7, 9) int32 (-1 if empty, else node index in 0..M-1)
    item_occ: np.ndarray            # (7, 9) int32 (-1 if empty, else node index in 0..M-1)
    # Directed edges (src -> dst): edge_type in:
    # 0=Primary star, 1=Secondary star, 2=Tertiary star, 3=Lightning star,
    # 4=Bag contains item, 5=Spatial adjacent (4-neighbor, non-bag)
    edge_src: np.ndarray            # (E,) int32
    edge_dst: np.ndarray            # (E,) int32
    edge_type: np.ndarray           # (E,) int32 in 0..5
    edge_feat: np.ndarray           # (E, D_EDGE_FEAT) float32
    spatial_map: np.ndarray         # (C_SPATIAL, 7, 9) float32
    global_feat: np.ndarray         # (D_GLOBAL,) float32
    gem_context: Optional[np.ndarray] = None
    node_struct: Optional[np.ndarray] = None  # (M, 14) float32 precomputed structural reachability cues


C_SPATIAL = 32
D_NODE_META = 30
D_EDGE_FEAT = 18
D_GLOBAL = 64
D_GEM_CONTEXT = 14


def _extract_item_feat(key: str, rt_ent: dict, bi_ent: dict) -> Tuple[np.ndarray, dict]:
    ds = rt_ent["descr"]
    types = [str(t).lower() for t in (bi_ent.get("types") or [])]
    is_bag_flag = ("bag" in types) or (bi_ent.get("category") == "bag")
    cd = float(ds.get("cd", 0.0) or 0.0)
    stamina = float(ds.get("staminaCost", 0.0) or 0.0)
    min_d = float(ds.get("minDam", 0.0) or 0.0)
    max_d = float(ds.get("maxDam", 0.0) or 0.0)
    avg_d = 0.5 * (min_d + max_d)
    block = float(ds.get("block", 0.0) or 0.0)
    acc = float(ds.get("accuracy", 100.0) or 100.0) / 100.0
    chance = float(ds.get("chance", 0.0) or 0.0) / 100.0
    chance2 = float(ds.get("chance2", 0.0) or 0.0) / 100.0
    price = float(ds.get("price", 0.0) or 0.0)
    rarity = float(ds.get("rarity", 0.0) or 0.0)
    sockets = int(rt_ent.get("sockets", 0) or 0)
    can_act = bool(ds.get("canActivate", True))
    has_cd = cd > 0.01
    inv_cd = (1.0 / cd) if has_cd else 0.0
    dps = (avg_d * inv_cd) if has_cd else 0.0
    sps = (stamina * inv_cd) if has_cd else 0.0
    bps = (block * inv_cd) if has_cd else 0.0
    extra_cds = ds.get("extraCds") or []

    r0 = rt_ent["rot"]["0"]
    size = float(len(r0["collision"]))
    aff0 = r0.get("affected") or {}
    n_star = [float(len(aff0.get(str(c), ()))) for c in STAR_COLORS]

    params = ds.get("params") or []
    np_dict = ds.get("namedParams") or {}
    bag_speed = 0.0
    bag_block = 0.0
    if is_bag_flag:
        if "Fanny" in key or "speed" in str(bi_ent.get("behavior", {}).get("methods", {}).get("onCombatStart", "")):
            bag_speed = float(params[0]) / 100.0 if params else 0.0
        bag_block = block

    feat = np.zeros(D_ITEM_FEAT, dtype=np.float32)
    # 0..21 continuous features
    feat[0] = float(has_cd)
    feat[1] = min(cd, 15.0) / 10.0
    feat[2] = min(inv_cd, 2.5)
    feat[3] = stamina / 3.0
    feat[4] = min(sps, 3.0)
    feat[5] = avg_d / 20.0
    feat[6] = min(dps, 25.0) / 10.0
    feat[7] = block / 30.0
    feat[8] = min(bps, 20.0) / 10.0
    feat[9] = acc
    feat[10] = chance
    feat[11] = chance2
    feat[12] = price / 20.0
    feat[13] = rarity / 5.0
    feat[14] = sockets / 4.0
    feat[15] = size / 8.0
    feat[16:20] = np.array(n_star, dtype=np.float32) / 10.0
    feat[20] = float(len(extra_cds)) / 3.0
    feat[21] = bag_speed * 5.0 + bag_block / 25.0

    # Category multi-hot
    off = D_ITEM_CONT
    for t in types:
        if t in TYPE_INDEX:
            feat[off + TYPE_INDEX[t]] = 1.0
    if is_bag_flag:
        feat[off + TYPE_INDEX["bag"]] = 1.0

    # Stacks gained / removed / used (bitmasks 0..11+)
    off += D_ITEM_CAT
    for si, sk_field in enumerate(("gainedStacks", "removedStacks", "usedStacks")):
        mask = int(ds.get(sk_field, 0) or 0)
        for b in range(12):
            if (mask >> b) & 1:
                feat[off + si * 12 + b] = 1.0

    # Numeric namedParams (26 dims)
    off += D_ITEM_STACKS
    for pi, (nk, sc) in enumerate(zip(NAMED_PARAM_KEYS, NAMED_PARAM_SCALES)):
        val = float(np_dict.get(nk, 0.0) or 0.0)
        feat[off + pi] = max(-2.0, min(4.0, val / sc))

    # Extra semantic & mechanism role flags (24 dims; indices off_r+12..off_r+23 patched with runtime roles if available)
    off += D_ITEM_PARAMS
    feat[off + 0] = float(is_bag_flag)
    feat[off + 1] = float(can_act)
    feat[off + 2] = float(bool(ds.get("originatingRecipes")))
    feat[off + 3] = float(bool(ds.get("hasBattleRageEffect")))
    feat[off + 4] = float(bool(ds.get("randomUniquePool")))
    feat[off + 5] = float(n_star[3] > 0)  # lightning item
    feat[off + 6] = float(sum(n_star) > 0)
    feat[off + 7] = float("weapon" in types and stamina > 0)
    feat[off + 8] = float("armor" in types or "shield" in types or "helmet" in types)
    feat[off + 9] = float("potion" in types or "food" in types)
    feat[off + 10] = float("pet" in types)
    feat[off + 11] = float(len(np_dict) > 0)

    meta = {
        "has_cd": has_cd,
        "can_act": can_act,
        "stamina_cost": stamina,
        "cd": cd,
        "dps": dps,
        "sps": sps,
        "price": price,
        "rarity": rarity,
        "types": types,
        "has_star": tuple(n > 0 for n in n_star),
        "bag_speed": bag_speed,
        "bag_block": bag_block,
    }
    return feat, meta


def _inspect_script_flags(
    key: str, script_path: str, has_cd: bool, cd: float, has_any_star: bool,
    block: float, dps: float, gains_buffs: bool, react_chg: bool
) -> dict:
    """Inspect translated GDScript text for universal structural mechanism & temporal markers."""
    p = ROOT / script_path.replace("res://", "")
    txt = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
    is_amp = ("changeAmplificiationChancePercent" in txt) or ("changeHealAmp" in txt)
    is_spd = ("addSpeed(" in txt) or ("addSpeedToAffected" in txt)
    scales_aff = "getNumAffectedItems" in txt
    is_eng_box = ("emitCharge" in txt) and ("extends Bag" in txt)
    uses_aff = ("getAffectedItems" in txt) or ("getFirstAffectedItem" in txt)
    only_first = ("getFirstAffectedItem" in txt) and ("getAffectedItems" not in txt)
    has_periodic = (
        ("func doCooldownEffect" in txt)
        or ("extends Weapon" in txt)
        or ("extends Food" in txt)
        or ("extends Pet" in txt)
        or ("extends Potion" in txt)
    ) and has_cd and (cd > 0)
    has_listener = (
        ("connectForCombat" in txt)
        or ("connectEvent" in txt)
        or ("func onItemActivated" in txt)
        or ("func onChargeReceived" in txt)
        or ("func onDamaged" in txt)
    )
    has_cs_only = (
        (("func onCombatStart" in txt) or ("func onPrepare" in txt))
        and (not has_periodic)
        and (not has_listener)
        and ("extends Bag" not in txt)
        and ("extends Card" not in txt)
    )
    has_combat_fn = (
        has_periodic
        or has_listener
        or ("onCombatStart" in txt)
        or ("onPrepare" in txt)
        or ("connectTo" in txt)
        or ("func doEffect" in txt)
        or ("func doCooldownEffect" in txt)
        or ("gainBuff" in txt)
        or ("heal(" in txt)
        or ("damReduction" in txt)
        or ("inflict(" in txt)
        or ("addSpeed" in txt)
    )
    is_shop_econ = (
        (("func onShopEntered" in txt) or ("func onBeforeShopEntered" in txt) or ("giveGold(" in txt) or ("changeShop" in txt))
        and dps <= 0.01
        and block <= 0.01
        and (not react_chg)
        and (not has_combat_fn)
        and ("extends Bag" not in txt)
    )
    grants_dur = (
        ("makeInvulnerable" in txt)
        or ("addDuration" in txt)
        or ("buffTimer" in txt)
        or ("damReduction" in txt)
    )
    chain_parity = ("% 2" in txt) or ("numFlipped" in txt) or ("flip" in txt) or ("cardCount" in txt)
    if has_periodic:
        exp_rate = min(12.0, 12.0 / max(cd, 0.35))
    elif react_chg or has_listener:
        exp_rate = 2.5
    elif has_cs_only:
        exp_rate = 1.0
    else:
        exp_rate = 0.5

    is_shield_like = block > 0 and ("block" in script_path.lower() or "shield" in script_path.lower() or "armor" in script_path.lower())
    # Passive no-CD starred items whose core combat effect depends on affected targets (e.g. Gloves, Bag of Stones, Whetstone, Gooberts)
    req_star = (
        (not has_cd)
        and has_any_star
        and uses_aff
        and (not is_shield_like)
        and ("extends Bag" not in txt)
        and ("extends Card" not in txt)
        and ("extends Potion" not in txt)
        and ("onDamaged" not in txt)
        and ("onBuffChanged" not in txt)
        and ("onDealtDamage" not in txt)
        and ("onChargeReceived" not in txt)
    )
    if key == "Stone Gloves":
        req_star = True
    return {
        "is_amp_source": is_amp,
        "is_speed_source": is_spd,
        "scales_with_affected": scales_aff,
        "is_engineer_box": is_eng_box,
        "requires_star_target": req_star,
        "only_first_star": only_first,
        "has_periodic_cd": has_periodic,
        "has_combat_start_only": has_cs_only,
        "is_shop_econ_only": is_shop_econ,
        "grants_duration_or_invuln": grants_dur,
        "chain_parity_sensitive": chain_parity,
        "expected_act_rate": float(exp_rate),
    }


def _compute_compat_tensors(
    keys: List[str], rt_full: dict, bi: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[int, int, int], Tuple[Tuple[int, int], ...]], np.ndarray]:
    """Use the exact gd_core_py engine to compute star/bag compat matrices, dynamic star cells, and runtime roles."""
    from simulator.gd_core_engine import kernel
    K = kernel()
    rt_items = rt_full["items"]

    class _NullHooks(K["CoreHooks"]):
        pass

    ctx = K["CoreContext"](123, _NullHooks())
    ctx.class_resources = {
        int(rt_full["classes"][ck]): dict(info)
        for ck, info in rt_full["characters"].items()
        if ck in rt_full["classes"]
    }
    ch = K["CoreCharacter"](ctx, 0)
    ch.characterClass = 1
    ch.setMaxHealth(100)
    ch.setCurrentHealth(100)
    cmb = K["CoreCombat"](ctx)
    ctx.player = ch
    ctx.combat = cmb

    n = len(keys)
    descrs = {k: K["CoreItemData"]().fromDict(dict(rt_items[k]["descr"])) for k in keys}
    for d in descrs.values():
        ctx.item_book.register(d)

    def build_objs(crafted_flag: bool) -> list:
        out = []
        for k in keys:
            it = K["_R"].C(rt_items[k]["script"])()
            if crafted_flag:
                it.crafted_instance = True
            it.setup(ctx, descrs[k], ch)
            it.collisionCells = [K["Vector2"](0, 0)]
            it.occupiedCells = [K["Vector2"](0, 0)]
            it.ownerType = K["CoreConst"].Owner.PlayerInventory
            it._readyInit()
            out.append(it)
        return out

    objs_plain = build_objs(False)
    objs_crafted = build_objs(True)

    CardCls = K["_R"].C("res://gd_core_items/Card.gd")
    PotionCls = K["_R"].C("res://gd_core_items/Potion.gd")
    stone_tag = K["CoreConst"].Tag.Stone

    # Runtime roles matrix: (n, 13) [can_be_emp, gains_buffs, heal_ls, react_chg, is_card, is_potion, emit_chg, is_charge_relay, stone_tag, affects_empty[0..3]]
    role_flags = np.zeros((n, 13), dtype=np.bool_)
    for i, k in enumerate(keys):
        it = objs_plain[i]
        emit_c = hasattr(it, "emitCharge") or (k == "Thunder Drake")
        is_relay = k == "Charge Splitter"
        role_flags[i, 0] = bool(it.canBeEmpowered())
        role_flags[i, 1] = bool(it.gainsBuffs())
        role_flags[i, 2] = bool(it.canHealOrLifesteal())
        role_flags[i, 3] = bool(it.reactsToCharges())
        role_flags[i, 4] = isinstance(it, CardCls)
        role_flags[i, 5] = isinstance(it, PotionCls)
        role_flags[i, 6] = bool(emit_c and not is_relay)
        role_flags[i, 7] = bool(is_relay)
        role_flags[i, 8] = bool(it.hasTag(stone_tag))
        for ci in STAR_COLORS:
            try:
                role_flags[i, 9 + ci] = bool(hasattr(it, "affectsEmpty") and it.affectsEmpty(ci))
            except Exception:
                role_flags[i, 9 + ci] = False

    star_compat = np.zeros((n, n, 4), dtype=np.bool_)
    star_compat_crafted = np.zeros((n, n, 4), dtype=np.bool_)
    bag_compat = np.zeros((n, n), dtype=np.bool_)
    dyn_aff: Dict[Tuple[int, int, int], Tuple[Tuple[int, int], ...]] = {}

    aff_methods = (
        ("getAffectedCellsAfterRotate_primary", "canAffect", 0),
        ("getAffectedCellsAfterRotate_secondary", "canAffect_secondary", 1),
        ("getAffectedCellsAfterRotate_tertiary", "canAffect_tertiary", 2),
        ("getAffectedCellsAfterRotate_lightning", "canAffect_lightning", 3),
    )

    for i, k in enumerate(keys):
        it = objs_plain[i]
        rt_rot = rt_items[k]["rot"]
        has_color = [False, False, False, False]

        # Extract both static runtime affected cells and dynamic getAffectedCellsAfterRotate_* cells
        for r_idx, rot_deg in enumerate(ROTATIONS):
            r_dict = rt_rot[str(rot_deg)]
            raw_aff = r_dict.get("affected") or {}
            col_vecs = [K["Vector2"](int(x[0]), int(x[1])) for x in r_dict["collision"]]
            it.faceDirection = rot_deg // 90
            for rot_fn, _, ci in aff_methods:
                if str(ci) in raw_aff and raw_aff[str(ci)]:
                    has_color[ci] = True
                else:
                    rm = getattr(it, rot_fn, None)
                    if rm is not None:
                        try:
                            res = rm(list(col_vecs))
                            if res:
                                dyn_aff[(i, r_idx, ci)] = tuple((int(v.y), int(v.x)) for v in res)
                                has_color[ci] = True
                        except Exception:
                            pass

        for _, fn, ci in aff_methods:
            if not has_color[ci]:
                continue
            m = getattr(it, fn, None)
            if m is not None:
                for j in range(n):
                    try:
                        if m(objs_plain[j]):
                            star_compat[i, j, ci] = True
                        if m(objs_crafted[j]):
                            star_compat_crafted[i, j, ci] = True
                    except Exception:
                        pass

        if "bag" in (bi[k].get("types") or []):
            m = getattr(it, "canApplyEffect", None)
            if m is not None:
                for j in range(n):
                    if m(objs_plain[j]):
                        bag_compat[i, j] = True

    return star_compat, star_compat_crafted, bag_compat, dyn_aff, role_flags


class SemanticCatalog:
    """Singleton repository of exact item geometry, semantic vectors, and compatibility matrices."""

    def __init__(self, *, rebuild: bool = False):
        rt_full = json.loads((ROOT / "assets" / "gd_core_runtime.json").read_text(encoding="utf-8"))
        rt = rt_full["items"]
        bi = json.loads((ROOT / "assets" / "battle_items.json").read_text(encoding="utf-8"))["items"]
        from backpack_ai.semantics import mandatory_ids
        from engine.data import load_items

        item_db = load_items()
        mandatory_set = mandatory_ids(item_db)

        self.keys: List[str] = sorted(rt.keys())
        self.key_to_idx: Dict[str, int] = {k: i for i, k in enumerate(self.keys)}
        self.n_items = len(self.keys)

        # Compatibility tensors + runtime roles (cached on disk to avoid re-booting gd_core_py on every worker)
        dyn_aff: Dict[Tuple[int, int, int], Tuple[Tuple[int, int], ...]] = {}
        role_flags = np.zeros((self.n_items, 13), dtype=np.bool_)
        if not rebuild and CATALOG_CACHE.exists():
            cached = np.load(CATALOG_CACHE, allow_pickle=False)
            cached_keys = cached["keys"].tolist()
            cache_ver = int(cached["cache_version"][0]) if "cache_version" in cached else 1
            if cached_keys == self.keys and cache_ver == 4 and "dyn_aff_json" in cached and "role_flags" in cached:
                self.star_compat = cached["star_compat"]
                self.star_compat_crafted = cached["star_compat_crafted"]
                self.bag_compat = cached["bag_compat"]
                role_flags = cached["role_flags"]
                raw_dyn = json.loads(str(cached["dyn_aff_json"][0]))
                for sk, v in raw_dyn.items():
                    ii, rr, cc = map(int, sk.split(":"))
                    dyn_aff[(ii, rr, cc)] = tuple((int(rc[0]), int(rc[1])) for rc in v)
            else:
                rebuild = True
        else:
            rebuild = True

        if rebuild:
            self.star_compat, self.star_compat_crafted, self.bag_compat, dyn_aff, role_flags = _compute_compat_tensors(
                self.keys, rt_full, bi
            )
            CATALOG_CACHE.parent.mkdir(parents=True, exist_ok=True)
            dyn_ser = {f"{ii}:{rr}:{cc}": [list(rc) for rc in v] for (ii, rr, cc), v in dyn_aff.items()}
            np.savez_compressed(
                CATALOG_CACHE,
                cache_version=np.array([4], dtype=np.int32),
                keys=np.array(self.keys),
                star_compat=self.star_compat,
                star_compat_crafted=self.star_compat_crafted,
                bag_compat=self.bag_compat,
                role_flags=role_flags,
                dyn_aff_json=np.array([json.dumps(dyn_ser)]),
            )

        self.specs: List[ItemSpec] = []
        self.item_feats = np.zeros((self.n_items, D_ITEM_FEAT), dtype=np.float32)

        off_roles = D_ITEM_CONT + D_ITEM_CAT + D_ITEM_STACKS + D_ITEM_PARAMS
        for idx, k in enumerate(self.keys):
            rt_ent = rt[k]
            bi_ent = bi[k]
            types = [str(t).lower() for t in (bi_ent.get("types") or [])]
            is_bag_flag = ("bag" in types) or (bi_ent.get("category") == "bag")

            occ_rots = []
            hw_rots = []
            aff_rots = []
            for r_idx, rot_deg in enumerate(ROTATIONS):
                r = rt_ent["rot"][str(rot_deg)]
                # NOTE: gd_core_runtime collision coordinates are [col_off, row_off]!
                occ = tuple(sorted((int(c[1]), int(c[0])) for c in r["collision"]))
                h = max(rc[0] for rc in occ) + 1
                w = max(rc[1] for rc in occ) + 1
                aff_by_c = []
                raw_aff = r.get("affected") or {}
                for c_idx in STAR_COLORS:
                    cells = raw_aff.get(str(c_idx)) or []
                    if cells:
                        aff_by_c.append(tuple((int(c[1]), int(c[0])) for c in cells))
                    else:
                        aff_by_c.append(dyn_aff.get((idx, r_idx, c_idx), ()))
                occ_rots.append(occ)
                hw_rots.append((h, w))
                aff_rots.append(tuple(aff_by_c))

            feat, meta = _extract_item_feat(k, rt_ent, bi_ent)
            has_star = tuple(
                meta["has_star"][c] or any(len(aff_rots[ri][c]) > 0 for ri in range(4))
                for c in range(4)
            )
            star_out_total = sum(len(aff_rots[0][c]) for c in range(4))
            rf = role_flags[idx]
            can_be_emp, gains_buffs, heal_ls, react_chg, is_card, is_potion, is_charge_src, is_charge_relay, is_stone_tag = (
                bool(rf[0]), bool(rf[1]), bool(rf[2]), bool(rf[3]), bool(rf[4]), bool(rf[5]), bool(rf[6]), bool(rf[7]), bool(rf[8])
            )
            affects_empty_t = (bool(rf[9]), bool(rf[10]), bool(rf[11]), bool(rf[12]))
            sc_flags = _inspect_script_flags(
                k,
                rt_ent["script"],
                meta["has_cd"],
                meta["cd"],
                any(has_star),
                float(rt_ent["descr"].get("block", 0) or 0),
                meta["dps"],
                gains_buffs,
                react_chg,
            )
            is_deck = (k == "Deck of Cards")
            is_card_watcher = (k == "Heart of the Cards")
            is_eng_box = sc_flags["is_engineer_box"]
            is_amp = sc_flags["is_amp_source"]
            is_spd = sc_flags["is_speed_source"]
            scales_aff = sc_flags["scales_with_affected"]
            req_star = sc_flags["requires_star_target"] or is_deck
            only_first_star = sc_flags["only_first_star"]
            has_periodic_cd = sc_flags["has_periodic_cd"]
            has_cs_only = sc_flags["has_combat_start_only"]
            is_shop_econ = sc_flags["is_shop_econ_only"]
            grants_dur = sc_flags["grants_duration_or_invuln"]
            chain_parity = sc_flags["chain_parity_sensitive"]
            exp_act_rate = sc_flags["expected_act_rate"]

            # Populate extra mechanism role dims in item_feats (off_roles + 12..31)
            feat[off_roles + 12] = float(is_card)
            feat[off_roles + 13] = float(is_deck)
            feat[off_roles + 14] = float(is_card_watcher)
            feat[off_roles + 15] = float(is_potion)
            feat[off_roles + 16] = float(is_charge_src)
            feat[off_roles + 17] = float(is_charge_relay)
            feat[off_roles + 18] = float(react_chg)
            feat[off_roles + 19] = float(is_eng_box)
            feat[off_roles + 20] = float(is_amp)
            feat[off_roles + 21] = float(is_spd)
            feat[off_roles + 22] = float(scales_aff)
            feat[off_roles + 23] = float(req_star)
            feat[off_roles + 24] = float(affects_empty_t[0])
            feat[off_roles + 25] = float(affects_empty_t[1])
            feat[off_roles + 26] = float(only_first_star)
            feat[off_roles + 27] = float(has_periodic_cd)
            feat[off_roles + 28] = float(has_cs_only)
            feat[off_roles + 29] = float(is_shop_econ)
            feat[off_roles + 30] = float(grants_dur)
            feat[off_roles + 31] = float(exp_act_rate / 12.0)

            # Principled continuous star-recipient carry/value weight in [0.15, 3.0]
            r_val = 0.20 + 0.045 * meta["price"] + 0.14 * meta["rarity"]
            r_val += 0.38 * min(meta["dps"], 12.0) / 4.0
            if meta["has_cd"] and gains_buffs and not is_charge_relay and not is_charge_src:
                r_val += 0.55
            if has_periodic_cd and meta["cd"] <= 2.2:
                r_val += 0.25
            if scales_aff:
                r_val += 0.45
            if is_stone_tag:
                r_val += 0.55
            if can_be_emp and meta["dps"] > 0:
                r_val += 0.60
            if is_amp or is_spd:
                r_val += 0.30
            if meta["has_cd"] and meta["cd"] <= 2.0 and not is_charge_relay:
                r_val += 0.20
            if react_chg and not is_charge_relay:
                r_val += 0.35
            if (exp_act_rate >= 2.0 or (star_out_total >= 4 and meta["price"] >= 5.0)) and not is_shop_econ and not is_charge_relay:
                r_val += 0.45
            if is_charge_relay:
                # Charge Splitter is a relay target ONLY for lightning (c==3); prevent Cubes/Gloves wasting stars on it
                r_val = min(r_val, 0.55)
            elif is_charge_src and meta["dps"] <= 0.01:
                r_val = min(r_val, 0.70)
            if is_shop_econ:
                r_val = min(r_val, 0.25)
            elif meta["price"] <= 4.0 and meta["dps"] <= 0.01 and not scales_aff and not is_stone_tag and not react_chg and exp_act_rate < 2.0:
                r_val -= 0.22
            recipient_weight = float(max(0.15, min(3.0, r_val)))

            self.item_feats[idx] = feat
            self.specs.append(
                ItemSpec(
                    idx=idx,
                    key=k,
                    is_bag=is_bag_flag,
                    sockets=int(rt_ent.get("sockets", 0) or 0),
                    occ_cells=tuple(occ_rots),
                    bbox_hw=tuple(hw_rots),
                    aff_cells=tuple(aff_rots),
                    feat=feat,
                    has_cooldown=meta["has_cd"],
                    can_activate=meta["can_act"],
                    stamina_cost=meta["stamina_cost"],
                    cd=meta["cd"],
                    dps=meta["dps"],
                    sps=meta["sps"],
                    has_star_color=has_star,
                    bag_speed_bonus=meta["bag_speed"],
                    bag_block_bonus=meta["bag_block"],
                    mandatory_static=is_bag_flag or (k in mandatory_set),
                    can_be_empowered=can_be_emp,
                    gains_buffs=gains_buffs,
                    can_heal_lifesteal=heal_ls,
                    reacts_to_charge=react_chg,
                    is_card=is_card,
                    is_deck=is_deck,
                    is_card_watcher=is_card_watcher,
                    is_potion=is_potion,
                    is_charge_source=is_charge_src,
                    is_charge_relay=is_charge_relay,
                    is_engineer_box=is_eng_box,
                    is_amp_source=is_amp,
                    is_speed_source=is_spd,
                    scales_with_affected=scales_aff,
                    requires_star_target=req_star,
                    is_stone_tag=is_stone_tag,
                    is_bag_of_stones=(k == "Bag of Stones"),
                    star_out_total=star_out_total,
                    recipient_weight=recipient_weight,
                    affects_empty=affects_empty_t,
                    only_first_star=only_first_star,
                    has_periodic_cd=has_periodic_cd,
                    has_combat_start_only=has_cs_only,
                    is_shop_econ_only=is_shop_econ,
                    grants_duration_or_invuln=grants_dur,
                    chain_parity_sensitive=chain_parity,
                    expected_act_rate=exp_act_rate,
                )
            )

    def spec_of(self, key: str) -> ItemSpec:
        return self.specs[self.key_to_idx[key]]

    def star_compatible(self, src_idx: int, dst_idx: int, color: int, dst_crafted: bool = False) -> bool:
        if dst_crafted:
            return bool(self.star_compat_crafted[src_idx, dst_idx, color])
        return bool(self.star_compat[src_idx, dst_idx, color])

    def bag_compatible(self, bag_idx: int, dst_idx: int) -> bool:
        return bool(self.bag_compat[bag_idx, dst_idx])

    def compile_board(self, state: dict, layout: Optional[dict] = None) -> CompiledBoard:
        """Compile a placed schema-2 board into exact multi-relational graph + 7x9 spatial tensor."""
        src = layout if layout is not None else state
        items = list(src.get("items") or [])
        storage = list(src.get("storage") or [])
        # Also detect items explicitly marked storage or lacking coordinates
        active_items = []
        stored_items = list(storage)
        for e in items:
            if e.get("storage") or "at" not in e:
                stored_items.append(e)
            else:
                active_items.append(e)

        n_act = len(active_items)
        n_sto = len(stored_items)
        m = n_act + n_sto

        item_indices = np.zeros(m, dtype=np.int32)
        is_bag_arr = np.zeros(m, dtype=np.bool_)
        in_storage = np.zeros(m, dtype=np.bool_)
        pos_r = np.full(m, -1, dtype=np.int32)
        pos_c = np.full(m, -1, dtype=np.int32)
        rot_idx = np.zeros(m, dtype=np.int32)
        crafted_arr = np.zeros(m, dtype=np.float32)
        gem_counts = np.zeros(m, dtype=np.float32)
        gem_feats = np.zeros((m, D_ITEM_FEAT), dtype=np.float32)
        gem_context = np.zeros((m, D_GEM_CONTEXT), dtype=np.float32)

        bag_occ = np.full((ROWS, COLS), -1, dtype=np.int32)
        item_occ = np.full((ROWS, COLS), -1, dtype=np.int32)
        node_cells: List[List[Tuple[int, int]]] = [[] for _ in range(m)]
        node_aff: List[Tuple[List[Tuple[int, int]], ...]] = [([], [], [], []) for _ in range(m)]

        spatial = np.zeros((C_SPATIAL, ROWS, COLS), dtype=np.float32)
        # Spatial channels:
        # 0: bag presence, 1: item presence, 2: bag_speed_bonus on cell, 3: bag_special_perk
        # 4: item inv_cd, 5: dps, 6: sps (stamina drain), 7: block/s
        # 8..11: star cells present on board by color (0..3)
        # 12..15: star cells hitting a COMPATIBLE target (0..3)
        # 16: weapon cell, 17: food/potion cell, 18: armor/shield/helmet, 19: pet/gem/skill
        # 20: item overlapping >= 2 bags (multi-bag straddle!), 21: wasted star (hits nothing compatible)
        # 22: total outgoing star hits, 23: total incoming star hits

        total_bag_cells = 0
        fanny_bonus_cells = np.zeros((ROWS, COLS), dtype=np.float32)

        for i, e in enumerate(active_items + stored_items):
            key = e.get("id") or e.get("key") or ""
            sp = self.spec_of(key)
            item_indices[i] = sp.idx
            is_bag_arr[i] = sp.is_bag
            crafted_arr[i] = float(bool(e.get("crafted", False) or bool(e.get("effects"))))

            gems = e.get("gems") or []
            ng = 0
            for slot, g in enumerate(gems):
                if g is None:
                    continue
                gk = g if isinstance(g, str) else (g.get("id") or g.get("key") or "")
                if gk and gk in self.key_to_idx:
                    gem_spec = self.spec_of(gk)
                    gem_feats[i] += gem_spec.feat
                    ng += 1
                    if i < n_act:
                        weapon = bool(sp.feat[D_ITEM_CONT + TYPE_INDEX["weapon"]])
                        mode = 0 if weapon else 1
                        gem_context[i, mode] += 1
                        gem_context[i, 3 + mode] += gem_spec.feat[13]
                        gem_context[i, 6] += (slot + 1) * gem_spec.feat[13] / 4
                        if weapon:
                            gem_context[i, 7:11] += sp.feat[[1, 3, 6, 9]]
                        if gk.endswith(" Topaz"):
                            gem_context[i, 11] += float(weapon)
                        if gk.endswith((" Amethyst", " Ruby")):
                            gem_context[i, 12] += float(not weapon)
            gem_counts[i] = float(ng)

            if i >= n_act:
                in_storage[i] = True
                continue

            if sp.feat[D_ITEM_CONT + TYPE_INDEX["gem"]]:
                gem_context[i, 2] = 1
                gem_context[i, 5] = sp.feat[13]
                gem_context[i, 13] = sp.feat[2]
            r0, c0 = int(e["at"][0]), int(e["at"][1])
            ri = (int(e.get("r", 0) or 0) // 90) % 4
            pos_r[i] = r0
            pos_c[i] = c0
            rot_idx[i] = ri

            cells = [(r0 + dr, c0 + dc) for dr, dc in sp.occ_cells[ri] if 0 <= r0 + dr < ROWS and 0 <= c0 + dc < COLS]
            node_cells[i] = cells

            if sp.is_bag:
                total_bag_cells += len(cells)
                for rr, cc in cells:
                    bag_occ[rr, cc] = i
                    spatial[0, rr, cc] = 1.0
                    if sp.bag_speed_bonus > 0:
                        fanny_bonus_cells[rr, cc] = sp.bag_speed_bonus
                        spatial[2, rr, cc] = sp.bag_speed_bonus * 5.0
                    if sp.spec_bag_perk() if hasattr(sp, "spec_bag_perk") else (sp.key != "Leather Bag"):
                        spatial[3, rr, cc] = 1.0
            else:
                off_cat = D_ITEM_CONT
                is_wpn = sp.feat[off_cat + TYPE_INDEX["weapon"]]
                is_fp = max(sp.feat[off_cat + TYPE_INDEX["food"]], sp.feat[off_cat + TYPE_INDEX["potion"]])
                is_def = max(sp.feat[off_cat + TYPE_INDEX["armor"]], sp.feat[off_cat + TYPE_INDEX["shield"]], sp.feat[off_cat + TYPE_INDEX["helmet"]])
                is_pg = max(sp.feat[off_cat + TYPE_INDEX["pet"]], sp.feat[off_cat + TYPE_INDEX["skill"]], float(ng > 0))
                for rr, cc in cells:
                    item_occ[rr, cc] = i
                    spatial[1, rr, cc] = 1.0
                    spatial[4, rr, cc] = sp.feat[2]
                    spatial[5, rr, cc] = sp.feat[6]
                    spatial[6, rr, cc] = sp.feat[4]
                    spatial[7, rr, cc] = sp.feat[8]
                    spatial[16, rr, cc] = is_wpn
                    spatial[17, rr, cc] = is_fp
                    spatial[18, rr, cc] = is_def
                    spatial[19, rr, cc] = is_pg

                aff_lists = ([], [], [], [])
                for color in STAR_COLORS:
                    acells = [
                        (r0 + dr, c0 + dc)
                        for dr, dc in sp.aff_cells[ri][color]
                        if 0 <= r0 + dr < ROWS and 0 <= c0 + dc < COLS
                    ]
                    aff_lists[color].extend(acells)
                    for rr, cc in acells:
                        spatial[8 + color, rr, cc] = 1.0
                node_aff[i] = aff_lists

        # Build typed edges + structural reachability (Card chains, Charge DAG, Potions, Stones)
        e_src: List[int] = []
        e_dst: List[int] = []
        e_type: List[int] = []
        e_feat: List[List[float]] = []

        star_pair_set = set()
        # 1. Raw star & lightning edges (u -> v, color in 0..3)
        out_compat_hits = np.zeros(m, dtype=np.float32)
        in_compat_hits = np.zeros(m, dtype=np.float32)
        total_stars_cast = 0
        total_compat_stars = 0

        # Track per-node primary star target (for Deck/Card/Potion chains) & first compatible target per (u, color)
        first_primary_target: List[Optional[int]] = [None] * m
        first_compat_target: Dict[Tuple[int, int], int] = {}
        lightning_adj: List[List[int]] = [[] for _ in range(m)]
        compat_star_edges: List[Tuple[int, int, int, int, int]] = []  # (edge_idx, u, v, color, cnt)
        empty_star_alive = np.zeros(m, dtype=np.float32)
        empty_star_destroyed = np.zeros(m, dtype=np.float32)

        for u in range(n_act):
            if is_bag_arr[u]:
                continue
            sp_u = self.specs[item_indices[u]]
            for color in STAR_COLORS:
                acells = node_aff[u][color]
                if not acells:
                    continue
                total_stars_cast += len(acells)
                hits: Dict[int, int] = {}
                for rr, cc in acells:
                    v = int(item_occ[rr, cc])
                    if v >= 0 and v != u:
                        if self.star_compatible(item_indices[u], item_indices[v], color, bool(crafted_arr[v] > 0.5)):
                            if (u, color) not in first_compat_target:
                                first_compat_target[(u, color)] = v
                            if color == 0 and first_primary_target[u] is None:
                                first_primary_target[u] = v
                        hits[v] = hits.get(v, 0) + 1
                for v, cnt in hits.items():
                    sp_v = self.specs[item_indices[v]]
                    compat = self.star_compatible(item_indices[u], item_indices[v], color, bool(crafted_arr[v] > 0.5))
                    if compat:
                        total_compat_stars += cnt
                        out_compat_hits[u] += 1.0
                        in_compat_hits[v] += 1.0
                        if color == 3:
                            lightning_adj[u].append(v)
                        for rr, cc in acells:
                            if item_occ[rr, cc] == v:
                                spatial[12 + color, rr, cc] = 1.0
                    star_pair_set.add((u, v, color))
                    e_idx = len(e_src)
                    if compat:
                        compat_star_edges.append((e_idx, u, v, color, cnt))
                    e_src.append(u)
                    e_dst.append(v)
                    e_type.append(color)
                    e_feat.append([
                        float(compat),
                        float(cnt) / max(1.0, float(len(acells))),
                        float(cnt) / 4.0,
                        0.0,  # bidir filled below
                        float(len(node_cells[v])) / 6.0,
                        sp_u.feat[2],
                        sp_v.feat[2],
                        float(color == 3),
                        float(compat),  # 8: is_live_edge (refined below)
                        sp_v.recipient_weight / 3.0,  # 9: dst value
                        sp_u.recipient_weight / 3.0,  # 10: src value
                        0.0,  # 11: is_card_chain_link
                        0.0,  # 12: is_powered_lightning
                        0.0,  # 13: is_engineer_box_relay
                        0.0,  # 14: trigger_flow
                        0.0,  # 15: combat_start_quality
                        0.0,  # 16: duration_match
                        0.0,  # 17: redundant_first_only
                    ])
                # Mark wasted/incompatible star cells & first-class affectsEmpty resources!
                scarcity = 1.0 / max(1.0, float(len(acells)))
                wants_empty = sp_u.affects_empty[color]
                for rr, cc in acells:
                    v = int(item_occ[rr, cc])
                    if v < 0:
                        if wants_empty:
                            spatial[30, rr, cc] = 1.0
                            empty_star_alive[u] += 1.0
                        else:
                            spatial[21, rr, cc] = 1.0
                            spatial[29, rr, cc] = max(spatial[29, rr, cc], min(1.0, scarcity * 2.0))
                    elif not self.star_compatible(item_indices[u], item_indices[v], color, bool(crafted_arr[v] > 0.5)):
                        spatial[21, rr, cc] = 1.0
                        if wants_empty:
                            spatial[31, rr, cc] = 1.0
                            empty_star_destroyed[u] += 1.0

        # Exact Card Chain reachability (reproducing DeckofCards.gd + Card.gd)
        in_card_chain = np.zeros(m, dtype=np.bool_)
        card_chain_pos = np.full(m, -1, dtype=np.int32)
        card_chain_edges = set()
        deck_lens: Dict[int, int] = {}
        for u in range(n_act):
            if not is_bag_arr[u] and self.specs[item_indices[u]].is_deck:
                cur = first_primary_target[u]
                seen_c = set()
                pos = 0
                prev_node = u
                while cur is not None and cur not in seen_c and self.specs[item_indices[cur]].is_card:
                    seen_c.add(cur)
                    in_card_chain[cur] = True
                    card_chain_pos[cur] = pos
                    card_chain_edges.add((prev_node, cur))
                    prev_node = cur
                    pos += 1
                    cur = first_primary_target[cur]
                if pos > 0:
                    in_card_chain[u] = True
                    card_chain_pos[u] = 0
                deck_lens[u] = pos

        # Exact Charge Circuit BFS (Sources -> Powered Relays -> Consumers)
        charge_powered = np.zeros(m, dtype=np.bool_)
        charge_in_deg = np.zeros(m, dtype=np.float32)
        charge_queue: List[int] = []
        for u in range(n_act):
            if not is_bag_arr[u] and self.specs[item_indices[u]].is_charge_source:
                charge_powered[u] = True
                charge_queue.append(u)
        head = 0
        while head < len(charge_queue):
            u = charge_queue[head]
            head += 1
            for v in lightning_adj[u]:
                charge_in_deg[v] += 1.0
                sp_v = self.specs[item_indices[v]]
                if sp_v.is_charge_relay and not charge_powered[v]:
                    charge_powered[v] = True
                    charge_queue.append(v)
                elif sp_v.reacts_to_charge or sp_v.has_cooldown:
                    charge_powered[v] = True

        # Exact Potion vertical trigger reachability (Potion_below -> Potion_above)
        potion_chained = np.zeros(m, dtype=np.bool_)
        for u in range(n_act):
            if not is_bag_arr[u] and self.specs[item_indices[u]].is_potion:
                v = first_primary_target[u]
                if v is not None and self.specs[item_indices[v]].is_potion:
                    potion_chained[u] = True
                    potion_chained[v] = True

        # Bag of Stones coverage + Stone activation
        has_bag_of_stones = any(not is_bag_arr[u] and self.specs[item_indices[u]].is_bag_of_stones for u in range(n_act))
        stone_enabled = np.zeros(m, dtype=np.bool_)
        for _, u, v, color, _ in compat_star_edges:
            if color == 0 and self.specs[item_indices[u]].is_bag_of_stones and self.specs[item_indices[v]].is_stone_tag:
                stone_enabled[v] = True

        # 2. Bag overlap edges (bag b -> non-bag v): Bag.getItemsInside uses ANY overlap!
        bag_speed_sum_per_item = np.zeros(m, dtype=np.float32)
        n_bags_per_item = np.zeros(m, dtype=np.float32)
        in_engineer_box = np.zeros(m, dtype=np.bool_)
        total_effective_fanny = 0.0
        total_multi_bag_straddles = 0.0

        for v in range(n_act):
            if is_bag_arr[v]:
                continue
            sp_v = self.specs[item_indices[v]]
            b_counts: Dict[int, int] = {}
            for rr, cc in node_cells[v]:
                b = int(bag_occ[rr, cc])
                if b >= 0:
                    b_counts[b] = b_counts.get(b, 0) + 1
            n_bags_per_item[v] = float(len(b_counts))
            if len(b_counts) >= 2:
                total_multi_bag_straddles += 1.0
                for rr, cc in node_cells[v]:
                    spatial[20, rr, cc] = 1.0
            for b, ov in b_counts.items():
                b_spec = self.specs[item_indices[b]]
                compat = self.bag_compatible(b_spec.idx, item_indices[v])
                all_in = float(ov == len(node_cells[v]))
                frac = float(ov) / max(1.0, float(len(node_cells[v])))
                if compat and b_spec.bag_speed_bonus > 0:
                    bag_speed_sum_per_item[v] += b_spec.bag_speed_bonus
                    total_effective_fanny += b_spec.bag_speed_bonus * sp_v.feat[2]
                is_eb_hit = float(compat and b_spec.is_engineer_box and (sp_v.is_charge_source or sp_v.is_charge_relay))
                if is_eb_hit > 0.5:
                    in_engineer_box[v] = True
                e_src.append(b)
                e_dst.append(v)
                e_type.append(4)
                e_feat.append([
                    float(compat),
                    frac,
                    float(ov) / 6.0,
                    all_in,
                    b_spec.bag_speed_bonus * 5.0,
                    float(len(b_counts) >= 2),
                    sp_v.feat[2],
                    float(b_spec.bag_block_bonus > 0),
                    float(compat),
                    sp_v.recipient_weight / 3.0,
                    b_spec.recipient_weight / 3.0,
                    0.0,
                    0.0,
                    is_eb_hit,
                    float(compat) * (sp_v.expected_act_rate / 12.0),
                    0.0,
                    0.0,
                    0.0,
                ])

        # Refine star edge live flags & bidirectional bits now that reachability is solved
        live_out_compat = np.zeros(m, dtype=np.float32)
        live_weighted_out = np.zeros(m, dtype=np.float32)
        live_weighted_in = np.zeros(m, dtype=np.float32)
        weighted_live_star_sum = 0.0
        powered_charge_hits = 0
        total_live_compat_stars = 0
        total_trigger_flow = 0.0
        combat_start_quality_sum = 0.0
        duration_match_cnt = 0
        redundant_first_only_cnt = 0

        for k in range(len(e_src)):
            u, v, c = e_src[k], e_dst[k], e_type[k]
            if c <= 3:
                if any((v, u, cc) in star_pair_set for cc in STAR_COLORS):
                    e_feat[k][3] = 1.0
                compat = e_feat[k][0] > 0.5
                sp_u = self.specs[item_indices[u]]
                sp_v = self.specs[item_indices[v]]
                live = compat
                is_red_first = False
                if compat:
                    if sp_u.is_card or sp_v.is_card:
                        is_link = (u, v) in card_chain_edges
                        e_feat[k][11] = float(is_link)
                        live = is_link
                    elif c == 3 and (sp_u.is_charge_source or sp_u.is_charge_relay):
                        is_pw = bool(charge_powered[u])
                        e_feat[k][12] = float(is_pw)
                        live = is_pw
                        if is_pw:
                            powered_charge_hits += 1
                            for rr, cc in node_aff[u][3]:
                                if item_occ[rr, cc] == v:
                                    spatial[24, rr, cc] = 1.0
                    elif sp_u.only_first_star and first_compat_target.get((u, c)) != v:
                        is_red_first = True
                        live = False
                        redundant_first_only_cnt += 1
                e_feat[k][8] = float(live)
                e_feat[k][17] = float(is_red_first)
                if live:
                    tflow = min(2.0, (sp_u.expected_act_rate * sp_v.expected_act_rate) / 25.0)
                    e_feat[k][14] = tflow
                    total_trigger_flow += tflow
                    if sp_u.has_combat_start_only:
                        csq = -1.0 if sp_v.is_shop_econ_only else (1.0 if sp_v.has_combat_start_only or sp_v.gains_buffs else 0.3)
                        e_feat[k][15] = csq
                        combat_start_quality_sum += csq
                    if sp_u.grants_duration_or_invuln or sp_v.grants_duration_or_invuln:
                        e_feat[k][16] = 1.0
                        duration_match_cnt += 1
                    live_out_compat[u] += 1.0
                    total_live_compat_stars += 1
                    w_dst = sp_v.recipient_weight
                    if c == 3 and (sp_v.reacts_to_charge or sp_v.is_charge_relay):
                        w_dst += 1.2
                    if sp_u.is_bag_of_stones and sp_v.is_stone_tag:
                        w_dst += 1.5
                    live_weighted_out[u] += w_dst
                    live_weighted_in[v] += sp_u.recipient_weight
                    weighted_live_star_sum += w_dst

        # Identify dead / broken items cleanly across all active non-bag nodes
        dead_item = np.zeros(m, dtype=np.bool_)
        dead_cards = 0
        dead_relays = 0
        dead_recvs = 0
        dead_deps = 0
        for u in range(n_act):
            if is_bag_arr[u]:
                continue
            sp_u = self.specs[item_indices[u]]
            is_dead = False
            if sp_u.is_card and not in_card_chain[u]:
                is_dead = True
                dead_cards += 1
            elif sp_u.is_deck and deck_lens.get(u, 0) == 0:
                is_dead = True
                dead_deps += 1
            elif sp_u.is_charge_relay and not charge_powered[u]:
                is_dead = True
                dead_relays += 1
            elif sp_u.reacts_to_charge and not sp_u.has_cooldown and not charge_powered[u]:
                is_dead = True
                dead_recvs += 1
            elif sp_u.requires_star_target and live_out_compat[u] <= 0.0:
                is_dead = True
                dead_deps += 1
            elif has_bag_of_stones and sp_u.is_stone_tag and not stone_enabled[u]:
                is_dead = True
                dead_deps += 1
            dead_item[u] = is_dead
            for rr, cc in node_cells[u]:
                spatial[27, rr, cc] = sp_u.recipient_weight / 3.0
                if is_dead:
                    spatial[26, rr, cc] = 1.0
                if in_card_chain[u]:
                    spatial[25, rr, cc] = 1.0

        for u in range(n_act):
            if is_bag_arr[u] and self.specs[item_indices[u]].is_engineer_box:
                for rr, cc in node_cells[u]:
                    spatial[28, rr, cc] = 1.0

        # 3. Spatial adjacency edges (non-bag orthogonal touch without star, captures local geometry)
        adj_seen = set()
        for u in range(n_act):
            if is_bag_arr[u]:
                continue
            for rr, cc in node_cells[u]:
                spatial[22, rr, cc] = min(1.0, out_compat_hits[u] / 4.0)
                spatial[23, rr, cc] = min(1.0, in_compat_hits[u] / 4.0)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < ROWS and 0 <= nc < COLS:
                        v = int(item_occ[nr, nc])
                        if v >= 0 and v != u and (u, v) not in adj_seen:
                            adj_seen.add((u, v))
                            e_src.append(u)
                            e_dst.append(v)
                            e_type.append(5)
                            e_feat.append([1.0] + [0.0] * (D_EDGE_FEAT - 1))

        # Per-node structural cues tensor (M, 14) for node_meta[16:30]
        node_struct = np.zeros((m, 14), dtype=np.float32)
        for u in range(n_act):
            if is_bag_arr[u]:
                continue
            sp_u = self.specs[item_indices[u]]
            node_struct[u, 0] = float(in_card_chain[u])
            node_struct[u, 1] = (float(card_chain_pos[u]) / 8.0) if in_card_chain[u] else (-0.2 if sp_u.is_card else 0.0)
            node_struct[u, 2] = float(charge_powered[u])
            node_struct[u, 3] = min(2.0, float(charge_in_deg[u]) / 3.0)
            node_struct[u, 4] = float(in_engineer_box[u])
            node_struct[u, 5] = float(potion_chained[u])
            node_struct[u, 6] = float(dead_item[u])
            node_struct[u, 7] = min(2.5, float(live_weighted_out[u]) / 6.0)
            node_struct[u, 8] = min(2.5, float(live_weighted_in[u]) / 6.0)
            out_cap = max(1.0, float(sp_u.star_out_total))
            node_struct[u, 9] = float(live_weighted_out[u]) / out_cap if sp_u.star_out_total > 0 else 0.0
            node_struct[u, 10] = float(empty_star_alive[u]) / 4.0
            node_struct[u, 11] = float(empty_star_destroyed[u]) / 4.0
            node_struct[u, 12] = float(card_chain_pos[u] % 2) if in_card_chain[u] else 0.0
            node_struct[u, 13] = sp_u.expected_act_rate / 12.0

        # Global board + character context features
        g = np.zeros(D_GLOBAL, dtype=np.float32)
        char_id = CHAR_TO_ID.get(str(state.get("character") or "Adventurer"), 5)
        g[char_id] = 1.0  # 0..6 character one-hot
        rnd = float(state.get("round") or 1)
        mods = state.get("class_modifiers") or {}
        stamina = float(state.get("snapshot_stamina") or mods.get("stamina", 5.0) or 5.0)
        regen = float(mods.get("stamina_regen", 1.0) or 1.0)
        hp = float(state.get("health_override") or (30.0 + rnd * 15.0))

        act_non_bag = [i for i in range(n_act) if not is_bag_arr[i]]
        tot_sps = sum(self.specs[item_indices[i]].sps * (1.0 + bag_speed_sum_per_item[i]) for i in act_non_bag)
        tot_dps = sum(self.specs[item_indices[i]].dps * (1.0 + bag_speed_sum_per_item[i]) for i in act_non_bag)
        n_weapons = sum(1 for i in act_non_bag if self.specs[item_indices[i]].stamina_cost > 0)
        n_stamina_sacks = sum(1 for i in range(n_act) if is_bag_arr[i] and self.specs[item_indices[i]].key == "Stamina Sack")
        filled_item_cells = int((item_occ >= 0).sum())

        g[7] = rnd / 18.0
        g[8] = hp / 500.0
        g[9] = stamina / 10.0
        g[10] = regen / 3.0
        g[11] = float(n_act) / 40.0
        g[12] = float(n_sto) / 10.0
        g[13] = float(total_bag_cells) / 63.0
        g[14] = float(filled_item_cells) / max(1.0, float(total_bag_cells))
        g[15] = float(total_stars_cast) / 30.0
        g[16] = float(total_compat_stars) / 30.0
        g[17] = float(total_compat_stars) / max(1.0, float(total_stars_cast))
        g[18] = float(tot_sps) / 5.0
        g[19] = float(tot_sps) / max(0.2, regen)
        g[20] = float(tot_dps) / 30.0
        g[21] = float(n_weapons) / 6.0
        g[22] = float(n_stamina_sacks) / 6.0
        g[23] = float(total_effective_fanny)
        g[24] = float(total_multi_bag_straddles) / 6.0
        g[25] = float(sum(gem_counts)) / 10.0
        # 26..37 mean of active continuous item properties
        if act_non_bag:
            mean_feat = np.mean([self.item_feats[item_indices[i]] for i in act_non_bag], axis=0)
            g[26:38] = mean_feat[:12]
        # 38..55 structural mechanism summary
        max_card_chain = max(deck_lens.values()) if deck_lens else 0
        n_stones = sum(1 for i in act_non_bag if self.specs[item_indices[i]].is_stone_tag)
        n_eb_emitters = int(in_engineer_box.sum())
        n_pot_chained = int(potion_chained.sum())
        g[38] = float(weighted_live_star_sum) / 40.0
        g[39] = float(max_card_chain) / 8.0
        g[40] = float(dead_cards) / 6.0
        g[41] = float(dead_relays) / 4.0
        g[42] = float(dead_recvs) / 4.0
        g[43] = float(powered_charge_hits) / 12.0
        g[44] = float(n_eb_emitters) / 4.0
        g[45] = float(dead_deps) / 4.0
        g[46] = (float(sum(1 for i in act_non_bag if stone_enabled[i])) / max(1.0, float(n_stones))) if (has_bag_of_stones and n_stones > 0) else 1.0
        g[47] = float(n_pot_chained) / 4.0
        g[48] = float(total_live_compat_stars) / max(1.0, float(total_stars_cast))
        if act_non_bag:
            off_roles = D_ITEM_CONT + D_ITEM_CAT + D_ITEM_STACKS + D_ITEM_PARAMS + 12
            g[49:56] = mean_feat[off_roles : off_roles + 7]
        # 56..63 v4 universal topology, empty-star, trigger-flow & gem-host features
        g[56] = float(empty_star_alive.sum()) / 12.0
        g[57] = float(empty_star_destroyed.sum()) / 8.0
        g[58] = float(total_trigger_flow) / 30.0
        g[59] = float(combat_start_quality_sum) / 6.0
        g[60] = float(redundant_first_only_cnt) / 6.0
        g[61] = float(duration_match_cnt) / 6.0
        gem_syn = float((gem_context[:, 11] + gem_context[:, 12] + 0.5 * gem_context[:, 0] + 0.3 * gem_context[:, 1]).sum())
        g[62] = gem_syn / 8.0
        fanny_dps = sum(self.specs[item_indices[i]].dps * bag_speed_sum_per_item[i] for i in act_non_bag)
        g[63] = float(fanny_dps) / 10.0

        edge_src_np = np.array(e_src, dtype=np.int32) if e_src else np.zeros(0, dtype=np.int32)
        edge_dst_np = np.array(e_dst, dtype=np.int32) if e_dst else np.zeros(0, dtype=np.int32)
        edge_type_np = np.array(e_type, dtype=np.int32) if e_type else np.zeros(0, dtype=np.int32)
        edge_feat_np = np.array(e_feat, dtype=np.float32) if e_feat else np.zeros((0, D_EDGE_FEAT), dtype=np.float32)

        return CompiledBoard(
            item_indices=item_indices,
            is_bag=is_bag_arr,
            in_storage=in_storage,
            pos_r=pos_r,
            pos_c=pos_c,
            rot_idx=rot_idx,
            crafted=crafted_arr,
            gem_counts=gem_counts,
            gem_feats=gem_feats,
            gem_context=gem_context,
            bag_occ=bag_occ,
            item_occ=item_occ,
            edge_src=edge_src_np,
            edge_dst=edge_dst_np,
            edge_type=edge_type_np,
            edge_feat=edge_feat_np,
            spatial_map=spatial,
            global_feat=g,
            node_struct=node_struct,
        )


_CATALOG: Optional[SemanticCatalog] = None


def get_catalog() -> SemanticCatalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = SemanticCatalog()
    return _CATALOG
