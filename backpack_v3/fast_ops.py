"""Zero-allocation ctypes bindings for native C11 accelerator (backpack_v3/native_fast/libbpb_fast.dll)."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np

from backpack_v3 import ROWS, COLS

_NATIVE_DIR = Path(__file__).resolve().parent / "native_fast"
_LIB_NAME = "libbpb_fast.dll" if sys.platform == "win32" else ("libbpb_fast.dylib" if sys.platform == "darwin" else "libbpb_fast.so")
_LIB_PATH = _NATIVE_DIR / _LIB_NAME

_LIB = None
_CAT_INITED_ID = 0
_PL_INITED_ID = 0


def _p_i32(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _p_i8(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _p_u64(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _p_f32(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def get_fast_lib() -> Optional[ctypes.CDLL]:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _LIB_PATH.exists():
        return None
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.fast_init_catalog.argtypes = [
        ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_u64_p, c_u64_p, c_u64_p, c_u64_p,
        c_f32_p, c_i32_p, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i8_p, c_i8_p,
        c_i32_p, c_i8_p, c_i8_p,
    ]
    lib.fast_init_catalog.restype = ctypes.c_int

    lib.fast_init_placements.argtypes = [
        ctypes.c_int,
        c_i32_p, c_u64_p, c_u64_p, c_i32_p, c_u64_p, c_u64_p,
        c_f32_p, c_f32_p, c_i32_p,
    ]
    lib.fast_init_placements.restype = ctypes.c_int

    lib.fast_compile_board.argtypes = [
        ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p, c_f32_p,
        c_i32_p, c_f32_p, c_f32_p,
    ]
    lib.fast_compile_board.restype = ctypes.c_int

    lib.fast_build_step_tensors.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, c_i32_p,
        ctypes.c_float, ctypes.c_int,
        c_i32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_i32_p, c_i32_p,
    ]
    lib.fast_build_step_tensors.restype = ctypes.c_int

    lib.fast_affinity_score.argtypes = [
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, c_i32_p,
        ctypes.c_int, c_i32_p, c_i32_p, c_i32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.fast_affinity_score.restype = ctypes.c_float

    _LIB = lib
    return lib


def ensure_catalog_inited(cat) -> Optional[ctypes.CDLL]:
    global _CAT_INITED_ID
    lib = get_fast_lib()
    if lib is None:
        return None
    if _CAT_INITED_ID == id(cat):
        return lib

    n = cat.n_items
    is_bag = np.array([1 if sp.is_bag else 0 for sp in cat.specs], dtype=np.int32)
    n_cells = np.array([sp.n_cells for sp in cat.specs], dtype=np.int32)
    sockets = np.array([sp.sockets for sp in cat.specs], dtype=np.int32)
    star_counts = np.array([sp.star_counts for sp in cat.specs], dtype=np.int32).reshape(-1)
    types_mask = np.array([sp.types_mask for sp in cat.specs], dtype=np.uint64)
    gained = np.array([sp.gained_stacks for sp in cat.specs], dtype=np.uint64)
    used = np.array([sp.used_stacks for sp in cat.specs], dtype=np.uint64)
    removed = np.array([sp.removed_stacks for sp in cat.specs], dtype=np.uint64)
    cd = np.array([sp.cd for sp in cat.specs], dtype=np.float32)
    is_spec_bag = np.array(
        [1 if (sp.is_bag and (sp.bag_speed_param > 0 or sp.price >= 5 or sum(sp.star_counts) > 0 or sp.gained_stacks > 0 or sp.used_stacks > 0)) else 0 for sp in cat.specs],
        dtype=np.int32,
    )
    sp_scalars = np.ascontiguousarray(np.array(cat._sp_scalars, dtype=np.float32).reshape(-1))

    c_sh = np.ascontiguousarray(cat._c_star_hit, dtype=np.float32)
    c_sd = np.ascontiguousarray(cat._c_star_delta, dtype=np.float32)
    c_sha = np.ascontiguousarray(cat._c_star_hit_any, dtype=np.float32)
    c_ep = np.ascontiguousarray(cat._c_empty_pref, dtype=np.float32)
    c_bh = np.ascontiguousarray(cat._c_bag_hit, dtype=np.float32)
    c_bd = np.ascontiguousarray(cat._c_bag_delta, dtype=np.float32)

    occ_off = [0]
    occ_dr, occ_dc = [], []
    aff_off = [0]
    aff_dr, aff_dc = [], []
    for sp in cat.specs:
        for ri in range(4):
            for r, c in sp.occ_cells[ri]:
                occ_dr.append(r)
                occ_dc.append(c)
            occ_off.append(len(occ_dr))
            for ci in range(5):
                for r, c in sp.aff_cells[ri][ci]:
                    aff_dr.append(r)
                    aff_dc.append(c)
                aff_off.append(len(aff_dr))

    occ_off_a = np.array(occ_off, dtype=np.int32)
    occ_dr_a = np.array(occ_dr, dtype=np.int8)
    occ_dc_a = np.array(occ_dc, dtype=np.int8)
    aff_off_a = np.array(aff_off, dtype=np.int32)
    aff_dr_a = np.array(aff_dr, dtype=np.int8) if aff_dr else np.zeros(1, dtype=np.int8)
    aff_dc_a = np.array(aff_dc, dtype=np.int8) if aff_dc else np.zeros(1, dtype=np.int8)

    lib.fast_init_catalog(
        n,
        _p_i32(is_bag), _p_i32(n_cells), _p_i32(sockets), _p_i32(star_counts),
        _p_u64(types_mask), _p_u64(gained), _p_u64(used), _p_u64(removed),
        _p_f32(cd), _p_i32(is_spec_bag), _p_f32(sp_scalars),
        _p_f32(c_sh), _p_f32(c_sd), _p_f32(c_sha), _p_f32(c_ep), _p_f32(c_bh), _p_f32(c_bd),
        _p_i32(occ_off_a), _p_i8(occ_dr_a), _p_i8(occ_dc_a),
        _p_i32(aff_off_a), _p_i8(aff_dr_a), _p_i8(aff_dc_a),
    )
    _CAT_INITED_ID = id(cat)
    return lib


def ensure_placements_inited(cat, tbl) -> Optional[ctypes.CDLL]:
    global _PL_INITED_ID
    lib = ensure_catalog_inited(cat)
    if lib is None:
        return None
    if _PL_INITED_ID == id(tbl):
        return lib

    pl_off = [0]
    occ_m, aff_m, oob_a, all_s, adj4, cr, cc, rot = [], [], [], [], [], [], [], []
    for u in range(cat.n_items):
        cands = tbl.cands[u]
        for p in cands:
            occ_m.append(p.occ_mask)
            aff_m.extend(p.aff_masks)
            oob_a.extend(p.oob_star_counts)
            all_s.append(p.all_star_mask)
            adj4.append(p.adj4_mask)
            cr.append(p.center_r)
            cc.append(p.center_c)
            rot.append(p.rot_idx)
        pl_off.append(len(occ_m))

    pl_off_a = np.array(pl_off, dtype=np.int32)
    occ_m_a = np.array(occ_m, dtype=np.uint64)
    aff_m_a = np.array(aff_m, dtype=np.uint64)
    oob_aa = np.array(oob_a, dtype=np.int32)
    all_s_a = np.array(all_s, dtype=np.uint64)
    adj4_a = np.array(adj4, dtype=np.uint64)
    cr_a = np.array(cr, dtype=np.float32)
    cc_a = np.array(cc, dtype=np.float32)
    rot_a = np.array(rot, dtype=np.int32)

    lib.fast_init_placements(
        cat.n_items,
        _p_i32(pl_off_a), _p_u64(occ_m_a), _p_u64(aff_m_a), _p_i32(oob_aa),
        _p_u64(all_s_a), _p_u64(adj4_a), _p_f32(cr_a), _p_f32(cc_a), _p_i32(rot_a),
    )
    _PL_INITED_ID = id(tbl)
    return lib


# Preallocated per-process scratch buffers (zero allocation overhead per call!)
_MAX_N = 256
_MAX_E = 2048
_E_SRC_BUF = np.empty(_MAX_E, dtype=np.int32)
_E_DST_BUF = np.empty(_MAX_E, dtype=np.int32)
_E_TYP_BUF = np.empty(_MAX_E, dtype=np.int32)
_E_FEA_BUF = np.empty((_MAX_E, 16), dtype=np.float32)
_STATS_BUF = np.empty(2, dtype=np.int32)
_SHITS_BUF = np.empty(5, dtype=np.float32)
_SEMP_BUF = np.empty(5, dtype=np.float32)

_E_SRC_P = _p_i32(_E_SRC_BUF)
_E_DST_P = _p_i32(_E_DST_BUF)
_E_TYP_P = _p_i32(_E_TYP_BUF)
_E_FEA_P = _p_f32(_E_FEA_BUF)
_STATS_P = _p_i32(_STATS_BUF)
_SHITS_P = _p_f32(_SHITS_BUF)
_SEMP_P = _p_f32(_SEMP_BUF)

# Scratch buffers for fast_affinity_score (zero np.array allocation!)
_AFF_BID = np.empty(64, dtype=np.int32);  _AFF_BR = np.empty(64, dtype=np.int32)
_AFF_BC  = np.empty(64, dtype=np.int32);  _AFF_BROT = np.empty(64, dtype=np.int32)
_AFF_IID = np.empty(128, dtype=np.int32); _AFF_IR = np.empty(128, dtype=np.int32)
_AFF_IC  = np.empty(128, dtype=np.int32); _AFF_IROT = np.empty(128, dtype=np.int32)
_AFF_SID = np.empty(64, dtype=np.int32)
_AFF_GH  = np.empty(128, dtype=np.int32); _AFF_GS = np.empty(128, dtype=np.int32); _AFF_GI = np.empty(128, dtype=np.int32)

_AFF_BID_P = _p_i32(_AFF_BID); _AFF_BR_P = _p_i32(_AFF_BR); _AFF_BC_P = _p_i32(_AFF_BC); _AFF_BROT_P = _p_i32(_AFF_BROT)
_AFF_IID_P = _p_i32(_AFF_IID); _AFF_IR_P = _p_i32(_AFF_IR); _AFF_IC_P = _p_i32(_AFF_IC); _AFF_IROT_P = _p_i32(_AFF_IROT)
_AFF_SID_P = _p_i32(_AFF_SID)
_AFF_GH_P  = _p_i32(_AFF_GH);  _AFF_GS_P = _p_i32(_AFF_GS); _AFF_GI_P = _p_i32(_AFF_GI)

_MAX_K = 256
_CAND_IDX_BUF = np.empty(_MAX_K, dtype=np.int32)
_POL_CF_BUF = np.empty((_MAX_K, 48), dtype=np.float32)
_POL_OW_BUF = np.empty((_MAX_K, 63), dtype=np.float32)
_POL_SW_BUF = np.empty((_MAX_K, 63), dtype=np.float32)
_CAND_IDX_P = _p_i32(_CAND_IDX_BUF)
_POL_CF_P = _p_f32(_POL_CF_BUF)
_POL_OW_P = _p_f32(_POL_OW_BUF)
_POL_SW_P = _p_f32(_POL_SW_BUF)
_NULL_I32_P = ctypes.POINTER(ctypes.c_int32)()


def fast_compile_board_arrays(
    cat,
    n_act: int,
    item_indices: np.ndarray,
    pos_r: np.ndarray,
    pos_c: np.ndarray,
    rot_idx: np.ndarray,
    crafted: np.ndarray,
    gem_cnt: np.ndarray,
):
    lib = ensure_catalog_inited(cat)
    if lib is None:
        return None
    n_tot = len(item_indices)
    node_meta = np.empty((n_tot, 36), dtype=np.float32)
    occ_weights = np.empty((n_tot, 63), dtype=np.float32)
    spatial = np.empty((20, ROWS, COLS), dtype=np.float32)

    n_e = lib.fast_compile_board(
        n_act, n_tot,
        _p_i32(item_indices), _p_i32(pos_r), _p_i32(pos_c),
        _p_i32(rot_idx), _p_i32(crafted), _p_i32(gem_cnt),
        _p_f32(node_meta), _p_f32(occ_weights), _p_f32(spatial),
        _MAX_E,
        _E_SRC_P, _E_DST_P, _E_TYP_P, _E_FEA_P,
        _STATS_P, _SHITS_P, _SEMP_P,
    )
    if n_e < 0:
        return None
    return (
        node_meta,
        occ_weights,
        spatial,
        _E_SRC_BUF[:n_e].copy(),
        _E_DST_BUF[:n_e].copy(),
        _E_TYP_BUF[:n_e].copy(),
        _E_FEA_BUF[:n_e].copy(),
        int(_STATS_BUF[0]),
        int(_STATS_BUF[1]),
        _SHITS_BUF.copy(),
        _SEMP_BUF.copy(),
    )


def fast_step_into_buffers(
    lib,
    u_idx: int,
    bag_mask: int,
    item_mask: int,
    nb: int,
    b_ids_p,
    b_r_p,
    b_c_p,
    b_rot_p,
    ni: int,
    i_ids_p,
    i_r_p,
    i_c_p,
    i_rot_p,
    rnd: float,
    n_remaining: int,
    out_lidx: np.ndarray,
    out_sp: np.ndarray,
    out_cf: np.ndarray,
    out_ow: np.ndarray,
    out_sw: np.ndarray,
    out_ctx: np.ndarray,
    out_ig: np.ndarray,
    out_bg: np.ndarray,
    cand_local_indices: Optional[np.ndarray] = None,
) -> int:
    """Zero-allocation direct-to-batch-buffer C step tensor builder (~12 us/step!)."""
    if cand_local_indices is not None:
        c_in = np.ascontiguousarray(cand_local_indices, dtype=np.int32)
        n_c_in = len(c_in)
        c_in_p = _p_i32(c_in)
    else:
        n_c_in = -1
        c_in_p = _NULL_I32_P

    return int(lib.fast_build_step_tensors(
        int(u_idx),
        ctypes.c_uint64(int(bag_mask)),
        ctypes.c_uint64(int(item_mask)),
        nb, b_ids_p, b_r_p, b_c_p, b_rot_p,
        ni, i_ids_p, i_r_p, i_c_p, i_rot_p,
        n_c_in, c_in_p,
        ctypes.c_float(float(rnd)), int(n_remaining),
        _p_i32(out_lidx),
        _p_f32(out_sp),
        _p_f32(out_cf),
        _p_f32(out_ow),
        _p_f32(out_sw),
        _p_f32(out_ctx),
        _p_i32(out_ig),
        _p_i32(out_bg),
    ))


def fast_build_step_tensors_c(
    cat,
    tbl,
    u_idx: int,
    bag_mask: int,
    item_mask: int,
    placed_bags: Sequence[dict],
    placed_items: Sequence[dict],
    *,
    cand_local_indices: Optional[np.ndarray] = None,
    rnd: float = 16.0,
    n_remaining: int = 10,
    return_v4_extras: bool = False,
):
    """Convenient wrapper using preallocated scratch buffers for single-step calls."""
    lib = ensure_placements_inited(cat, tbl)
    if lib is None:
        return None
    k2i = cat.key_to_idx
    nb = 0
    for b in placed_bags:
        _AFF_BID[nb] = k2i[b["id"]]
        at = b["at"]
        _AFF_BR[nb] = at[0]
        _AFF_BC[nb] = at[1]
        _AFF_BROT[nb] = (b["r"] // 90) % 4
        nb += 1
    ni = 0
    for it in placed_items:
        _AFF_IID[ni] = k2i[it["id"]]
        at = it["at"]
        _AFF_IR[ni] = at[0]
        _AFF_IC[ni] = at[1]
        _AFF_IROT[ni] = (it["r"] // 90) % 4
        ni += 1

    spatial = np.empty((18, ROWS, COLS), dtype=np.float32)
    ctx = np.empty(4, dtype=np.float32)
    ig = np.empty(63, dtype=np.int32)
    bg = np.empty(63, dtype=np.int32)
    k = fast_step_into_buffers(
        lib, u_idx, bag_mask, item_mask,
        nb, _AFF_BID_P, _AFF_BR_P, _AFF_BC_P, _AFF_BROT_P,
        ni, _AFF_IID_P, _AFF_IR_P, _AFF_IC_P, _AFF_IROT_P,
        rnd, n_remaining,
        _CAND_IDX_BUF, spatial, _POL_CF_BUF, _POL_OW_BUF, _POL_SW_BUF, ctx, ig, bg,
        cand_local_indices=cand_local_indices,
    )
    if k <= 0:
        return None
    cf = _POL_CF_BUF[:k].copy()
    ow = _POL_OW_BUF[:k].copy()
    sw = _POL_SW_BUF[:k].copy()
    lidx = _CAND_IDX_BUF[:k].copy()
    if return_v4_extras:
        return lidx, spatial, cf, ow, sw, ctx, ig, bg
    return lidx, spatial, cf, ow, sw, ctx


def fast_affinity_score_c(
    cat,
    board: dict,
    w_active_p,
    w_storage_p,
    a_bag_p,
    a_star_p,
    a_gem_p,
    w_empty_p,
    w_oob_p,
) -> Optional[float]:
    """Zero-allocation C affinity scorer (~15 us/board)."""
    lib = ensure_catalog_inited(cat)
    if lib is None:
        return None
    k2i = cat.key_to_idx
    specs = cat.specs

    nb = ni = ng = 0
    for e in board.get("items") or ():
        if e.get("storage") or "at" not in e:
            continue
        idx = k2i[e["id"]]
        at = e["at"]
        r0, c0 = at[0], at[1]
        ri = ((e.get("r", 0) or 0) // 90) % 4
        if specs[idx].is_bag:
            _AFF_BID[nb] = idx; _AFF_BR[nb] = r0; _AFF_BC[nb] = c0; _AFF_BROT[nb] = ri
            nb += 1
        else:
            _AFF_IID[ni] = idx; _AFF_IR[ni] = r0; _AFF_IC[ni] = c0; _AFF_IROT[ni] = ri
            ni += 1
        gems = e.get("gems")
        if gems:
            for si, g in enumerate(gems[:4]):
                if g is None:
                    continue
                gk = g if isinstance(g, str) else (g.get("id") or g.get("key") or "")
                gi = k2i.get(gk)
                if gi is not None:
                    _AFF_GH[ng] = idx; _AFF_GS[ng] = si; _AFF_GI[ng] = gi
                    ng += 1

    ns = 0
    for e in board.get("storage") or ():
        gi = k2i.get(e["id"])
        if gi is not None:
            _AFF_SID[ns] = gi
            ns += 1

    return float(lib.fast_affinity_score(
        nb, _AFF_BID_P, _AFF_BR_P, _AFF_BC_P, _AFF_BROT_P,
        ni, _AFF_IID_P, _AFF_IR_P, _AFF_IC_P, _AFF_IROT_P,
        ns, _AFF_SID_P,
        ng, _AFF_GH_P, _AFF_GS_P, _AFF_GI_P,
        w_active_p, w_storage_p, a_bag_p, a_star_p, a_gem_p, w_empty_p, w_oob_p,
    ))
