"""Free Holy Spear stars while preserving active items and nearby support."""
from collections import defaultdict
import time

from ortools.sat.python import cp_model

from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast, item_aff_masks, item_occ_mask
from backpack_v2.core_repair import cells, contact_features
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.semantics import get_catalog


def spear_slots(board, index, cat=None):
    cat = cat or get_catalog()
    empty, primary, *_ = contact_features(board, index, cat)
    return empty + primary


def observed_links(graph):
    return [(int(src), int(dst), int(kind)) for src, dst, kind, features in
            zip(graph.edge_src, graph.edge_dst, graph.edge_type, graph.edge_feat, strict=True) if features[8]]


def solve_patch(board, specs, masks, anchor, target, region, coverage, links, rng, *, cap):
    """Assign all affected active items to legal squares. Storage is fixed."""
    cat = get_catalog()
    table = get_placement_table()
    regular = [i for i, sp in enumerate(specs) if not sp.is_bag and i != anchor]
    blockers = [i for i in regular if masks[i] & target.occ_mask]
    if len(blockers) > 6:
        return None
    affected = [i for i in regular if i not in blockers and masks[i] & region]
    affected.sort(key=lambda i: ((masks[i]&region).bit_count(), rng.random()), reverse=True)
    movable = blockers + affected[:8-len(blockers)]
    # On a nearly full board, a filler outside the star neighborhood provides a swap destination.
    external = sorted((i for i in regular if i not in movable),
                      key=lambda i: specs[i].recipient_weight + rng.uniform(0.,.8))
    movable.extend(external[:max(0, 8-len(movable))])
    fixed = set(regular)-set(movable)
    free = coverage & ~target.occ_mask
    for i in fixed:
        free &= ~masks[i]
    model = cp_model.CpModel()
    occupancy = defaultdict(list)
    options = {}
    objective = []
    items = board["items"]
    stars = target.aff_masks[0]&coverage
    for i in movable:
        spec = specs[i]
        current = items[i]
        qualifies = cat.star_compatible(specs[anchor].idx, spec.idx, 0, bool(current.get("crafted") or current.get("effects")))
        best = []
        for p in table.get(spec.idx):
            if p.occ_mask & ~free:
                continue
            occupied_stars = (p.occ_mask&stars).bit_count()
            score = 44*(int(qualifies and occupied_stars>0)-occupied_stars)
            score += 15*(p.occ_mask==masks[i])
            score += 5*(p.rot_deg==current.get("r",0))
            best.append((score+rng.randrange(4),p))
        best.sort(key=lambda pair: pair[0],reverse=True)
        candidates = [(v,p) for rank,(v,p) in enumerate(best) if rank<24 or p.occ_mask==masks[i]]
        if not candidates:
            return None
        options[i] = [(model.new_bool_var(""),p) for _,p in candidates]
        for (value,_),(var,p) in zip(candidates,options[i],strict=True):
            objective.append(value*var)
            for bit in cells(p.occ_mask):
                occupancy[bit].append(var)
        model.add_exactly_one([var for var,_ in options[i]])
    for terms in occupancy.values():
        model.add_at_most_one(terms)
    # Pay a cost when an existing effective relation would be lost. Relations to the
    # same two fixed items are implicit. The spear's own star is scored separately.
    for src,dst,kind in links:
        if src==anchor or (src not in options and dst not in options and dst!=anchor):
            continue
        weight = 24 if dst==anchor else 12
        if kind==4:
            if specs[src].key!="Fanny Pack" or dst not in options:
                continue
            objective.extend(weight*var for var,p in options[dst] if p.occ_mask & masks[src])
            continue
        source = options.get(src)
        target_options = options.get(dst)
        if source is None:
            aff = item_aff_masks(specs[src],*items[src]["at"],items[src].get("r",0))[kind]
            objective.extend(weight*var for var,p in (target_options or ()) if p.occ_mask & aff)
        elif target_options is None:
            target_mask = target.occ_mask if dst==anchor else masks[dst]
            objective.extend(weight*var for var,p in source if p.aff_masks[kind] & target_mask)
        else:
            for source_var,p in source:
                target_vars = [var for var,q in target_options if p.aff_masks[kind] & q.occ_mask]
                if target_vars:
                    both = model.new_bool_var("")
                    model.add(both<=source_var)
                    model.add(both<=sum(target_vars))
                    objective.append(weight*both)
    model.maximize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cap
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = rng.randrange(1<<29)
    if solver.solve(model) not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        return None
    filled = list(items)
    filled[anchor] = {**items[anchor], "at":[target.r,target.c], "r":target.rot_deg}
    for i, choices in options.items():
        chosen = next(p for var,p in choices if solver.value(var))
        filled[i] = {**items[i], "at":[chosen.r,chosen.c], "r":chosen.rot_deg}
    result = {**board, "items":filled}
    if not is_valid_layout_fast(filled, result.get("storage",[]), cat):
        raise RuntimeError("spear patch yielded an invalid layout")
    check_gem_inventory(result, board)
    return result


def spear_candidates(board, rng, *, limit=5, deadline=None):
    cat = get_catalog()
    spec = cat.spec_of("Holy Spear")
    table = get_placement_table()
    items = board["items"]
    specs = [cat.spec_of(e["id"]) for e in items]
    anchors = [i for i, sp in enumerate(specs) if sp.idx==spec.idx]
    if not anchors:
        return
    masks = [item_occ_mask(s,*e["at"],e.get("r",0)) for s,e in zip(specs,items,strict=True)]
    coverage = sum(mask for s,mask in zip(specs,masks,strict=True) if s.is_bag)
    fanny = [mask for s,mask in zip(specs,masks,strict=True) if s.key=="Fanny Pack"]
    graph = cat.compile_board(board)
    links = observed_links(graph)
    seen = {battle_key(board,cat)}
    offered = 0
    for i in anchors[:2]:
        old = items[i]
        old_stars = item_aff_masks(spec,*old["at"],old.get("r",0))[0]
        effects = contact_features(board,i,cat)
        old_slots = effects[0]+effects[1]
        old_fanny = effects[-1]
        priorities = []
        current = None
        for p in table.get(spec.idx):
            if p.occ_mask & ~coverage:
                continue
            if (p.r,p.c,p.rot_deg)==(*old["at"],old.get("r",0)):
                current = p
                continue
            star_bound = (p.aff_masks[0]&coverage).bit_count()
            overlap = sum(bool(p.occ_mask & bm) for bm in fanny)
            blocked = sum(bool(p.occ_mask & m) for j,m in enumerate(masks) if j!=i and not specs[j].is_bag)
            merit = star_bound + 1.6*overlap - .9*blocked + rng.uniform(0,.35)
            if star_bound>=old_slots and overlap>=max(0,old_fanny-1):
                priorities.append((merit,p))
        top = [p for _,p in sorted(priorities,key=lambda pair:pair[0],reverse=True)[:4]]
        poses = ([current] if current else []) + top
        for target in poses:
            if deadline is not None and time.monotonic()+.4 >= deadline:
                return
            region = old_stars | target.aff_masks[0] | masks[i] | target.occ_mask
            candidate = solve_patch(board,specs,masks,i,target,region,coverage,links,rng,cap=.22)
            if candidate is None or spear_slots(candidate,i,cat)<=old_slots:
                continue
            key = battle_key(candidate,cat)
            if key in seen:
                continue
            seen.add(key)
            offered += 1
            yield {**candidate,"_origin":"holy_spear_patch"}
            if offered>=limit:
                return
