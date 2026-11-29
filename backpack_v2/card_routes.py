"""Search connected domino routes within the current bag for single-deck inventories."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from backpack_ai.provenance import digest
from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast, pack_remaining_items, strip_for_entry
from backpack_v2.gems import check_gem_inventory
from backpack_v2.semantics import get_catalog


@dataclass(frozen=True)
class Route:
    positions: tuple
    occupied: int
    blockers: int
    cost: float
    continuation: int


@lru_cache(maxsize=32)
def corridor(bag_mask):
    deck = get_catalog().spec_of("Deck of Cards")
    legal = [p for p in get_placement_table().get(deck.idx) if p.occ_mask & ~bag_mask == 0]
    containing = defaultdict(list)
    for p in legal:
        first = p.occ_mask & -p.occ_mask
        containing[first].append(p)
        containing[p.occ_mask ^ first].append(p)
    return legal, containing


def find_routes(bag_mask, blocker_costs, count, rng, *, limit=5):
    """A bounded beam over routes with different endpoints and sets of blocked cells."""
    legal, containing = corridor(bag_mask)
    overlap = {}
    jitter = {}
    for p in legal:
        flags = sum(1 << i for i, (mask, _) in enumerate(blocker_costs) if p.occ_mask & mask)
        overlap[p] = flags
        jitter[p] = rng.uniform(0, .2)
    cost_cache = {0: 0.}

    def cost(flags):
        if flags not in cost_cache:
            first = flags & -flags
            cost_cache[flags] = blocker_costs[first.bit_length()-1][1] + cost(flags ^ first)
        return cost_cache[flags]

    def extend(route, place):
        blocked = route.blockers | overlap[place]
        total = route.occupied | place.occ_mask
        continuation = place.aff_masks[0] & ~total & bag_mask
        return Route(route.positions+(place,), total, blocked, cost(blocked), continuation)

    empty = Route((), 0, 0, 0., 0)
    front = [extend(empty, place) for place in legal]
    for step in range(count):
        expanded = {}
        for route in front:
            for p in containing[route.continuation]:
                if p.occ_mask & route.occupied:
                    continue
                child = extend(route, p)
                if not child.continuation and step + 1 < count:
                    continue
                expanded.setdefault((child.occupied, child.continuation), child)
        if not expanded:
            break
        ranked = sorted(expanded.values(), key=lambda r: r.cost + jitter[r.positions[-1]])
        # Keep diversity in the route exits; purely low-cost beams favor dead ends.
        by_exit = defaultdict(int)
        front = []
        for route in ranked:
            if by_exit[route.continuation] < 5 or step == count-1:
                by_exit[route.continuation] += 1
                front.append(route)
                if len(front) >= 112:
                    break
    return sorted(front, key=lambda r: (-len(r.positions), r.cost))[:limit]


def ordered_cards(cards, rng, mode):
    ordered = list(cards)
    if mode == "shuffle":
        rng.shuffle(ordered)
        return ordered
    # The Fool speeds up subsequent reveals and empowers the owner when first.
    # Darkest Lotus scales with how many cards precede it.
    priority = {"The Fool": -6, "The Lovers": -3, "Darkest Lotus": 6}
    return sorted(ordered, key=lambda e: priority.get(e["id"], 0)+rng.uniform(-2.5,2.5))


def card_candidates(board, rng, *, limit=8):
    from backpack_v2.lns import _split_board
    cat = get_catalog()
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    decks, cards, other_storage = [], [], []
    other_items = []
    for active, entries in ((True,items),(False,storage)):
        for e in entries:
            sp = cat.spec_of(e["id"])
            if sp.is_deck:
                decks.append(e)
            elif sp.is_card:
                cards.append(e)
            elif active:
                other_items.append(e)
            else:
                other_storage.append(e)
    if len(decks) != 1 or not cards:
        return
    effects = cat.compile_board(board)
    support = {(e["id"],tuple(e["at"])): float(effects.node_struct[i,7]+effects.node_struct[i,8])
               for i,e in enumerate(board["items"])}
    from backpack_v2.board_ops import item_occ_mask
    costs = []
    for e in other_items:
        sp = cat.spec_of(e["id"])
        mask = item_occ_mask(sp,*e["at"],e.get("r",0))
        cost = 1. + .8*sp.recipient_weight + min(4.,.2*sp.dps) + 1.2*support.get((e["id"],tuple(e["at"])),0.)
        costs.append((mask, cost))
    routes = find_routes(bag_mask, costs, len(cards), rng)
    seen = set()
    for i, route in enumerate(routes):
        chain_length = len(route.positions)-1
        if not chain_length:
            continue
        kept, evicted = [], list(other_storage)
        kept_mask = route.occupied
        for j, e in enumerate(other_items):
            if route.blockers & (1 << j):
                evicted.append(strip_for_entry(e, keep_placement=False))
            else:
                kept_mask |= costs[j][0]
                kept.append(e)
        # Repack blockers once, then compare orderings on exactly the same geometry.
        before = ordered_cards(cards, rng, "priority")
        positions = [{"at":[p.r,p.c],"r":p.rot_deg} for p in route.positions]
        chain = [{**e,**position} for e,position in zip([*decks,*before],positions)]
        filled, remaining, _ = pack_remaining_items(bags,bag_mask,[*kept,*chain],kept_mask,evicted,rng,
                                                    noise=.2,build_card_chain=False)
        if filled[:len(kept)+len(chain)] != [*kept,*chain]:
            raise RuntimeError("filler changed a locked card route")
        for mode in ("priority","shuffle"):
            order = before if mode=="priority" else ordered_cards(cards,rng,mode)
            equipped = [{**e,**position} for e,position in zip([*decks,*order],positions)]
            items = bags + filled[:len(kept)] + equipped + filled[len(kept)+len(chain):]
            stash = remaining + [strip_for_entry(e,keep_placement=False) for e in order[chain_length:]]
            candidate = {**board,"items":items,"storage":stash}
            if not is_valid_layout_fast(items,stash,cat):
                continue
            check_gem_inventory(candidate, board)
            key = digest([items, stash])
            if key not in seen:
                seen.add(key)
                yield candidate, chain_length, mode, i
                if len(seen)>=limit:
                    return
