"""Verified alternate starting inventories; all item behavior stays original."""
import re
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.shop_catalog import ROOT
from backpack_v2.shop_env import UnsupportedShopMechanic

SUPPORTED_LOADOUTS = (0, 1)


def source_layout(character, loadout):
    """Read the original resource, including the unaccepted third option."""
    if loadout not in (0, 1, 2):
        raise ValueError('Unknown original loadout index')
    text = (ROOT / 'oracle/CharacterClasses' / character / (character + '.tres')).read_text()
    field = 'startingItems' + (str(loadout + 1) if loadout else '')
    ids = re.search(r'^' + field + r' = \[([^\n]*)\]', text, re.M)
    if ids is None:
        raise UnsupportedShopMechanic('Missing original initial inventory')
    resources = {}
    for block in re.split(r'(?=\[sub_resource)', text):
        number = re.match(r'\[sub_resource[^\]]*id=(\d+)\]', block)
        key = re.search(r'itemName = "([^"]+)"', block)
        at = re.search(r'topLeftCell = Vector2\(\s*(-?\d+),\s*(-?\d+)\s*\)', block)
        facing = re.search(r'faceDirection = (\d+)', block)
        if number and key and at:
            resources[int(number.group(1))] = dict(id=key.group(1), at=[int(at.group(2)), int(at.group(1))],
                                                 r=90 * int(facing.group(1)) if facing else 0, gems=[])
    return [resources[int(n)] for n in re.findall(r'SubResource\(\s*(\d+)\s*\)', ids.group(1))]


class MultiLoadoutShopEnv(LiveShopEnv):
    """Only readiness scope changes; reset, shop scripts and settlement are inherited."""
    def __init__(self, character='Reaper', *, seed=0, loadout=0, clear_bonus=0.):
        if loadout not in SUPPORTED_LOADOUTS:
            raise UnsupportedShopMechanic('Initial expansion is not fidelity-verified; no approximate fallback')
        super().__init__(character, seed=seed, loadout=loadout, clear_bonus=clear_bonus)
        actual = [{k: e[k] for k in ('id', 'at', 'r', 'gems')} for e in self.items]
        if actual != source_layout(character, loadout):
            raise AssertionError('Initial inventory differs from original resource')

    def require_purchase_evaluation_ready(self):
        if self.character != 'Reaper' or self.loadout not in SUPPORTED_LOADOUTS or self.coverage_gaps:
            raise UnsupportedShopMechanic('Outside verified class/initialization/default-arena scope')
        return True

    def observe(self):
        obs = super().observe()
        ready = self.character == 'Reaper' and self.loadout in SUPPORTED_LOADOUTS and not self.coverage_gaps
        obs.update(purchase_evaluation_ready=ready,
                   shop_fidelity_gaps=[] if ready else ['outside_verified_class_initialization_scope'],
                   shop_fidelity_scope='Original Reaper starting inventories 0/1, default arena; independent deterministic shop RNG')
        return obs
