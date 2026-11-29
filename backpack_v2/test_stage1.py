"""Stage-1 production mode, generic mechanism and passive diagnostics regressions."""
import unittest
import json
import ast
from pathlib import Path
from unittest.mock import patch

from backpack_v2.late_oracle import _board
from backpack_v2.solver import SolverContext, solve_state
from native_sim.sim import get_simulator
from backpack_v2.combat_diagnostics import load_profiles
from backpack_v2.resource_profiles import socket_profile,resource_offers,ROOT,number


class DefaultSimulationTests(unittest.TestCase):
    def test_same_frame_invulnerability_extends_latest_timer(self):
        from simulator.gd_core_engine import kernel
        k=kernel()
        for live,expected in ((True,4.5),(False,2.5)):
            ctx=k["CoreContext"](171,k["CoreHooks"]())
            ctx.deferred_flush_enabled=live
            char=k["CoreCharacter"](ctx,0)
            ctx.player=char
            char.makeInvulnerable(2.0,None)
            char.makeInvulnerable(2.5,None)
            self.assertEqual(char._invul_eng,expected)

    def test_default_api_and_explicit_legacy_are_distinct(self):
        sim=get_simulator()
        self.assertEqual(sim.make_options().live_deferred,1)
        self.assertEqual(sim.make_options(live_deferred=False).live_deferred,0)

    def test_solver_default_is_game_mode_for_every_search_method(self):
        board=_board([("Wooden Sword",0,0)])
        for method in (None,"v3","geometry"):
            with self.subTest(method=method), patch("backpack_v2.solver.solve_board_lns",return_value={"board":board}) as call:
                result=solve_state(board,[board],ctx=SolverContext(),method=method)
                self.assertTrue(call.call_args.kwargs["live_deferred"])
                self.assertTrue(call.call_args.kwargs["guarded"])
                self.assertEqual(result["simulation_mode"],"live-1.1.9b")

    def test_explicit_historical_mode_is_not_silently_overridden(self):
        board=_board([("Wooden Sword",0,0)])
        with patch("backpack_v2.solver.solve_board_lns",return_value={"board":board}) as call:
            result=solve_state(board,[board],ctx=SolverContext(),live_deferred=False)
            self.assertFalse(call.call_args.kwargs["live_deferred"])
            self.assertFalse(call.call_args.kwargs["guarded"])
            self.assertEqual(result["simulation_mode"],"legacy-no-deferred")


class ResourceProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.table=load_profiles()

    def test_full_catalog_and_original_evidence(self):
        self.assertEqual(self.table["summary"]["parsed"],len(self.table["items"]))
        self.assertTrue(all(p["source_sha256"] for p in self.table["items"].values()))

    def test_godot_integer_division_and_rounding(self):
        self.assertEqual(number(ast.parse("round(2.5)",mode="eval").body,{},{}),3)
        self.assertEqual(number(ast.parse("_div(int(-5),int(2))",mode="eval").body,{},{}),-2)

    def test_simultaneous_resource_gate_and_survival_reserve(self):
        groups=self.table["items"]["Djinn Lamp"]["consume_groups"]
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]["requirements"],dict(armor=7,spikes=7,mana=7,luck=7,health=28))

    def test_slot_modes_and_generic_host_power_composition(self):
        weapon=socket_profile(self.table,"Corrupted Crystal","Wooden Sword")
        armor=socket_profile(self.table,"Corrupted Crystal","Leather Armor")
        other=socket_profile(self.table,"Corrupted Crystal","King Goobert")
        self.assertFalse(any(e["effect"]["resource"]=="armor" for e in weapon["effects"]))
        self.assertTrue(any(e["effect"]["resource"]=="damage_factor" for e in weapon["effects"]))
        a=next(e for e in armor["effects"] if e["effect"]["resource"]=="armor")
        b=next(e for e in other["effects"] if e["effect"]["resource"]=="armor")
        self.assertEqual(a["effective_base_coefficient"],6)
        self.assertEqual(b["effective_base_coefficient"],9)
        self.assertIsNone(b["effective_base_value"])
        self.assertIn("activations",b["effect"]["amount"]["dynamic_factors"])

    def test_base_api_defaults_and_opponent_resource_spend(self):
        effects=self.table["items"]["Banana"]["effects"]
        self.assertTrue(any(e["resource"]=="stamina" and e["amount"]["base_value"]==1 for e in effects))
        groups=self.table["items"]["War Scythe"]["consume_groups"]
        self.assertTrue(any(g["target"]=="opponent" and g["requirements"].get("poison")==5 for g in groups))

    def test_counterfactual_inventory_query_uses_slot_mechanisms(self):
        offers=resource_offers(self.table,"armor",["Corrupted Crystal","King Goobert","Wooden Sword","Leather Armor"])
        hosts={o["host"] for o in offers if o["kind"]=="socket"}
        self.assertEqual(hosts,{"King Goobert","Leather Armor"})
        self.assertTrue(self.table["items"]["Holy Spear"]["empty_star_formulas"])
        self.assertTrue(self.table["items"]["Holy Spear"]["spatial_contract"]["affects_empty"][0])


class PassiveDiagnosticTests(unittest.TestCase):
    def test_stack_metric_layout_and_real_armor_production(self):
        from simulator.gd_core_engine import kernel
        core=kernel()["_R"].C("res://gd_core/CoreItem.gd")
        self.assertEqual(core.getNumNonStackItemMetrics(),14)
        self.assertEqual(core.getNumItemMetrics(),80)
        a=_board([("Wooden Sword",0,0),("Garlic",1,1)])
        _,log=get_simulator().run_diagnostic(a,a,seed=113,below_master=True)
        self.assertGreater(log["items"][-1]["produced"].get("armor",0),0)

    def test_no_rng_or_result_changes_and_actual_stamina_costs(self):
        sim=get_simulator()
        a=_board([("Wooden Sword",0,0),("Wooden Sword",0,1),("Wooden Sword",0,2)])
        b=_board([("Leather Armor",0,3)])
        options=dict(seed=141,below_master=True,record_per_item=True)
        before=sim.run_one(a,b,**options)
        during,log=sim.run_diagnostic(a,b,horizon_s=15,**options)
        after=sim.run_one(a,b,**options)
        self.assertEqual(bytes(before),bytes(during))
        self.assertEqual(bytes(before),bytes(after))
        self.assertEqual(log["observed_s"],15)
        self.assertGreater(sum(i["consumed"].get("stamina",0) for i in log["items"]),0)
        self.assertGreater(sum(i["stamina_failure_ticks"] for i in log["items"]),0)
        self.assertGreater(sum(i["damage"] for i in log["items"]),0)

    def test_shortage_estimate_is_separate_from_measured_events(self):
        sim=get_simulator()
        a=_board([("Wooden Sword",0,0)])
        normal=sim.run_one(a,a)
        result,log=sim.run_diagnostic(a,a,horizon_s=3,groups=[dict(item_index=12,target="self",requirements={"mana":7})])
        self.assertEqual(bytes(normal),bytes(result))
        self.assertAlmostEqual(log["cost_groups"][0]["shortage_seconds"]["mana"],3)
        self.assertIn("not an observed failed branch",log["cost_groups"][0]["inference"])


if __name__=="__main__":
    unittest.main()
