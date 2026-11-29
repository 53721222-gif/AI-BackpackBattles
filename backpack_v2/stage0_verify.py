"""Check persisted stage-0 inventory, legality, provenance, and candidate lifecycle."""
from collections import Counter

from backpack_ai.board import validate_layout
from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json
from backpack_v2.gems import check_gem_inventory, battle_key
from backpack_v2.semantics import get_catalog
from backpack_v2.stage0_benchmark import OUT, ROOT, check_rules
from backpack_v2.stage0_diagnose import read
from engine.data import load_items


def verify(output=OUT):
    exam=read(output/"exam.json")
    assert len(exam["cases"])==10 and not exam["formal_test_read"]
    cases={c["id"]:c for c in exam["cases"]}
    db,cat=load_items(),get_catalog()
    for c in cases.values():
        assert c["witness_board"] and check_rules(c["witness_board"],c["rules"])["passed"]
        assert "test" not in c["source"]
        for b in (c["reference"],c["witness_board"]):
            check_gem_inventory(b,c["input"])
            assert validate_layout(b["items"],db).valid
            assert not any(cat.spec_of(e["id"]).mandatory_static for e in b.get("storage",[]))
    config=read(output/"manifest.json")
    for path,checksum in config["sources"].items():
        assert file_digest(ROOT/path)==checksum, "changed source "+path
    for path,checksum in config["models"].items():
        assert file_digest(ROOT/path)==checksum, "changed model "+path
    assert file_digest(config["simulator"])==config["simulator_sha256"]
    counts=Counter()
    states=Counter()
    proposals=0
    for arm,expected in (("default",30),("default-auto",12),("joint-diagnostic",3)):
        paths=sorted((output/arm).glob("*/*/search.json"))
        assert len(paths)==expected,(arm,len(paths),expected)
        for path in paths:
            search=read(path)
            assert (path.parent/"report.json").exists()
            source=cases[path.parent.parent.name]["input"]
            audit=search["audit"]
            assert [r["id"] for r in audit["candidates"]]==list(range(len(audit["candidates"])))
            for row in audit["candidates"]:
                assert row["origin"] != "reference_start", "Exam answer entered search"
                board=row["board"]
                assert all(board.get(k)==source.get(k) for k in ("character","round","game_version"))
                check_gem_inventory(board,source)
                assert validate_layout(board["items"],db).valid,(path,row["id"])
                assert not any(cat.spec_of(e["id"]).mandatory_static for e in board.get("storage",[])),(path,row["id"])
                if row["eval_count"]:
                    assert len(row["outcomes"])==row["eval_count"]
                    assert abs(sum(row["outcomes"])/row["eval_count"]-row["win_rate"])<1e-10
                states[row["status"]]+=1
                proposals+=1
            winner=audit["candidates"][audit["winner_id"]]
            assert winner["status"]=="returned"
            assert battle_key(winner["board"],cat)==battle_key(search["result"]["board"],cat)
            counts[arm]+=1
    result=dict(passed=True, searches=dict(counts), complete_proposals_checked=proposals,
                statuses=dict(states), assertions="All proposals legal; full instances, gems and snapshot context conserved; "
                "no mandatory item stored; outcomes and returned identity consistent; sources, models and native library unchanged.")
    atomic_json(output/"integrity.json",result)
    print(result)


if __name__=="__main__":
    verify()
