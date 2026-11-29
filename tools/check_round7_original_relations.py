"""Execute original relationship functions and compiled counterparts in Godot.

Descriptor facts are supplied by the checked runtime table. The card-state
matrix is synthetic and explicit; no claim is made about full scene coverage.
"""
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,fingerprints
from backpack_ai.static_rules import predicate
from simulator.gd_core_engine import runtime_data,kernel,GDCoreEngine
from engine.data import load_items,load_characters
from backpack_ai.board import to_engine_lineup


def function(text,name):
    return re.search(r'(?ms)^func '+name+r'\(.*?(?=^func |\Z)',text).group(0).rstrip()


def main():
    root=Path(__file__).resolve().parents[1];work=root/'work/round7-relations';work.mkdir(parents=True,exist_ok=True)
    db=load_items();rt=runtime_data();k=kernel();empty=to_engine_lineup({'items':[]},character='Engineer',round_no=7)
    with contextlib.redirect_stdout(io.StringIO()):engine=GDCoreEngine(empty,empty,db,load_characters(),seed=1)
    for n in db:engine._descriptor(engine.ctx,n)
    items={}
    with contextlib.redirect_stdout(io.StringIO()):
        for n in db:items[n]=engine._place(engine.ctx,engine._p,n,0,0,0,int(k['CoreConst'].Owner.PlayerInventory))
    specs=[('potion','Potion.gd','canAffect','Health Potion'),
           ('stone','BagofStones.gd','canAffect','Bag of Stones'),
           ('splitter','Exclusive/ChargeSplitter.gd','canAffect_lightning','Charge Splitter'),
           ('cog','Exclusive/CogBadge.gd','canAffect_lightning','Cog Badge'),
           ('crafted','Exclusive/Anvil.gd','canAffect','Anvil'),
           ('chess','Exclusive/Chess/ChessPiece.gd','canAffect','White Pawn'),
           ('card','Card.gd','canAffect','Ace of Spades'),
           ('empty','Spear.gd','affectsEmpty','Spear')]
    originals=[];compiled=[];cases=[];expected=[];ai_expected=[]
    for label,path,method,name in specs:
        original=function((root/'oracle/Items'/path).read_text(),method)
        translated=function((root/'gd_core_items'/path).read_text(),method)
        for text,collection in [(original,originals),(translated,compiled)]:
            text=text.replace('func '+method+'(','func '+label+'(').replace('CoreConst.Type.','Type.')
            text=text.replace('CoreConst.Tag.','Tag.')
            collection.append(text)
        source=items[name]
        targets=['Ace of Spades','Health Potion','Wooden Sword'] if label=='card' else list(items)
        for target in targets:
            item=items[target]
            if label=='card':
                # Source and target may share a type, never an instance. Setting
                # target.deck on the source would invalidate the state matrix.
                with contextlib.redirect_stdout(io.StringIO()):
                    item=engine._place(engine.ctx,engine._p,target,0,0,0,int(k['CoreConst'].Owner.PlayerInventory))
            facts={'types':list(item.descriptor.types),'stone':bool(item.hasTag(k['CoreConst'].Tag.Stone)),
                'cooldown':bool(item.hasCooldown()),'buffs':bool(item.gainsBuffs()),
                'reacts':bool(item.reactsToCharges()),'crafted':bool(item.isCrafted()),
                'pieceColor':int(getattr(item,'pieceColor',0))}
            states=[{'placed':p,'deck':d,'target_deck':td,'chain':c,'target_chain':tc}
                for p in (False,True) for d in (False,True) for td in (False,True)
                for c in (-1,0,2) for tc in (-1,1,3)] if label=='card' else [{}]
            if label=='crafted':states=[{'crafted':False},{'crafted':True}]
            for state in states:
                f={**facts,**({'crafted':state['crafted']} if 'crafted' in state else {})}
                row={'query':label,'target':target,'facts':f,'state':state}
                cases.append(row)
                if label=='card':
                    source.placed=state['placed'];source.deck=state['deck'];source.chainPosition=state['chain']
                    item.deck=state['target_deck'];item.chainPosition=state['target_chain']
                if label=='crafted':item.crafted_instance=int(state['crafted'])
                if label=='empty':value=bool(source.affectsEmpty(0))
                else:value=bool(getattr(source,method)(item))
                expected.append(value)
                color=3 if label in ('splitter','cog') else 0
                ai_expected.append(predicate(db,name,target,color,target_entry={'crafted':f['crafted']},runtime=rt))
            if label=='crafted':item.crafted_instance=-1
    types={n:int(getattr(k['CoreConst'].Type,n)) for n in ('Potion','Card','ChessPiece')}
    (work/'cases.json').write_text(json.dumps(cases))
    (work/'project.godot').write_text('[application]\nconfig/name="Original relationship probe"\n')
    shared='''extends SceneTree
const Type = TYPES
const Tag = {"Stone":1}
var placed=false
var deck=false
var chainPosition=-1
var pieceColor=1
class Target:
    extends Reference
    var facts={}
    var deck=false
    var chainPosition=-1
    var pieceColor=0
    func hasType(t): return int(t) in facts.types
    func hasTag(t): return facts.stone
    func hasCooldown(): return facts.cooldown
    func gainsBuffs(): return facts.buffs
    func reactsToCharges(): return facts.reacts
    func isCrafted(): return facts.crafted
func _init():
    var f=File.new()
    f.open("res://cases.json",File.READ)
    var cases=parse_json(f.get_as_text())
    f.close()
    var rows=[]
    for row in cases:
        var item=Target.new()
        item.facts=row.facts
        item.pieceColor=int(row.facts.pieceColor)
        placed=row.state.get("placed",false)
        deck=row.state.get("deck",false)
        chainPosition=int(row.state.get("chain",-1))
        item.deck=row.state.get("target_deck",false)
        item.chainPosition=int(row.state.get("target_chain",-1))
        rows.append(bool(call(row.query,0 if row.query=="empty" else item)))
    f.open("res://RESULT",File.WRITE)
    f.store_string(to_json(rows))
    f.close()
    quit()
'''.replace('TYPES',json.dumps(types))
    outputs=[]
    for leg,functions in [('original',originals),('compiled',compiled)]:
        script=shared.replace('RESULT',leg+'.json')+'\n'+'\n'.join(functions)+'\n'
        (work/'Probe.gd').write_text(script)
        run=subprocess.run([str(root/'work/godot36/Godot.app/Contents/MacOS/Godot'),'--no-window','--path',str(work),'-s','Probe.gd'],capture_output=True,text=True,timeout=60)
        (work/(leg+'.log')).write_text(run.stdout+run.stderr)
        if run.returncode or not (work/(leg+'.json')).exists():raise RuntimeError(leg+' probe failed: '+run.stderr[-2000:])
        outputs.append(json.loads((work/(leg+'.json')).read_text()))
    errors=[];known=0
    for i,(a,b,c) in enumerate(zip(*outputs,expected)):
        if not a==b==c:errors.append({'case':cases[i],'original':a,'gd':b,'py':c})
        ai=ai_expected[i]
        if cases[i]['query'] not in ('card','empty') and ai is not None:
            known+=1
            if ai!=a:errors.append({'case':cases[i],'original':a,'ai':ai})
    report={'passed':not errors and all(len(o)==len(cases) for o in outputs),'cases':len(cases),
        'ai_known_comparisons':known,'errors':errors,'reference_digest':hashlib.sha256(''.join(originals).encode()).hexdigest(),
        'fingerprints':fingerprints(),'scope':__doc__.strip()}
    atomic_json(root/'output/backpack_ai/round7/original-relations-gate.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('errors','fingerprints','scope')}));print('errors',errors[:3])
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
