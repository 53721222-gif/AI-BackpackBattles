"""Read-only source lineage audit and original-function Godot geometry probe."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,fingerprints
from engine.data import load_items
from simulator.gd_core_engine import runtime_data
from backpack_ai.lns import Geometry

def function(text,name):
    return re.search(r'(?ms)^(?:static )?func '+name+r'\(.*?(?=^(?:static )?func |\Z)',text).group(0).rstrip()

def main():
    root=Path(__file__).resolve().parents[1];out=root/'output/backpack_ai/round7';work=root/'work/round7-geometry';work.mkdir(parents=True,exist_ok=True)
    diffs=[];equal=0
    for p in (root/'decompiled_full').rglob('*'):
        if p.suffix not in ('.gd','.tscn') or not p.is_file():continue
        rel=p.relative_to(root/'decompiled_full');q=root/'oracle'/rel
        if q.exists() and p.read_bytes()==q.read_bytes():equal+=1
        else:diffs.append({'path':str(rel),'old_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'oracle_sha256':hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None})
    a=function((root/'oracle/Items/Potion.gd').read_text(),'getAffectedCellsAfterRotate_primary')
    b=function((root/'oracle/Items/BagofStones.gd').read_text(),'getAffectedCellsAfterRotate_primary')
    c=function((root/'oracle/Core/Inventory.gd').read_text(),'getCellsInLine')
    db=load_items();rt=runtime_data();geo=Geometry(db,rt);cases=[];predicted=[]
    for name in db:
        if name!='Bag of Stones' and 'Potion' not in db[name].get('behavior',{}).get('extends_chain',[]):continue
        for p in geo.positions(name):
            collision=rt['items'][name]['rot'][str(p.rotation)]['collision']
            cases.append({'name':name,'rotation':p.rotation,'cells':[[p.col+x,p.row+y] for x,y in collision]})
            predicted.append(p.stars[0])
    (work/'cases.json').write_text(json.dumps(cases));(work/'project.godot').write_text('[application]\nconfig/name="Oracle geometry probe"\n')
    script='''extends SceneTree
enum FaceDirection {UP,RIGHT,DOWN,LEFT}
var faceDirection=0
func _init():
    var f=File.new()
    f.open("res://cases.json",File.READ)
    var cases=parse_json(f.get_as_text())
    f.close()
    var rows=[]
    for row in cases:
        faceDirection=int(row.rotation)/90
        var cells=[]
        for p in row.cells: cells.append(Vector2(p[0],p[1]))
        var affected=stone(cells) if row.name=="Bag of Stones" else potion(cells)
        var values=[]
        for p in affected: values.append([int(p.x),int(p.y)])
        rows.append(values)
    f.open("res://results.json",File.WRITE)
    f.store_string(to_json(rows))
    f.close()
    quit()
'''+a.replace('getAffectedCellsAfterRotate_primary','potion')+'\n'+b.replace('getAffectedCellsAfterRotate_primary','stone').replace('Game.PLAYER.INVENTORY.getCellsInLine','getCellsInLine')+'\n'+c+'\n'
    (work/'Probe.gd').write_text(script)
    run=subprocess.run([str(root/'work/godot36/Godot.app/Contents/MacOS/Godot'),'--no-window','--audio-driver','Dummy','--path',str(work),'--script','Probe.gd'],capture_output=True,text=True,timeout=60)
    (work/'godot.log').write_text(run.stdout+run.stderr)
    if run.returncode or not (work/'results.json').exists():raise RuntimeError('original probe failed: '+run.stderr[-2000:])
    rows=json.loads((work/'results.json').read_text());errors=[]
    for i,(pts,pred) in enumerate(zip(rows,predicted)):
        mask=sum(1<<(int(y)*9+int(x)) for x,y in set(map(tuple,pts)) if 0<=x<9 and 0<=y<7)
        if mask!=pred:errors.append({'case':cases[i],'expected':mask,'actual':pred})
    report={'passed':len(rows)==len(cases) and not errors,'oracle_root':str(root/'oracle'),'identical_old_files':equal,'source_differences':diffs,'geometry_cases':len(cases),'errors':errors,'reference_digest':hashlib.sha256((a+b+c).encode()).hexdigest(),'fingerprints':fingerprints(),'scope':'extracted original dynamic functions executed in Godot; input collision order from production data; not a full original-scene asset equivalence proof'}
    atomic_json(out/'oracle-source-gate.json',report);print(json.dumps({'passed':report['passed'],'geometry_cases':len(cases),'errors':errors[:3],'source_differences':len(diffs)}))
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
