"""Original TileMap transforms vs compiled GD/Python charge-cell mapping."""
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.check_round7_original_relations import function
from tools.gen_lineup_fixture import charge_frame_of
from backpack_ai.provenance import atomic_json,fingerprints
from backpack_ai.board import to_engine_lineup
from engine.data import load_items,load_characters
from simulator.gd_core_engine import GDCoreEngine,kernel,runtime_data


def main():
    root=Path(__file__).resolve().parents[1];work=root/'work/round7-charge';work.mkdir(parents=True,exist_ok=True)
    db=load_items();rt=runtime_data();k=kernel();cases=[];expected=[]
    empty=to_engine_lineup({'items':[]},character='Engineer',round_no=7)
    with contextlib.redirect_stdout(io.StringIO()):engine=GDCoreEngine(empty,empty,db,load_characters(),seed=1)
    source_hash=hashlib.sha256()
    for name in ('Battery','Cog Badge','Charge Splitter','Con-Trap-Tron','Generator','Lightning Staff'):
        rel=rt['items'][name]['script'].removeprefix('res://gd_core_items/')
        text=(root/'oracle/Items'/rel).read_text();source_hash.update(text.encode())
        paths=re.findall(r'const (chargeCells\w*)\s*=\s*\[(.*?)\]',text,re.S)
        if not paths:raise ValueError('missing original charge path '+name)
        for path,body in paths:
            cells=[[int(x.replace(' ','')),int(y.replace(' ',''))] for x,y in re.findall(r'Vector2\(\s*([ -]*\d+)\s*,\s*([ -]*\d+)\s*\)',body)]
            if not cells:raise ValueError('empty charge path')
            for fd in range(4):
                for row,col in ((0,0),(3,4),(6,8)):
                    frame=charge_frame_of(db[name])[fd]
                    for scale in (1,32):
                        cases.append({'name':name,'path':path,'cells':cells,'collision':db[name]['grid']['collision_cells'],
                            'fd':fd,'row':row,'col':col,'frame':frame,'scale':scale})
                        with contextlib.redirect_stdout(io.StringIO()):item=engine._place(engine.ctx,engine._p,name,row,col,fd*90,int(k['CoreConst'].Owner.PlayerInventory))
                        pts=item._chargeInventoryCells([k['Vector2'](x,y) for x,y in cells])
                        expected.append([[int(v.x),int(v.y)] for v in pts])
    original=function((root/'oracle/Items/Item.gd').read_text(),'getGlobalPointsForCells')
    compiled=function((root/'gd_core/CoreItem.gd').read_text(),'_chargeInventoryCells')
    rotation=function((root/'gd_core/CoreItem.gd').read_text(),'_rotVecQuarterTurns')
    source_hash.update(original.encode())
    (work/'project.godot').write_text('[application]\nconfig/name="Original charge transform probe"\n')
    (work/'cases.json').write_text(json.dumps(cases))
    script='''extends SceneTree
class Inventory:
    extends Reference
    func getCellsForGlobalPositions(points):return points
class Probe:
    extends Node2D
    var collisionMap=TileMap.new()
    var halfCellSize=Vector2(0.5,0.5)
    var faceDirection=0
    var chargeFrame=[]
    var inventory=Inventory.new()
    var topLeft=Vector2.ZERO
    func getTopLeftCell():return topLeft
    func getOwnOrPlayerInventory():return inventory
FUNCS
func _init():
    var f=File.new()
    f.open("res://cases.json",File.READ)
    var cases=parse_json(f.get_as_text())
    f.close()
    var rows=[]
    for row in cases:
        var p=Probe.new()
        get_root().add_child(p)
        p.add_child(p.collisionMap)
        var size=float(row.scale)
        p.collisionMap.cell_size=Vector2(size,size)
        p.halfCellSize=Vector2(size,size)/2.0
        p.faceDirection=int(row.fd)
        p.chargeFrame=[Vector2(row.frame[0],row.frame[1]),Vector2(row.frame[0],row.frame[1]),Vector2(row.frame[0],row.frame[1]),Vector2(row.frame[0],row.frame[1])]
        p.topLeft=Vector2(row.col,row.row)
        p.rotation=int(row.fd)*PI/2.0
        # Place the original node by its ACTUAL rotated collision-cell bounds.
        # Rotating TileMap cell centers contributes an integer translation;
        # using the runtime frame to place this reference would miss that.
        var collision=[]
        for cell in row.collision:collision.append(Vector2(cell[0],cell[1]))
        var minimum=Vector2(INF,INF)
        for point in p.getGlobalPointsForCells(collision):
            minimum.x=min(minimum.x,floor(point.x/size))
            minimum.y=min(minimum.y,floor(point.y/size))
        p.position=(p.topLeft-minimum)*size
        var cells=[]
        for cell in row.cells:cells.append(Vector2(cell[0],cell[1]))
        var original=[]
        for point in p.getGlobalPointsForCells(cells):original.append([int(floor(point.x/size)),int(floor(point.y/size))])
        var compiled=[]
        for point in p._chargeInventoryCells(cells):compiled.append([int(point.x),int(point.y)])
        rows.append([original,compiled])
        p.free()
    f.open("res://results.json",File.WRITE)
    f.store_string(to_json(rows))
    f.close()
    quit()
'''.replace('FUNCS','\n'.join('    '+line if line else '' for line in (original+'\n'+compiled+'\n'+rotation).splitlines()))
    (work/'Probe.gd').write_text(script.expandtabs(4).replace(':=','='))
    run=subprocess.run([str(root/'work/godot36/Godot.app/Contents/MacOS/Godot'),'--no-window','--path',str(work),'-s','Probe.gd'],capture_output=True,text=True,timeout=60)
    (work/'godot.log').write_text(run.stdout+run.stderr)
    if run.returncode or not (work/'results.json').exists():raise RuntimeError(run.stderr[-2000:])
    actual=json.loads((work/'results.json').read_text());errors=[]
    for c,(a,b),p in zip(cases,actual,expected):
        if not a==b==p:errors.append({'case':c,'original':a,'gd':b,'py':p})
    report={'passed':not errors and len(actual)==len(cases),'cases':len(cases),'errors':errors,
        'fingerprints':fingerprints(),'reference_digest':source_hash.hexdigest(),
        'scope':'six original charge emitters, all constant branches, four rotations, three boundary anchors, unit and 32px TileMaps; path transforms only, not dynamic propagation timing'}
    atomic_json(root/'output/backpack_ai/round7/charge-path-gate.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('errors','fingerprints')}));print('errors',errors[:1])
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
