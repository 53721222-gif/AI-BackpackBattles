"""Isolated translation of original shop scripts, separate from combat ports.

The shipped combat package deliberately stripped shop functions. This compiler
reads the original scripts instead. Item identifiers remain source data; no
strategy recognizer or manually maintained per-item behavior table is used.
Only scene-node/resource references become inert presentation objects. Unknown
economic APIs raise rather than being silently treated as presentation.
"""
from collections import Counter, defaultdict
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import ast
import re
import traceback

from gd_core_py import _rt
from tools import gd_to_py as gd

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ContextVar('shop_script_runtime')


class Presentation:
    """Only explicitly identified original UI/audio/scene-node references."""
    def __getattr__(self, _): return self
    def __call__(self, *args, **kwargs): return self
    def __setattr__(self, key, value): pass
    def __bool__(self): return False
    def __iter__(self):return iter(())
    def __getitem__(self,key):return self
    def __add__(self,other):return self
    __radd__=__add__
    __sub__=__add__
    __mul__=__add__
    __truediv__=__add__
    def __deepcopy__(self,memo):return self


class RuntimeProxy:
    def __init__(self, key): self.key = key
    def __getattr__(self, key): return getattr(getattr(ACTIVE.get(), self.key), key)


def _source(text):
    defaults={'int':'0','float':'0.0','bool':'false','String':'""','Array':'[]','Dictionary':'{}'}
    text=re.sub(r'(?m)^(\s*var\s+\w+\s*:\s*)(int|float|bool|String|Array|Dictionary)\s*(?=\n|$)',
                lambda m:m.group(1)+m.group(2)+' = '+defaults[m.group(2)],text)
    # A complete node-path RHS is presentation, including "$Icon / Active".
    text = re.sub(r'(?m)^((?:onready\s+)?var\s+\w+[^=\n]*=)\s*\$[^\n]+', r'\1 UI()', text)
    text = re.sub(r'(?m)^onready\s+', '', text)
    text = re.sub(r'preload\([^\n]*?\)', 'UI()', text)
    text = re.sub(r'\$\w+(?:\s*/\s*\w+)*', 'UI()', text)
    text = re.sub(r'(?m)^(\s*)yield\([^\n]+\)\s*$', r'\1UI()', text)
    # Ctor/UI changes do not alter any economic branch or item identifier.
    return text


class Registry:
    def __init__(self): self.classes = {};self.exports={};self.visual_fields={}
    def C(self, key):
        if key in self.classes: return self.classes[key]
        name=key.removesuffix('.gd').split('/')[-1]
        value=getattr(self,'namespace',{}).get(name)
        if isinstance(value,type):return value
        runtime = ACTIVE.get()
        return runtime.construct_type(key)
    def reg(self, key, cls): self.classes[key] = cls


def _guard_scene_calls(tree,class_name,base_class,inherited):
    """Scene-only callbacks can precede visual allocation in a batch layout.

    Infer receivers from original node/preload assignments, never item names.
    Keep economic object calls and every non-visual callback unchanged.
    """
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
    constants={name for parent in base_class.__mro__ for name,value in vars(parent).items()
               if isinstance(value,Presentation)}
    for node in cls.body:
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='UI':
            constants.update(t.id for t in node.targets if isinstance(t,ast.Name))
    fields=set(inherited)
    def member(node):
        return node.attr if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='self' else None
    for node in ast.walk(cls):
        if not isinstance(node,ast.Assign) or not isinstance(node.value,ast.Call):continue
        call=node.value;func=call.func
        visual=isinstance(func,ast.Name) and func.id=='UI'
        if isinstance(func,ast.Attribute) and func.attr=='instance':
            visual |= member(func.value) in constants
            visual |= isinstance(func.value,ast.Name) and func.value.id=='ObjectPool' and bool(call.args) and member(call.args[0]) in constants
        if visual:fields.update(member(t) for t in node.targets if member(t))
    class Guard(ast.NodeTransformer):
        count=0
        def visit_Call(self,node):
            node=self.generic_visit(node);func=node.func
            if isinstance(func,ast.Attribute) and member(func.value) in fields:
                pure=func.attr in ('appear','disappear') or (func.attr=='call_deferred' and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value=='checkState')
                if pure:
                    func.value=ast.Call(func=ast.Name(id='_scene_reference',ctx=ast.Load()),args=[func.value],keywords=[])
                    self.count+=1
            return node
    guard=Guard();guard.visit(cls)
    return fields,guard.count


@lru_cache(maxsize=1)
def compiled_scripts():
    """Return compiled original item classes and audit, without file mutations."""
    from backpack_v2.shop_runtime import ScriptItem,BookBinding,WeightedBag,ItemPool,CombatInitializer
    stat, hit, registry = defaultdict(list), Counter(), Registry()
    stat['divmod_ast'] = stat['divmod_ast_块首行'] = 0
    files, by_path, by_name = [], {}, {}
    for path in sorted((ROOT / 'oracle/Items').rglob('*.gd')):
        rel = str(path.relative_to(ROOT / 'oracle'))
        source = _source(path.read_text())
        file = gd.FileCtx(rel, source)
        file.py_class = 'Shop_' + re.sub(r'\W', '_', rel)
        ext = next((gd.EXTENDS_RE.match(line) for line in file.lines if gd.EXTENDS_RE.match(line)), None)
        file.extends = ext.group(1) if ext else None
        name = next((gd.CLASSNAME_RE.match(line) for line in file.lines if gd.CLASSNAME_RE.match(line)), None)
        file.class_name = name.group(1) if name else None
        files.append(file); by_path[file.res_path] = file
        if file.class_name: by_name[file.class_name] = file
    root = by_path['res://Items/Item.gd']
    registry.reg(root.res_path, ScriptItem)
    registry.reg('Item', ScriptItem)
    registry.exports[root.res_path]=set(re.findall(r'(?m)^export(?:\s*\([^\n]*?\))?\s+var\s+(\w+)',root.text))
    root.own_members, root.own_methods, enums, _, _, _ = gd.collect_class_scope(root.lines, 0, len(root.lines), 0, stat)
    root.own_members |= {'name','global_position','position','global_rotation','rotation','rotation_degrees','scale','modulate','visible','z_index'}
    root.own_methods |= {k for k in dir(ScriptItem) if callable(getattr(ScriptItem,k,None))}
    namespace = {k: v for k, v in vars(_rt).items() if not k.startswith('__')}
    namespace.update(TYPE_NIL=_rt.typeof(None),TYPE_BOOL=_rt.typeof(False),TYPE_INT=_rt.typeof(0),
                     TYPE_REAL=_rt.typeof(0.),TYPE_STRING=_rt.typeof(''),TYPE_ARRAY=_rt.typeof([]),
                     TYPE_DICTIONARY=_rt.typeof({}),TYPE_OBJECT=17)
    book_proxy=RuntimeProxy('book')
    book_source=(ROOT/'oracle/Sheets/ItemBook.gd').read_text()
    _,_,book_enums,_,_,_=gd.collect_class_scope(book_source.splitlines(),0,len(book_source.splitlines()),0,stat)
    for _,name,body in book_enums:
        if name:
            value=eval(gd.render_enum(name,body,stat),namespace)
            setattr(book_proxy,name,value);setattr(BookBinding,name,value)
    namespace.update(_R=registry, UI=Presentation, Game=RuntimeProxy('game'),
                     ItemBook=book_proxy, Util=RuntimeProxy('util'),
                     Sound=Presentation(), ObjectPool=Presentation(), SteamHelper=Presentation(),
                     CustomRules=RuntimeProxy('custom'), Item=ScriptItem,
                     WeightedBag=WeightedBag,ItemPool=ItemPool,DamageSource=CombatInitializer,
                     CraftingManager=RuntimeProxy('crafting'),ItemToolTip=Presentation(),
                     Array=list,Dictionary=dict,String=str,Tween=Presentation())
    namespace['_scene_reference']=lambda value:Presentation() if value is None else value
    for _, name, body in enums:
        if name:
            value=eval(gd.render_enum(name, body, stat), namespace)
            setattr(ScriptItem, name, value);namespace[name]=value
    # These helpers use the environment's RNG, not Python's process-global RNG.
    namespace['_shuffle'] = lambda values: ACTIVE.get().shuffle(values)
    namespace['_pick_random'] = lambda values: ACTIVE.get().util.pickRandomElement(values)
    # GDScript's Array.remove is indexed; economic Counter.remove is keyed.
    def remove_at(value,key):
        if isinstance(value,list):return _rt._pop_at(value,key)
        value.remove(key)
        return value
    namespace['_pop_at']=remove_at
    namespace['get_node'] = lambda *a: Presentation()
    errors, outputs, completed = {}, {}, {root.res_path}
    pending = {f.res_path: f for f in files if f is not root}
    changed = True
    while pending and changed:
        changed = False
        for key, file in list(pending.items()):
            base = gd.resolve_ref(file.extends, by_name, by_path)
            if base is None or base.res_path not in completed: continue
            file.ancestors = [base] + base.ancestors
            registry.exports[key]=registry.exports.get(base.res_path,set())|set(re.findall(r'(?m)^export(?:\s*\([^\n]*?\))?\s+var\s+(\w+)',file.text))
            try:
                text = gd.transform_file(file, by_name, by_path, stat, hit, set(by_name))
                text = re.sub(r'^from \.+(?:_rt| import _registry)[^\n]*\n', '', text, flags=re.M)
                text = re.sub(r'^from \.+ import _registry[^\n]*\n', '', text, flags=re.M)
                # The existing converter hoists inner classes. Preserve their
                # references to outer enums instead of leaking module globals.
                _,_,own_enums,_,_,_=gd.collect_class_scope(file.lines,0,len(file.lines),0,stat)
                enum_names={name for _,name,_ in own_enums if name}
                tree=ast.parse(text)
                class OuterEnums(ast.NodeTransformer):
                    def __init__(self):self.locals=set()
                    def visit_FunctionDef(self,node):
                        prior=self.locals
                        self.locals={a.arg for a in node.args.args}|{n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
                        node=self.generic_visit(node);self.locals=prior;return node
                    def visit_Name(self,node):
                        if isinstance(node.ctx,ast.Load) and node.id in enum_names-self.locals:
                            return ast.copy_location(ast.Attribute(value=ast.Name(id=file.py_class,ctx=ast.Load()),attr=node.id,ctx=ast.Load()),node)
                        return node
                for node in tree.body:
                    if isinstance(node,ast.ClassDef) and node.name!=file.py_class:OuterEnums().visit(node)
                registry.visual_fields[key],guards=_guard_scene_calls(tree,file.py_class,registry.C(base.res_path),registry.visual_fields.get(base.res_path,()))
                hit['nullable_scene_calls']+=guards
                ast.fix_missing_locations(tree)
                exec(compile(tree, str(ROOT / 'oracle' / file.rel), 'exec'), namespace)
                text=ast.unparse(tree)
                outputs[key] = text
            except Exception as exc:
                errors[key] = traceback.format_exc()
            completed.add(key); del pending[key]; changed = True
    registry.namespace=namespace
    return registry, dict(classes=len(outputs), compile_errors=errors, non_item_scripts=sorted(pending),
                          rewrites=dict(hit)), outputs


def original_function(source,name):
    match=re.search(r'^(?:static )?func '+re.escape(name)+r'\(',source,re.M)
    if not match:raise ValueError('Missing original function '+name)
    lines=source[match.start():].splitlines()
    kept=[lines[0]]
    for line in lines[1:]:
        if line and not line.startswith(('\t',' ')) and line.strip() and not line.startswith('#'):break
        kept.append(line)
    return '\n'.join(kept).rstrip()+'\n'


def bind_original(cls,path,names,*,tails=None,fragments=None):
    """Bind selected original singleton methods to a Python service facade."""
    registry,_,_=compiled_scripts();source=_source((ROOT/'oracle'/path).read_text())
    stat=defaultdict(list);stat['divmod_ast']=stat['divmod_ast_块首行']=0
    members,methods,enums,_,_,_=gd.collect_class_scope(source.splitlines(),0,len(source.splitlines()),0,stat)
    inherited=gd.FileCtx('facade.gd','');inherited.own_members=members
    inherited.own_methods=methods|{k for k in dir(cls) if callable(getattr(cls,k,None))}
    pieces=[]
    for name in names:
        piece=_source((fragments or {}).get(name) or original_function(source,name))
        if tails and name in tails:
            offset=piece.index(tails[name]);piece=piece.splitlines()[0]+'\n\t'+piece[offset:]
        pieces.append(piece)
    text='extends Reference\n'+'\n'.join(pieces)
    file=gd.FileCtx(path,text);file.extends='Reference';file.py_class='OriginalFacade';file.ancestors=[inherited]
    known={k for k,v in registry.namespace.items() if isinstance(v,type)}
    rendered=gd.transform_file(file,{}, {},stat,Counter(),known)
    tree=ast.parse(rendered)
    functions=[n for node in tree.body if isinstance(node,ast.ClassDef) for n in node.body if isinstance(n,ast.FunctionDef)]
    namespace=dict(registry.namespace)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(ROOT/'oracle'/path),'exec'),namespace)
    for name in names:setattr(cls,name,namespace[name])
    for _,name,body in enums:
        if name:setattr(cls,name,eval(gd.render_enum(name,body,stat),namespace))
    return dict(zip(names,pieces))


@lru_cache(maxsize=None)
def scene_fields(path):
    """Read inherited root-scene values; no item identifier exceptions."""
    source=path.read_text()
    resources={m.group(2):m.group(1) for m in re.finditer(r'\[ext_resource path="([^"]+)"[^\]]* id=(\d+)\]',source)}
    node=re.search(r'^\[node [^\n]+\]\n',source,re.M)
    if not node:return {}
    inherited=re.search(r'instance=ExtResource\(\s*(\d+)\s*\)',node.group())
    result={}
    if inherited:
        resource=resources[inherited.group(1)]
        result.update(scene_fields(ROOT/'oracle'/resource.removeprefix('res://')))
    tail=source[node.end():];end=re.search(r'^\[node ',tail,re.M)
    for line in tail[:end.start() if end else len(tail)].splitlines():
        match=re.fullmatch(r'(\w+) = (.*)',line)
        if not match:continue
        key,value=match.groups()
        try:result[key]=ast.literal_eval(value.replace('true','True').replace('false','False'))
        except (ValueError,SyntaxError):
            if re.fullmatch(r'(?:Ext|Sub)Resource\(.*\)',value):result[key]=Presentation()
    return result


@lru_cache(maxsize=None)
def item_scene(key):
    filename=key.replace(' ','')+'.tscn'
    paths=list((ROOT/'oracle/Items').rglob(filename))
    if not paths:raise ValueError('Missing original item scene '+filename)
    return min(paths,key=lambda p:len(p.parts))
