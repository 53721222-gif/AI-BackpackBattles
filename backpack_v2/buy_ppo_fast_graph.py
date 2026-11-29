"""Precompile structural copies of an original source graph; no game decisions."""
def compile_copy(book):
    shared={id(v) for d in book.descriptorList for v in (d.raw,d.data,d.info)}
    values=[];nodes=[];seen={}
    def visit(value):
        if value is book.rt:return 'rt',True
        if id(value) in shared or value is None or isinstance(value,(str,int,float,bool,bytes,type)):
            i=len(values);values.append(value);return f'K[{i}]',False
        if id(value) in seen:return f'n{seen[id(value)]}',True
        i=len(nodes);seen[id(value)]=i;nodes.append(None);k=len(values)
        if type(value) is dict:
            values.append(value.copy());entries=[(visit(a),visit(b)) for a,b in value.items()];nodes[i]=('dict',k,entries)
        elif type(value) is list:
            values.append(value.copy());nodes[i]=('list',k,[visit(v) for v in value])
        elif type(value) is tuple:
            values.append(value);nodes[i]=('tuple',k,[visit(v) for v in value])
        elif type(value).__module__.startswith('backpack_v2.shop_') and hasattr(value,'__dict__'):
            values.append(type(value));nodes[i]=('object',k,visit(value.__dict__))
        else:raise TypeError('Unsupported source graph node '+str(type(value)))
        return f'n{i}',True
    root,_=visit(book.__dict__);lines=['def clone(rt):']
    for i,(kind,k,fields) in enumerate(nodes):
        if kind=='object':lines.append(f' n{i}=object.__new__(K[{k}])')
        elif kind in ('dict','list'):
            empty=kind=='dict' and any(a[1] for a,b in fields)
            lines.append(f' n{i}='+('{}' if empty else f'K[{k}].copy()'))
    emitted=set()
    def tuples(i):
        if i in emitted:return
        kind,k,fields=nodes[i]
        if kind!='tuple':return
        for expr,isref in fields:
            if isref and expr.startswith('n'):tuples(int(expr[1:]))
        lines.append(f' n{i}=('+','.join(expr for expr,r in fields)+(',' if len(fields)==1 else '')+')');emitted.add(i)
    for i in range(len(nodes)):tuples(i)
    for i,(kind,k,fields) in enumerate(nodes):
        if kind=='object':lines.append(f' n{i}.__dict__={fields[0]}')
        elif kind=='list':
            lines.extend(f' n{i}[{j}]={expr}' for j,(expr,ref) in enumerate(fields) if ref)
        elif kind=='dict':
            empty=any(a[1] for a,b in fields)
            lines.extend(f' n{i}[{a[0]}]={b[0]}' for a,b in fields if empty or b[1])
    lines.append(' return '+root);namespace={'K':values};exec(compile('\n'.join(lines),__file__,'exec'),namespace)
    return namespace['clone']
