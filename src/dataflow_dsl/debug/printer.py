"""Deterministic human-readable semantic IR and verification reports."""
from dataclasses import fields
from ..ir.expr import Expr, format_expr
from ..ir.nodes import (
    RingQueueSetupAttrs, RingQueuePushAttrs, RingQueuePopAttrs, ControlRangeAttrs, FillAttrs, For,
    If, IndexedRangeAttrs, MoeReadAttrs, RingSendAttrs, RingReceiveAttrs, MetaReadAttrs,
    StateReadAttrs, EmbeddingAttrs, LookupAttrs, GroupWriteAttrs, RingAttrs, Yield, MoeScoreAttrs,
    MoeSetupAttrs, MoePublishAttrs, OnArrival, Operation, RangeAttrs, ResourceAddress,
    ResourceAttrs, RmsNormAttrs, ScaleAttrs, QuantAttrs, SignedSqrtAttrs, SparsePublishAttrs, SparseIndexAttrs, TopKAttrs,
    CausalSoftmaxAttrs, TopKStreamAttrs, StreamPushAttrs,
)
from ..ir.types import DistributionKind
from ..ir.nodes import (
    MetaSelectAttrs, RowAttrs, MetaShiftAttrs, FieldForwardAttrs, RingFieldCascade,
    RingStreamCascade, CascadeForwardAttrs, RopeAttrs, FlashSeedAttrs, SoftcapAttrs,
    SwigluOaiAttrs,
    Call,
)


def format_program(program, *, expand_calls=False):
    if expand_calls:
        from ..ir.functions import expand_program
        program = expand_program(program)
    names={s.id:s.name for s in program.parameters}
    resource_names={r.id:r.name for r in program.resources}
    function_names={f.id:f.qualname for f in program.functions}
    def gather(block):
        for node in block.statements:
            if isinstance(node,For): names[node.variable.id]=node.variable.name; gather(node.body)
            elif isinstance(node,If): gather(node.then_body); gather(node.else_body)
            elif isinstance(node,OnArrival): gather(node.body)
            elif isinstance(node,Call): gather(node.body)
    gather(program.body)
    def ex(x): return format_expr(x,names)
    def address(a):
        text=resource_names.get(a.resource, a.resource)
        for index in a.indices:
            marker=text.find('[*]')
            if marker < 0: text += f'[{ex(index)}]'
            else: text=text[:marker]+f'[{ex(index)}]'+text[marker+3:]
        return text
    def dist(d):
        if d.kind==DistributionKind.SHARED:return 'shared'
        if d.kind==DistributionKind.PER_LANE:return f'prefix({ex(d.extent)})'
        return f'group({ex(d.group)})'
    def shape(s): return '?' if s is None else '['+', '.join(ex(x) for x in s)+']'
    def typ(t):return f'{t.kind}<{t.dtype}{shape(t.shape)}; {dist(t.distribution)}>'
    def argument(arg):
        if arg.value is not None:
            value = arg.value
            version = f' version=@{value.version.resource}:{value.version.writer}' if value.version else ''
            detail = ', '.join(f'{item.name}={argument(item.argument)}' for item in arg.items)
            return f'%{value.id}: {typ(value.type)}{version}' + (f' {{{detail}}}' if detail else '')
        if arg.resource is not None:
            detail = ', '.join(f'{item.name}={argument(item.argument)}' for item in arg.items)
            return f'{arg.kind} @{address(arg.resource)}' + (f' {{{detail}}}' if detail else '')
        if arg.expr is not None:
            return ex(arg.expr)
        if arg.literal is not None:
            return repr(arg.literal) if arg.kind == 'string' else arg.literal
        if arg.items:
            if arg.kind in ('tuple', 'list'):
                values = ', '.join(argument(item.argument) for item in arg.items)
                return '(' + values + (',' if len(arg.items) == 1 else '') + ')'
            if arg.kind in ('handle', 'resource_array') or (arg.kind == 'record' and len(arg.items) <= 8):
                fields_text = ', '.join(f'{item.name}={argument(item.argument)}' for item in arg.items)
                return f'{arg.kind}<{arg.type_name}> {{{fields_text}}}'
            fields_text = ', '.join(item.name for item in arg.items)
            return f'{arg.kind}<{arg.type_name}> {{{fields_text}}}'
        return arg.kind + (f'<{arg.type_name}>' if arg.type_name else '')
    limits = ', '.join(f'{key}={value}' for key, value in ((f.name, getattr(program.hardware, f.name)) for f in fields(program.hardware)))
    lines=[f'semantic_program {program.name} [{limits}]']
    for reason in program.incomplete: lines.append(f'  incomplete: {reason}')
    for s in program.parameters:lines.append(f'  param %{s.id} {s.name}: {s.type}/{s.stage} bounds=({s.lower}, {s.upper})')
    for c in program.preconditions:lines.append(f'  requires {ex(c)}')
    for function in program.functions:
        params = ', '.join(p.name + (f': {p.annotation}' if p.annotation else '')
                           + f' [{p.kind}]' for p in function.parameters)
        returns = f' -> {function.return_annotation}' if function.return_annotation else ''
        lines.append(f'  function @{function.id} {function.module}.{function.qualname}({params}){returns}')
        lines.append(f'    source={function.loc.file}:{function.loc.line} digest={function.source_digest}')
    for r in program.resources:
        detail=f' use={ex(r.uses)}' if r.uses is not None else ''
        if r.append is not None: detail+=f' append={ex(r.append)}'
        if r.meta_entries is not None: detail+=f' selected entries={ex(r.meta_entries)}'
        if r.layout is not None:detail+=f' layout={r.layout}'
        if r.window is not None:detail+=f' window={ex(r.window)}'
        lines.append(f'  resource @{r.id} {r.name}: {r.space}/{r.role} {r.dtype}{shape(r.shape)} {dist(r.distribution)}{detail}')
    def walk(block,depth):
        pad='  '*depth
        for node in block.statements:
            if isinstance(node,Call):
                lines.append(f'{pad}call @{node.function} {function_names.get(node.function, "?")}:  #{node.id}')
                if node.context is not None:
                    lines.append(f'{pad}  arrival={node.context}')
                for binding in node.arguments:
                    lines.append(f'{pad}  arg {binding.name} = {argument(binding.argument)}')
                for binding in node.captures:
                    lines.append(f'{pad}  capture {binding.name} = {argument(binding.argument)}')
                lines.append(f'{pad}  instantiated body:')
                walk(node.body,depth+2)
                lines.append(f'{pad}  return {argument(node.result)}')
            elif isinstance(node,Operation):
                out=', '.join('%'+v.id for v in node.outputs)
                inputs=', '.join('%'+v for v in node.inputs)
                attrs=''
                if isinstance(node.attrs,RingQueueSetupAttrs):
                    attrs=f' @{address(node.attrs.resource)} transport=@{address(node.attrs.transport)}'
                elif isinstance(node.attrs,RingQueuePushAttrs):
                    attrs=f' @{address(node.attrs.resource)} head={ex(node.attrs.head)} to={ex(node.attrs.to)} via=forward_ring'
                elif isinstance(node.attrs,RingQueuePopAttrs):
                    attrs=f' @{address(node.attrs.resource)} token={ex(node.attrs.token)} group={ex(node.attrs.group)} heads=[{ex(node.attrs.begin)}, {ex(node.attrs.end)})'
                elif isinstance(node.attrs,ResourceAttrs):attrs=f' @{address(node.attrs.resource)}'
                elif isinstance(node.attrs,StateReadAttrs):
                    attrs=f' @{address(node.attrs.resource)}'
                    if node.attrs.position is not None: attrs+=f' position={ex(node.attrs.position)} zero_before=0'
                    else: attrs+=f' reset={ex(node.attrs.reset)}'
                elif isinstance(node.attrs,MetaReadAttrs):
                    attrs=f' @{address(node.attrs.resource)}'
                    if node.attrs.group is not None: attrs+=f' to={ex(node.attrs.group)}'
                elif isinstance(node.attrs,RingSendAttrs):attrs=f' to={ex(node.attrs.to)} when={ex(node.attrs.when)} via=forward_ring'
                elif isinstance(node.attrs,RingReceiveAttrs):
                    links=', '.join(link.send+(' in '+ '/'.join(link.loops) if link.loops else '')
                                    +(f' destinations=[{ex(link.begin)}, {ex(link.end)})' if link.begin is not None else '')
                                    for link in node.attrs.sends)
                    attrs=f' lane=prefix({ex(node.attrs.lane)}) sends=[{links}] receive=per_group_arrival'
                elif isinstance(node.attrs,GroupWriteAttrs):attrs=f' @{address(node.attrs.resource)} group={ex(node.attrs.group)}'
                elif isinstance(node.attrs,RingAttrs):attrs=f' to={ex(node.attrs.to)} via=forward_ring'
                elif isinstance(node.attrs,RangeAttrs):
                    attrs=f' @{address(node.attrs.resource)} [{ex(node.attrs.begin)}, {ex(node.attrs.end)})'
                    if node.attrs.group is not None: attrs+=f' to={ex(node.attrs.group)}'
                elif isinstance(node.attrs,LookupAttrs):
                    attrs=f' @{address(node.attrs.resource)} index={ex(node.attrs.index)}'
                elif isinstance(node.attrs,EmbeddingAttrs):
                    ids_label = 'lookup_ids' if node.kind == 'dram.read_lookup_entries' else 'token_ids'
                    attrs=(f' @{address(node.attrs.resource)} {ids_label}=@{address(node.attrs.token_ids)}'
                           f' positions=[{ex(node.attrs.begin)}, {ex(node.attrs.end)})')
                elif isinstance(node.attrs,ControlRangeAttrs):attrs=f' [{ex(node.attrs.begin)}, {ex(node.attrs.end)})'
                elif isinstance(node.attrs,IndexedRangeAttrs):
                    attrs=f' @{address(node.attrs.resource)} index={ex(node.attrs.index)}'
                    if node.attrs.group is not None: attrs += f' group={ex(node.attrs.group)}'
                elif isinstance(node.attrs,CascadeForwardAttrs):attrs=f' to_cascade=#{node.attrs.cascade}'
                elif isinstance(node.attrs,RopeAttrs):attrs=f' rotary_dim={ex(node.attrs.rotary_dim)}'
                elif isinstance(node.attrs,RmsNormAttrs):attrs=f' eps={ex(node.attrs.eps)}'
                elif isinstance(node.attrs,QuantAttrs):
                    spec = node.attrs.spec
                    attrs = (f' I{spec.bits} group={spec.group} scale={spec.scale.name}'
                             if hasattr(spec, 'scale') else f' E{spec.exponent}M{spec.fraction}')
                elif isinstance(node.attrs,ScaleAttrs):attrs=f' scale={ex(node.attrs.scale)}'
                elif isinstance(node.attrs,SignedSqrtAttrs):attrs=f' min_abs={ex(node.attrs.min_abs)}'
                elif isinstance(node.attrs,TopKAttrs):attrs=f' k={ex(node.attrs.k)}'
                elif isinstance(node.attrs,TopKStreamAttrs):
                    attrs=f' @{address(node.attrs.resource)} count={ex(node.attrs.count)} k={ex(node.attrs.k)}'
                    if node.attrs.valid_count is not None: attrs+=f' valid_count={ex(node.attrs.valid_count)}'
                elif isinstance(node.attrs,StreamPushAttrs):
                    attrs=f' @{address(node.attrs.resource)} offset={ex(node.attrs.offset)}'
                elif isinstance(node.attrs,FillAttrs):attrs=f' value={ex(node.attrs.value)} dim={ex(node.attrs.dim)}'
                elif isinstance(node.attrs,FlashSeedAttrs):attrs=f' value_dim={ex(node.attrs.value_dim)}'
                elif isinstance(node.attrs,SoftcapAttrs):attrs=f' cap={ex(node.attrs.cap)}'
                elif isinstance(node.attrs,SwigluOaiAttrs):attrs=f' alpha={ex(node.attrs.alpha)} limit={ex(node.attrs.limit)}'
                elif isinstance(node.attrs,CausalSoftmaxAttrs):
                    attrs=(f' q=[{ex(node.attrs.q_begin)}, {ex(node.attrs.q_end)})'
                            f' keys=[{ex(node.attrs.key_begin)}, {ex(node.attrs.key_end)})'
                            f' shared_query={node.attrs.shared_query}')
                    if node.attrs.window is not None: attrs += f' window={ex(node.attrs.window)}'
                    attrs += f' key_stride={ex(node.attrs.key_stride)} key_offset={ex(node.attrs.key_offset)}'
                elif isinstance(node.attrs,MetaSelectAttrs):
                    attrs=f' @{address(node.attrs.resource)} select={ex(node.attrs.select)}'
                elif isinstance(node.attrs,RowAttrs):
                    attrs=f' @{address(node.attrs.resource)} row={ex(node.attrs.index)}'
                elif isinstance(node.attrs,MetaShiftAttrs):
                    attrs=f' @{address(node.attrs.resource)} phase={ex(node.attrs.phase)} lane={ex(node.attrs.lane)}'
                elif isinstance(node.attrs,FieldForwardAttrs):
                    attrs=f' cascade=#{node.attrs.cascade} slots={node.attrs.slots} valid=' + ','.join(ex(v) for v in node.attrs.valid)
                elif isinstance(node.attrs,(SparsePublishAttrs, SparseIndexAttrs)):
                    attrs=f' @{address(node.attrs.resource)}'
                    if node.attrs.token is not None: attrs+=f' row={ex(node.attrs.token)}'
                    if isinstance(node.attrs,SparseIndexAttrs): attrs+=f' index={ex(node.attrs.index)}'
                elif isinstance(node.attrs,MoeSetupAttrs):
                    attrs=f' @{address(node.attrs.resource)} tokens={ex(node.attrs.tokens)} top_k={ex(node.attrs.top_k)}'
                    if node.attrs.expert_count is not None: attrs += f' experts={ex(node.attrs.expert_count)}'
                elif isinstance(node.attrs,(MoeReadAttrs,MoePublishAttrs)):
                    attrs=f' @{address(node.attrs.resource)} setup=#{node.attrs.setup}'
                elif isinstance(node.attrs,MoeScoreAttrs):
                    attrs=f' @{address(node.attrs.resource)} count={ex(node.attrs.count)} setup=#{node.attrs.setup}'
                lines.append(f'{pad}{out+" = " if out else ""}{node.kind}({inputs}){attrs}  #{node.id}')
                for v in node.outputs:
                    version=f' version=@{v.version.resource}:{v.version.writer}' if v.version else ''
                    context=f' arrival={v.context}' if v.context else ''
                    lines.append(f'{pad}  %{v.id}: {typ(v.type)}{version}{context}')
                if node.effects:
                    lines.append(pad+'  effects: '+', '.join(f'{e.kind} @{address(e.resource)}'+(f':{e.version.writer}' if e.version else '')+(f' group={ex(e.group)}' if e.group is not None else '') for e in node.effects))
            elif isinstance(node,For):
                result=f' -> %{node.result.id}' if node.result is not None else ''
                if node.parameter is not None:
                    result += f' carry %{node.parameter.id} = %{node.initial}'
                    if node.result is None:
                        result += ' export=false'
                lines.append(f'{pad}for %{node.variable.id} {node.variable.name} in range({ex(node.begin)}, {ex(node.end)}, {ex(node.step)}){result}:  #{node.id}')
                for merge in node.versions:
                    entry = merge.entry_version.writer if merge.entry_version else 'unfilled'
                    backedge = merge.backedge_version.writer if merge.backedge_version else 'unfilled'
                    lines.append(f'{pad}  version @{merge.resource}:{merge.header} = loop_phi(entry={entry}, backedge={backedge})')
                for carry in node.region_carries:
                    lines.append(f'{pad}  region @{carry.parameter} = carry(initial=@{carry.initial}, backedge=@{carry.backedge})')
                walk(node.body,depth+1)
                for carry in node.region_carries:
                    lines.append(f'{pad}exit @{carry.result} = @{carry.initial} if empty else final @{carry.backedge}')
                for merge in node.versions:
                    lines.append(f'{pad}exit @{merge.resource}:{node.id} = entry if empty else final backedge')
            elif isinstance(node,If):
                mode = f'if scope={node.scope}' if node.scope is not None else 'if'
                lines.append(f'{pad}{mode} {ex(node.condition)}:  #{node.id}');walk(node.then_body,depth+1)
                lines.append(pad+'else:');walk(node.else_body,depth+1)
                for join in node.results:
                    lines.append(f'{pad}%{join.value.id} = branch_result(%{join.then_value}, %{join.else_value})')
                for merge in node.versions:
                    lines.append(f'{pad}merge @{merge.resource}:{node.id} <- {merge.then_version}, {merge.else_version}')
            elif isinstance(node,Yield):
                lines.append(f'{pad}yield %{node.value} to #{node.loop}  #{node.id}')
            elif isinstance(node,RingFieldCascade):
                lines.append(f'{pad}ring.cascade fields=[{", ".join(address(a) for a in node.banks)}] groups={node.field_groups} start=%{node.source} active={ex(node.active)} keep={ex(node.keep)} as group=%{node.group.id}: #{node.id}')
                for binding in node.cond:
                    lines.append(f'{pad}  cond %{binding.parameter.id} = map({ex(binding.element)}, %{binding.source})[group]')
                lines.append(f'{pad}  input versions=' + ', '.join(str(v) for v in node.versions))
                lines.append(f'{pad}  local score=%{node.parameter.id}; state=' + ', '.join('%'+v.id for v in node.states))
                walk(node.body,depth+1)
                lines.append(f'{pad}  terminal fields=' + ', '.join('%'+v.id for v in node.results))
            elif isinstance(node,RingStreamCascade):
                lines.append(f'{pad}ring.cascade push=%{node.source} as %{node.parameter.id} active={ex(node.active)} endpoint={ex(node.active - 1)} -> %{node.result.id}: #{node.id}')
                walk(node.body,depth+1)
            elif isinstance(node,OnArrival):
                lines.append(f'{pad}on %{node.source} as %{node.parameter.id}:  #{node.id}');walk(node.body,depth+1)
    walk(program.body,1)
    return '\n'.join(lines)+'\n'


def format_report(report):
    lines=[report.status]
    lines.extend('Incomplete: '+reason for reason in report.incomplete)
    for d in report.diagnostics:
        where=f'{d.loc.file}:{d.loc.line}: ' if d.loc else ''
        lines.append(f'{where}{d.code}: {d.message}'+(f' [{" / ".join(d.path)}]' if d.path else ''))
        for loc in d.related:lines.append(f'  related: {loc.file}:{loc.line}')
    for o in report.obligations:
        lines.append(f'UNRESOLVED {o.code}: {format_expr(o.condition)} — {o.message}')
    if report.contracts: lines.append(f'Conditional on {len(report.contracts)} declared entry contract(s).')
    lines.append('Coverage: '+', '.join(report.coverage))
    lines.extend('Limit: '+x for x in report.limitations)
    return '\n'.join(lines)+'\n'
