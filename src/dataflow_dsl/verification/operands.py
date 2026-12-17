"""Arrival and version checks shared by arithmetic operand policies."""
from ..ir.expr import same_expr
from ..ir.types import DType, DistributionKind, ValueKind
from ..semantics.contracts import OperandPolicy
from .field_cascade import check_field_operand


def primary(c, op, inputs):
    if c.scope.context is None:
        c.error('NO_ARRIVAL', 'VPU arithmetic requires a real arrival context')
    flow = inputs[0]
    if flow.type.kind == ValueKind.HOLD:
        c.read_hold(flow)
        if c.scope.context_distribution is not None:
            c.match_distribution(
                flow.type.distribution, c.scope.context_distribution, 'hold computation arrival'
            )
    else:
        c.flow(flow)


def _operand(c, value, *, flow=False):
    if value.type.kind == ValueKind.CASCADE_STATE:
        check_field_operand(c, value)
    elif value.type.kind == ValueKind.FLOW:
        c.flow(value)
    elif not flow and value.type.kind in (ValueKind.HOLD, ValueKind.META_HOLD):
        c.read_hold(value)
    else:
        c.error("VPU_PORT", "expected a local hold or an arrival flow")


def local(c, op, inputs, *, indexed=False, state=False):
    kind = op.kind
    if c.scope.context is None:
        c.error('NO_ARRIVAL', 'VPU arithmetic requires a real arrival context')
    if sum((v.type.kind == ValueKind.FLOW for v in inputs)) > 1:
        c.error('VPU_PORT', 'ordinary VPU arithmetic accepts at most one flow')
    for index, v in enumerate(inputs):
        if v.type.kind == ValueKind.CASCADE_STATE and (not state or index < 2):
            c.error('CASCADE_STATE_PORT', 'cascade fields connect only to the M/L/U ports')
        _operand(c, v)
    x = inputs[0].type
    if c.scope.context_distribution is not None:
        c.match_distribution(
            x.distribution, c.scope.context_distribution, 'VPU computation arrival'
        )
    if not indexed and x.dtype not in (DType.F16, DType.BF16, DType.F32):
        c.error('DTYPE', 'VPU arithmetic requires floating data')
    for v in inputs[1:]:
        if not indexed and v.type.dtype != x.dtype:
            c.error('DTYPE', 'VPU operand dtypes differ')
        if v.type.distribution.kind != DistributionKind.SHARED:
            c.match_distribution(x.distribution, v.type.distribution, 'VPU hold location')
    if len(x.shape) != 1:
        c.error('SHAPE', f'{kind} expects a vector')
        return True


def check_operands(c, op, inputs, policy):
    if policy == OperandPolicy.PRIMARY:
        primary(c, op, inputs)
    elif policy in (OperandPolicy.LOCAL, OperandPolicy.LOCAL_INDEXED):
        local(c, op, inputs, indexed=policy == OperandPolicy.LOCAL_INDEXED)
    elif policy == OperandPolicy.MLU:
        mlu(c, op, inputs)


def mlu(c, op, inputs):
    a = op.attrs
    initializing = same_expr(a.reset, True)
    updating = same_expr(a.reset, False)
    if not (initializing or updating) or len(inputs) != (2 if initializing else 5):
        c.error(
            'MLU_PORTS', 'MLU initialization has two inputs; update has five; branch explicitly'
        )
        return True
    allowed_score = (ValueKind.FLOW,
                     ValueKind.HOLD) if c.scope.field_cascade is not None else (ValueKind.FLOW,)
    if inputs[0].type.kind not in allowed_score:
        c.error('VPU_PORT', 'MLU needs a score flow or a saved score in a live cascade')
    local(c, op, inputs, state=True)
    node = c.scope.field_cascade
    if node is not None:
        if not same_expr(a.reset, True):
            incoming = tuple((v.id for v in inputs[2:]))
            bank = next(
                (
                    bank for bank, indices in enumerate(node.field_groups)
                    if incoming == tuple((node.states[i].id for i in indices))
                ), None
            )
            if bank is None:
                c.error('CASCADE_SCHEMA', 'MLU must consume one ordered incoming M/L/U triple')
            elif bank in c.scope.field_updates:
                c.error('CASCADE_STATE_USE', 'each incoming bank can be updated only once')
            else:
                c.scope.field_updates[bank] = a.reset
        if inputs[1].type.kind != ValueKind.HOLD:
            c.error('CASCADE_STATE_PORT', 'value is a local hold, not an incoming state field')
    allowed = (ValueKind.HOLD, ValueKind.CASCADE_STATE) if node is not None else (ValueKind.HOLD,)
    if any((v.type.kind not in allowed for v in inputs[1:])):
        c.error('VPU_PORT', 'MLU update requires saved value and separate m/l/u holds')
