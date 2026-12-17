"""GEMM operand types and logical matrix conventions."""
from ...ir.types import ValueKind, DistributionKind, ValueType
from ...ir.nodes import EmptyAttrs
from ..contracts import OpContract, OpCategory, OperandPolicy
from ..effects import gemm_consumes


def check(c, op, inputs):
    lhs, rhs = inputs
    if lhs.type.kind != ValueKind.ACT_POP or rhs.type.kind != ValueKind.RHS_POP:
        c.error(
            'GEMM_PORT', 'GEMM requires ActPop LHS and RhsPop RHS',
            related=tuple((c.locations.get(v.producer) for v in inputs))
        )
    if lhs.type.distribution.kind != DistributionKind.PER_LANE or rhs.type.distribution.kind != DistributionKind.SHARED:
        c.error('GEMM_DISTRIBUTION', 'GEMM uses a prefix LHS and one shared RHS')
    if len(lhs.type.shape) != 1 or len(rhs.type.shape) != 2:
        c.error('SHAPE', 'GEMM needs a vector LHS and matrix RHS')
        return
    if lhs.type.dtype != rhs.type.dtype:
        c.error('DTYPE', 'GEMM operand dtypes differ')
    index = 1 if op.kind == 'gemm.dot' else 0
    c.require(
        lhs.type.shape[0] == rhs.type.shape[index], 'SHAPE', 'GEMM contraction dimensions differ'
    )


def infer(kind, attrs, inputs, context):
    lhs, rhs = (v.type for v in inputs)
    dim = rhs.shape[0] if kind == 'gemm.dot' else rhs.shape[1]
    return (ValueType(ValueKind.FLOW, lhs.dtype, (dim,), lhs.distribution),)


CONTRACTS = {
    kind:
    OpContract(
        EmptyAttrs, 2, 1, infer, gemm_consumes, check, OperandPolicy.GEMM, OpCategory.PRIMITIVE
    )
    for kind in ('gemm.dot', 'gemm.axpy')
}
