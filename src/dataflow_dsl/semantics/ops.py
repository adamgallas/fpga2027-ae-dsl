"""Closed operation registry and generic dispatch shared by builder and verifier."""
from .contracts import InferenceContext, OpCategory, OpContract, OperandPolicy
from .operators import elementwise, normalization, attention, recurrent, deepseek, gemm, resources

CONTRACTS = {}
for module in (elementwise, normalization, attention, recurrent, deepseek, gemm, resources):
    for kind, contract in module.CONTRACTS.items():
        if kind in CONTRACTS:
            raise ValueError(f'duplicate operation contract: {kind}')
        CONTRACTS[kind] = contract


def output_types(
    kind, attrs, inputs, resources, shapes, rhs_type=None, ring_type=None, local_group=None
):
    contract = CONTRACTS[kind]
    if type(attrs) is not contract.attrs or not contract.accepts_inputs(len(inputs)):
        raise TypeError(f'{kind}: incorrect attributes or input count')
    context = InferenceContext(resources, shapes, rhs_type, ring_type, local_group)
    return contract.infer(kind, attrs, inputs, context)


def effects_for(op, inputs):
    return CONTRACTS[op.kind].effects(op, inputs)


def is_vpu_operator(kind: str) -> bool:
    """Exclude storage/control sites while keeping unknown operators visible."""
    if not kind.startswith('vpu.'):
        return False
    contract = CONTRACTS.get(kind)
    return contract is None or contract.category in (OpCategory.PRIMITIVE, OpCategory.KERNEL)
