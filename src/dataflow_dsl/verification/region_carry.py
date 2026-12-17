"""Explicit ownership transfer of pending ActBuf/scalar operands through For."""
from dataclasses import replace

from ..ir.expr import Expr, ScalarType, const, minimum, same_expr, select, substitute
from ..ir.nodes import VersionRef
from ..ir.types import DistributionKind, ResourceRole, Space


def validate_region_carries(c, node, env, count):
    if not node.region_carries:
        return True
    if node.initial is not None or node.parameter is not None or node.result is not None:
        c.error('REGION_CARRY', 'region and Flow carries cannot share one loop')
        return False
    used = set()
    valid = True
    for carry in node.region_carries:
        ids = (carry.initial, carry.parameter, carry.backedge, carry.result)
        if len(set(ids)) != 4 or used.intersection(ids):
            c.error('REGION_CARRY', 'each carry position needs four distinct, unaliased resource identities')
            valid = False
        used.update(ids)
        declarations = [c.resources.get(rid) for rid in ids]
        if any(r is None for r in declarations):
            c.error('REGION_CARRY', 'carry references an unknown resource')
            valid = False
            continue
        initial, parameter, backedge, result = declarations
        well_typed = True
        for resource in declarations:
            if (resource.role != ResourceRole.REGION or resource.layout is not None
                    or resource.family_bounds or resource.window is not None
                    or resource.meta_entries is not None):
                c.error('REGION_CARRY', 'carry aliases require ordinary region declarations')
                well_typed = False
            if resource.distribution.kind != DistributionKind.PER_LANE:
                c.error('REGION_CARRY', 'carried regions require a lane prefix')
                well_typed = False
            if (not isinstance(resource.distribution.extent, Expr)
                    or resource.distribution.extent.type != ScalarType.INDEX
                    or resource.distribution.group is not None):
                c.error('REGION_CARRY', 'carried lane prefix requires an integer extent only')
                well_typed = False
            if resource.shape is not None and any(
                    not isinstance(dim, Expr) or dim.type != ScalarType.INDEX for dim in resource.shape):
                c.error('REGION_CARRY', 'carry shapes must contain index expressions')
                well_typed = False
            if resource.space == Space.ACT and resource.uses is not None:
                if not isinstance(resource.uses, Expr) or resource.uses.type != ScalarType.INDEX:
                    c.error('REGION_CARRY', 'carried activations require integer use counts')
                    well_typed = False
            elif resource.uses is not None:
                c.error('REGION_CARRY', 'only carried activations may declare use counts')
                well_typed = False
        if not well_typed:
            valid = False
            continue
        if initial.space not in (Space.ACT, Space.VPU_STATE_REG):
            c.error('REGION_CARRY', 'only ordinary ActBuf and VpuStateReg operands may be carried')
            valid = False
        for resource in declarations:
            if (resource.space != initial.space or resource.dtype != initial.dtype
                    or resource.append is not None or resource.shape is None
                    or initial.shape is None or len(resource.shape) != len(initial.shape)):
                c.error('REGION_CARRY', 'carry space, dtype and shape rank must agree; append is unsupported')
                valid = False
            c.match_distribution(resource.distribution, initial.distribution, 'region carry')
            if initial.space == Space.ACT:
                if (resource.uses is None) != (initial.uses is None):
                    c.error('REGION_CARRY', 'carry cannot mix explicit and inferred use counts')
                    valid = False
                elif resource.uses is not None:
                    c.require(resource.uses == initial.uses, 'REGION_CARRY', 'carry retains its logical use count')
        state = env.regions.get(carry.initial)
        if (state is None or not state.filled or state.transferred
                or state.version != carry.initial_version):
            c.error('REGION_CARRY', 'initial carry must own current, filled contents')
            valid = False
        elif initial.space == Space.ACT:
            c.require(state.issued == 0, 'REGION_CARRY', 'initial activation must be wholly unconsumed')
        if carry.parameter in env.regions or carry.result in env.regions or carry.backedge in env.regions:
            c.error('REGION_CARRY', 'parameter/result are loop-owned aliases; backedge must be a fresh body region')
            valid = False
        if initial.shape is not None and parameter.shape is not None:
            c.distribution(parameter.distribution)
            c.shape(parameter.shape)
            if result.shape is not None:
                c.shape(result.shape)
            c.match_shape(parameter.shape, initial.shape, 'initial region carry')
        if initial.shape is not None and backedge.shape is not None and result.shape is not None:
            last = node.begin + ((node.end - node.begin - 1) // node.step) * node.step
            expected = []
            for dim, old in zip(backedge.shape, initial.shape):
                if (same_expr(dim, minimum(node.step, node.end - node.variable.expr))
                        and same_expr(old, minimum(node.step, node.end - (node.begin - node.step)))):
                    c.require(node.end > node.begin - node.step, 'REGION_CARRY',
                              'clipped tile carry requires a nonempty initial block')
                    expected.append((node.end - node.begin - 1) % node.step + 1)
                else:
                    expected.append(select(node.end > node.begin,
                        substitute(dim, {node.variable.id: last}), old))
            c.match_shape(result.shape, expected, 'region carry final shape')
    return valid


def initialize_region_parameters(c, node, env, child):
    for carry in node.region_carries:
        source = env.regions[carry.initial]
        source.transferred = True
        child.regions[carry.initial].transferred = True
        parameter = c.resources[carry.parameter]
        child.regions[carry.parameter] = replace(
            source.fork(), shape=parameter.shape, version=VersionRef(carry.parameter, node.id),
            transferred=False, issued=const(0), writes=const(0),
        )


def finish_region_iteration(c, node, result, terminal):
    for carry in node.region_carries:
        parameter_state = result.regions.get(carry.parameter)
        if (parameter_state is None or parameter_state.version != VersionRef(carry.parameter, node.id)):
            c.error('REGION_CARRY', 'carried parameter contents cannot be overwritten')
        source = result.regions.get(carry.backedge)
        if (source is None or not source.filled or source.transferred
                or source.version != carry.backedge_version):
            c.error('REGION_CARRY', 'every loop path must produce current, filled backedge contents')
            continue
        declaration = c.resources[carry.backedge]
        if declaration.space == Space.ACT:
            c.require(source.issued == 0, 'REGION_CARRY', 'backedge activation must be wholly unconsumed')
        if terminal is False:
            parameter = c.resources[carry.parameter]
            expected = tuple(substitute(dim, {node.variable.id: node.variable.expr + node.step})
                             for dim in parameter.shape)
            c.match_shape(source.shape, expected, 'nonterminal region carry shape')
        source.transferred = True


def export_region_results(c, node, env):
    for carry in node.region_carries:
        source = env.regions[carry.initial]
        source.transferred = True
        result = c.resources[carry.result]
        env.regions[carry.result] = replace(
            source.fork(), shape=result.shape, version=VersionRef(carry.result, node.id),
            transferred=False, issued=const(0), writes=const(0),
        )
