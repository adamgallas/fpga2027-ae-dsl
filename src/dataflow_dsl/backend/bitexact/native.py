"""Optional CmdExec kernels. Importing the numerical reference never selects them."""
from functools import cache
from importlib import import_module
from struct import pack
from types import ModuleType

from ...ir.vpu import Quant, Vec
from ...numeric.rom import load_rom
from ...numeric.vpu.executor import RowKernels
from ...numeric.vpu.maximum import stable_topk
from ...numeric.vpu.quant import Quantized
from ...numeric.vpu.templates import Fault, Row, VecResult
from ...quantization import DynamicInt, Scale


extension: ModuleType | None
try:
    extension = import_module("_dataflow_dsl_w4")
except ImportError:
    extension = None


def native_available() -> bool:
    """The W4 kernel is available. Earlier builds may lack whole-row VPU kernels."""
    return extension is not None


@cache
def _sfu_table() -> bytes:
    # Share the numeric reference's digest-checked machine ROMs. No second
    # table generator or per-instruction conversion of the 12K entries.
    return pack("<12288H", *load_rom("e6_sfu.mem"))


@cache
def _rr_table() -> bytes:
    return bytes(load_rom("e6_rr.mem"))


def _vec(ins: Vec, p: Row | None, q: Row | None, c: Row | None) -> VecResult:
    assert extension is not None
    data, terms, total, factor, maxima, flags = extension.vec(
        ins.template, ins.mode, ins.amax, p, q, c, _sfu_table(), _rr_table(),
    )
    return VecResult(data, terms, total, factor, maxima, Fault(flags))


def _quant(ins: Quant, words: Row, peaks: Row, factor: int) -> Quantized:
    assert extension is not None
    rule = ins.rule
    if isinstance(rule, DynamicInt):
        shift, step = rule.bits - 1, rule.scale == Scale.STEP
    else:
        shift, step = rule.fraction, False
    codes, headers = extension.quant(words, peaks, factor, shift, step, _rr_table())
    return Quantized(codes, headers, rule)


def _maximum(words: Row, k: int) -> tuple[tuple[int, int], ...]:
    # Maximum validates the instruction before dispatch. Older extensions
    # accelerate only the original TOP8 and ARGMAX shapes, or just W4.
    kernel = getattr(extension, "maximum", None)
    n = len(words)
    if kernel is not None and type(k) is int and (k == 8 and 8 <= n <= 256 or k == 1 and 1 <= n <= 4096):
        return kernel(words, k)
    return stable_topk(words, k)


vpu = RowKernels(
    vec=_vec if hasattr(extension, "vec") else None,
    quant=_quant if hasattr(extension, "quant") else None,
    maximum=_maximum,
)
