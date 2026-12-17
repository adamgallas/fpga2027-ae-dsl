"""Integer models of the E6 lane units. Words default to unsigned E6M11 encodings."""
from .add import add, add_checked, neg
from .formats import (
    convert, convert_checked, decode, encode, narrow, require_word, shift_rne,
    shift_signed_rne, sign_extend18, widen,
)
from .mul import RawProduct, mul, mul_checked, mul_raw, round_e6
from .rr import reciprocal, rr_checked, rsqrt
from .sfu import Sfu, decay, sfu_checked, sigmoid, softplus

__all__ = [
    "RawProduct", "Sfu", "add", "add_checked", "convert", "convert_checked",
    "decay", "decode", "encode", "mul", "mul_checked", "mul_raw", "narrow",
    "neg", "reciprocal", "require_word", "round_e6", "rr_checked", "rsqrt",
    "sfu_checked", "shift_rne", "shift_signed_rne", "sigmoid", "sign_extend18",
    "softplus", "widen",
]
