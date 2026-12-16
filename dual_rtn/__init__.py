"""Sign-Damped Rank-k Lagrangian Dual-RTN for fixed-scale 4-bit MXFP4 and FP8 weights."""
from .solver import (
    FP4_NIBBLE_LUT,
    FP4_SORTED_CODES,
    FP4_SORTED_VALS,
    dequant_fp4_1x32,
    dequant_fp8_32x32,
    dual_rtn_delta_fp8_,
    dual_rtn_fp4_,
    dual_rtn_fp8_,
    pack_fp4_codes,
)

__version__ = "0.2.0"
__all__ = [
    "FP4_NIBBLE_LUT",
    "FP4_SORTED_CODES",
    "FP4_SORTED_VALS",
    "dequant_fp4_1x32",
    "dequant_fp8_32x32",
    "dual_rtn_delta_fp8_",
    "dual_rtn_fp4_",
    "dual_rtn_fp8_",
    "pack_fp4_codes",
]
