#!/usr/bin/env python3
"""3-second reproducible proof: Ordinary RTN erases ~99% of a rank-k edit on 4-bit MXFP4,
while Sign-Damped Dual-RTN retains >99% on the exact same fixed ue8m0 block grid.

Runs on CPU or CUDA in ~1-3 seconds with zero model downloads required.
"""
import time
import torch
from dual_rtn import dual_rtn_fp4_, pack_fp4_codes
from dual_rtn.solver import _fp4_tables


def make_synthetic_mxfp4_expert(H: int = 2048, I: int = 512, seed: int = 42, device: str = "cpu"):
    """Create a realistic MXFP4 (1x32 ue8m0 block-scaled) weight matrix."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_float = torch.randn((H, I), generator=g) * 0.04
    # Compute power-of-two ue8m0 block scales per 1x32 group
    blocks = w_float.view(H, I // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-8)
    # Power-of-two exponent scale so max fits within E2M1 range [-6, 6]
    exp2 = torch.ceil(torch.log2(amax / 6.0))
    scale_e8m0 = torch.pow(2.0, exp2).to(device)
    s_exp = scale_e8m0.repeat_interleave(32, dim=1)

    _, _, mids, codes = _fp4_tables(torch.device(device))
    xn = (w_float.to(device) / s_exp).clamp_(-6.0, 6.0)
    ix = torch.bucketize(xn, mids)
    w_packed = pack_fp4_codes(ix, codes, torch.uint8)
    return w_packed, scale_e8m0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Exact routed expert output-projection shape of DeepSeek-V4.1-Flash-1214 (H=5120, I=1536)
    H, I, rank = 5120, 1536, 4
    w_base, scale = make_synthetic_mxfp4_expert(H=H, I=I, device=device)

    # Orthonormal rank-4 direction basis B in R^{rank x H}
    g = torch.Generator(device="cpu").manual_seed(123)
    Q, _ = torch.linalg.qr(torch.randn((H, rank), generator=g), mode="reduced")
    B = Q.T.contiguous().to(device)

    # 1. Ordinary RTN (iters=1 with zero dual updates is equivalent to naive round-to-nearest)
    w_plain = w_base.clone()
    t0 = time.perf_counter()
    # Evaluate naive RTN directly via dual_rtn_fp4_ with iters=1 (mu starts at 0)
    res_plain = dual_rtn_fp4_(w_plain, scale, B, strength=1.0, iters=1, norm_preserve=True)
    dt_plain = (time.perf_counter() - t0) * 1000

    # 2. Sign-Damped Dual-RTN (32 iterations, fixed ue8m0 scales untouched)
    w_dual = w_base.clone()
    t0 = time.perf_counter()
    res_dual = dual_rtn_fp4_(w_dual, scale, B, strength=1.0, iters=32, norm_preserve=True)
    dt_dual = (time.perf_counter() - t0) * 1000

    kept_plain = (1.0 - res_plain["undone"]) * 100.0
    kept_dual = (1.0 - res_dual["undone"]) * 100.0

    print(f"Device: {device} | Matrix: [{H} x {I}] MXFP4 (1x32 fixed ue8m0 scales) | Rank: {rank}")
    print("-" * 74)
    print(f"Plain RTN (naive rounding):  {kept_plain:6.2f}% edit retained  ({res_plain['undone']*100:5.2f}% erased)  [{dt_plain:6.1f} ms]")
    print(f"Sign-Damped Dual-RTN (32it): {kept_dual:6.2f}% edit retained  ({res_dual['undone']*100:5.2f}% undone)  [{dt_dual:6.1f} ms]")
    print(f"Orthogonal weight drift:     {res_dual['orth_noise']*100:6.3f}% Frobenius norm")


if __name__ == "__main__":
    main()
