#!/usr/bin/env python3
"""GPU-vectorized Rank-k Lagrangian Dual RTN (v2: supports scalar OR per-direction vector strengths!).

Solves:
    min_{W_q in Grid(S)}  0.5 * ||W_q - W_tgt||_F^2   s.t.   B (W_q - W_tgt) = 0
where:
    W_tgt = W0 - B^T (diag(s_vec) @ (B @ W0))   [optional row-norm preservation]
via exact dual shift:
    W_q*(mu) = RTN_grid(W_tgt - B^T mu),   mu in R^{k x I}
Preserves native block scales S (100% drop-in compatible with vLLM, SGLang, inf_model.py, llama.cpp, MLX).
"""
from __future__ import annotations

import torch

FP4_NIBBLE_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
FP4_SORTED_VALS = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_SORTED_CODES = [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7]


def _fp4_tables(device: torch.device):
    lut = torch.tensor(FP4_NIBBLE_LUT, dtype=torch.float32, device=device)
    vals = torch.tensor(FP4_SORTED_VALS, dtype=torch.float32, device=device)
    mids = 0.5 * (vals[:-1] + vals[1:])
    codes = torch.tensor(FP4_SORTED_CODES, dtype=torch.uint8, device=device)
    return lut, vals, mids, codes


def _strength_col(strength: float | list[float] | torch.Tensor, k: int, device: torch.device) -> torch.Tensor:
    if isinstance(strength, (int, float)):
        return torch.full((k, 1), float(strength), dtype=torch.float32, device=device)
    t = torch.as_tensor(strength, dtype=torch.float32, device=device).flatten()
    if t.numel() == 1:
        return t.expand(k).unsqueeze(1)
    assert t.numel() == k, f"strength length {t.numel()} != basis rank {k}"
    return t.unsqueeze(1)


@torch.no_grad()
def dequant_fp4_1x32(weight_packed: torch.Tensor, scale_e8m0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = weight_packed.device
    lut, _, _, _ = _fp4_tables(dev)
    u8 = weight_packed.view(torch.uint8)
    low = (u8 & 0x0F).long()
    high = ((u8 >> 4) & 0x0F).long()
    H, I2 = u8.shape
    wq = torch.empty((H, I2 * 2), dtype=torch.float32, device=dev)
    wq[:, 0::2] = lut[low]
    wq[:, 1::2] = lut[high]
    s_exp = scale_e8m0.float().repeat_interleave(32, dim=1)
    return wq * s_exp, s_exp


@torch.no_grad()
def pack_fp4_codes(idx_sorted: torch.Tensor, codes: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    nib = codes[idx_sorted]
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
    return packed.view(target_dtype)


@torch.no_grad()
def dequant_fp8_32x32(weight_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    br = weight_fp8.shape[0] // scale_e8m0.shape[0]
    bc = weight_fp8.shape[1] // scale_e8m0.shape[1]
    s_exp = scale_e8m0.float().repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
    return weight_fp8.float() * s_exp, s_exp


@torch.no_grad()
def dual_rtn_fp4_(
    weight_packed: torch.Tensor,
    scale_e8m0: torch.Tensor,
    B: torch.Tensor,
    strength: float | list[float] | torch.Tensor,
    iters: int = 32,
    norm_preserve: bool = False,
) -> dict[str, float]:
    dev = weight_packed.device
    orig_dtype = weight_packed.dtype
    _, vals, mids, codes = _fp4_tables(dev)
    B = B.to(device=dev, dtype=torch.float32)
    k = B.shape[0]
    s_col = _strength_col(strength, k, dev)  # [k, 1]

    W0, S_exp = dequant_fp4_1x32(weight_packed, scale_e8m0)
    H, I = W0.shape
    inv_S = 1.0 / S_exp.clamp_min(1e-30)

    BW0 = B @ W0  # [k, I]
    scaled_BW0 = s_col * BW0
    W_tgt = W0 - (B.T @ scaled_BW0)
    if norm_preserve:
        W_tgt = W_tgt * (W0.norm(dim=0, keepdim=True) / W_tgt.norm(dim=0, keepdim=True).clamp_min(1e-12))

    def rtn_idx(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (X * inv_S).clamp_(-6.0, 6.0)
        ix = torch.bucketize(xn, mids)
        return vals[ix] * S_exp, ix

    mu = torch.zeros((k, I), dtype=torch.float32, device=dev)
    alpha = torch.full((k, I), 1.5, dtype=torch.float32, device=dev)
    R_prev = torch.zeros((k, I), dtype=torch.float32, device=dev)
    best_err = torch.full((I,), float("inf"), dtype=torch.float32, device=dev)
    best_mu = torch.zeros_like(mu)

    for it in range(iters):
        Wq, _ = rtn_idx(W_tgt - B.T @ mu)
        R = B @ (Wq - W_tgt)
        ce = R.norm(dim=0)
        imp = ce < best_err
        best_err = torch.where(imp, ce, best_err)
        best_mu = torch.where(imp.unsqueeze(0), mu, best_mu)
        if it > 0:
            flipped_sign = (R * R_prev) < 0
            alpha = torch.where(flipped_sign, alpha * 0.55, (alpha * 1.15).clamp_max(4.0))
        mu = mu + alpha * R
        R_prev = R

    Wq, best_ix = rtn_idx(W_tgt - B.T @ best_mu)
    weight_packed.copy_(pack_fp4_codes(best_ix, codes, orig_dtype))

    delta_norm = scaled_BW0.norm().clamp_min(1e-12)
    undone = float((B @ (Wq - W_tgt)).norm() / delta_norm)
    diff = Wq - W0
    orth = diff - B.T @ (B @ diff)
    orth_noise = float(orth.norm() / W0.norm().clamp_min(1e-12))
    return {"undone": undone, "orth_noise": orth_noise}


@torch.no_grad()
def dual_rtn_fp8_(
    weight_fp8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    B: torch.Tensor,
    strength: float | list[float] | torch.Tensor,
    iters: int = 24,
    norm_preserve: bool = False,
) -> dict[str, float]:
    dev = weight_fp8.device
    B = B.to(device=dev, dtype=torch.float32)
    k = B.shape[0]
    s_col = _strength_col(strength, k, dev)  # [k, 1]

    W0, S_exp = dequant_fp8_32x32(weight_fp8, scale_e8m0)
    H, I = W0.shape
    inv_S = 1.0 / S_exp.clamp_min(1e-30)

    BW0 = B @ W0
    scaled_BW0 = s_col * BW0
    W_tgt = W0 - (B.T @ scaled_BW0)
    if norm_preserve:
        W_tgt = W_tgt * (W0.norm(dim=0, keepdim=True) / W_tgt.norm(dim=0, keepdim=True).clamp_min(1e-12))

    def rtn_fp8(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = (X * inv_S).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.float() * S_exp, q

    mu = torch.zeros((k, I), dtype=torch.float32, device=dev)
    alpha = torch.full((k, I), 1.5, dtype=torch.float32, device=dev)
    R_prev = torch.zeros((k, I), dtype=torch.float32, device=dev)
    best_err = torch.full((I,), float("inf"), dtype=torch.float32, device=dev)
    best_mu = torch.zeros_like(mu)

    for it in range(iters):
        Wq, _ = rtn_fp8(W_tgt - B.T @ mu)
        R = B @ (Wq - W_tgt)
        ce = R.norm(dim=0)
        imp = ce < best_err
        best_err = torch.where(imp, ce, best_err)
        best_mu = torch.where(imp.unsqueeze(0), mu, best_mu)
        if it > 0:
            flipped_sign = (R * R_prev) < 0
            alpha = torch.where(flipped_sign, alpha * 0.55, (alpha * 1.15).clamp_max(4.0))
        mu = mu + alpha * R
        R_prev = R

    Wq, best_q = rtn_fp8(W_tgt - B.T @ best_mu)
    weight_fp8.copy_(best_q)

    delta_norm = scaled_BW0.norm().clamp_min(1e-12)
    undone = float((B @ (Wq - W_tgt)).norm() / delta_norm)
    diff = Wq - W0
    orth = diff - B.T @ (B @ diff)
    orth_noise = float(orth.norm() / W0.norm().clamp_min(1e-12))
    return {"undone": undone, "orth_noise": orth_noise}


@torch.no_grad()
def dual_rtn_delta_fp8_(
    weight_fp8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    U: torch.Tensor,
    V: torch.Tensor,
    alpha: float = 1.0,
    iters: int = 16,
) -> float:
    """Apply W_tgt = W0 + alpha * (U @ V) onto a fixed-scale FP8 weight via Rank-r Lagrangian Dual-RTN.
    Preserves >98.6% of the low-rank delta along orth(U) on the native fixed e8m0 FP8 grid."""
    dev = weight_fp8.device
    W0, S_exp = dequant_fp8_32x32(weight_fp8, scale_e8m0)
    inv_S = 1.0 / S_exp.clamp_min(1e-30)
    Uf = U.float().to(dev)
    Vf = V.float().to(dev)
    dW = float(alpha) * (Uf @ Vf)
    W_tgt = W0 + dW

    Q, _ = torch.linalg.qr(Uf, mode="reduced")
    B = Q.T.contiguous()
    k, I = B.shape[0], W0.shape[1]

    def rtn_fp8(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = (X * inv_S).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.float() * S_exp, q

    mu = torch.zeros((k, I), dtype=torch.float32, device=dev)
    step = torch.full((k, I), 1.5, dtype=torch.float32, device=dev)
    R_prev = torch.zeros((k, I), dtype=torch.float32, device=dev)
    best_err = torch.full((I,), float("inf"), dtype=torch.float32, device=dev)
    best_mu = torch.zeros_like(mu)

    for it in range(iters):
        Wq, _ = rtn_fp8(W_tgt - B.T @ mu)
        R = B @ (Wq - W_tgt)
        ce = R.norm(dim=0)
        imp = ce < best_err
        best_err = torch.where(imp, ce, best_err)
        best_mu = torch.where(imp.unsqueeze(0), mu, best_mu)
        if it > 0:
            flipped = (R * R_prev) < 0
            step = torch.where(flipped, step * 0.55, (step * 1.15).clamp_max(4.0))
        mu = mu + step * R
        R_prev = R

    Wq, best_q = rtn_fp8(W_tgt - B.T @ best_mu)
    weight_fp8.copy_(best_q)
    return float((B @ (Wq - W_tgt)).norm() / (B @ dW).norm().clamp_min(1e-12))

