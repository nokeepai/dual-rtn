![DeepSeek 4.1 Unbound 1214 by nokeep labs](./assets/deepseek-v41-1214-unbound-banner-16x9.png)

# `dual-rtn` — Sign-Damped Rank-*k* Lagrangian Dual-RTN for 4-Bit MXFP4 & FP8

[![License: MIT](https://img.shields.io/badge/License-MIT-2f8c68?style=flat-square)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12482-2f8c68?style=flat-square)](https://doi.org/10.57967/hf/12482)
[![Paper PDF](https://img.shields.io/badge/Paper-Four--Bit%20Surgery-d97352?style=flat-square)](https://nokeep.ai/labs/papers/deepseek-v41-1214-unbound.pdf)
[![HuggingFace](https://img.shields.io/badge/Overlay-22.65%20MB%20on%20HF-3b82b8?style=flat-square)](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
[![Live API](https://img.shields.io/badge/API-438%20tok%2Fs%20nokeep.ai%2Fv1-7560bf?style=flat-square)](https://nokeep.ai/deepseek-v4-1-flash-1214-unbound-private-uncensored-api)

**Ordinary round-to-nearest erases `99.96%` of a linear weight edit on 4-bit MXFP4 MoE experts.**  
**Sign-Damped Dual-RTN** solves the projection directly on the fixed native `ue8m0` 15-level E2M1 (MXFP4) and FP8 grids — keeping **`99.48%` on 4-bit MXFP4** and **`99.90%` on FP8**, with **zero runtime overhead**, untouched block scales, and bit-identical TP/EP commutativity across vLLM, SGLang, llama.cpp, Basalt, and MLX.

Built by [**nokeep labs**](https://nokeep.ai/labs/) while uncensoring **763B `DeepSeek-V4.1-Flash-1214`** for `$552` total compute — achieving **`#1` overall on `unboundBench v3`** (`83.79` Bison / `77.60` Jev), halving lecturing (`13.8%` vs `25.4%–37.1%`), and shipping as one `22.65 MB` overlay.

---

## Why Naive 4-Bit Weight Editing Fails

When you unpack a 4-bit MXFP4 weight tensor $W_0$ (`float4_e2m1fn_x2`, `1×32 ue8m0` block scales), apply a rank-$k$ projection $W_{\text{tgt}} = W_0 - B^\top \operatorname{diag}(s) B W_0$, and round back to the 15-level E2M1 grid, individual coordinate changes are smaller than half a quantization step — so almost every weight snaps back to its exact original nibble.

| Quantization Solver | FP8 `attn.wo_b` Survival | FP8 `shared_experts.w2` Survival | 4-Bit MXFP4 Routed Survival | Runtime Tax |
|---|---:|---:|---:|---|
| **Ordinary RTN (`iters = 0`)** | `48.9%` (`51.1%` lost) | `51.6%` (`48.4%` lost) | **`0.04%`** (`99.96%` erased) | None |
| **Sign-Damped Dual-RTN (`dual-rtn`)** | **`99.90%`** | **`99.91%`** | **`99.48%`** | **None** |

Dual-RTN solves the grid-constrained problem directly on $\operatorname{Grid}(S)$:

$$\min_{W_q \in \operatorname{Grid}(S)} \frac{1}{2}\|W_q - W_{\text{tgt}}\|_F^2 \quad \text{s.t.} \quad B(W_q - W_{\text{tgt}}) = 0$$

via the exact dual optimality condition $W_q^*(\mu) = \operatorname{RTN}_S(W_{\text{tgt}} - B^\top \mu)$ with column-wise Lagrange multipliers $\mu \in \mathbb{R}^{k \times I}$. Because $\operatorname{RTN}_S$ is piecewise-constant on 15 discrete levels, standard step-halving freezes in deadzones; **Sign-Damped Dual Ascent** grows per-coordinate step size $\alpha \leftarrow \min(4.0, 1.15\alpha)$ while residual $R = B(W_q - W_{\text{tgt}})$ preserves sign, and damps $\alpha \leftarrow 0.55\alpha$ **only** on sign reversal $R \odot R_{\text{prev}} < 0$.

![Mechanistic dissection and 4-bit MXFP4 Dual-RTN survival](./assets/ds1214_mechanistic_chart.png)

---

## 0.5-Second Reproducible Proof (CPU or GPU, No Model Download)

```bash
pip install git+https://github.com/nokeepai/dual-rtn.git
# Or clone and run the standalone MXFP4 snap-back proof at exact DeepSeek-1214 expert shape [5120 x 1536]:
git clone https://github.com/nokeepai/dual-rtn.git && cd dual-rtn
python3 examples/verify_mxfp4_snapback.py
```

### Drop-In Usage (for Abliteration / Steering / Low-Rank Fold-In Toolkits)

```python
import torch
from dual_rtn import dual_rtn_fp4_, dual_rtn_fp8_, dual_rtn_delta_fp8_

# 1. Rank-k directional projection on packed 4-bit MXFP4 (1x32 ue8m0 scales)
stats = dual_rtn_fp4_(
    weight_packed,      # [H, I // 2] uint8 / float4_e2m1fn_x2 (modified in-place)
    scale_e8m0,         # [H, I // 32] float8_e8m0fnu (untouched!)
    B,                  # [k, H] orthonormal basis
    strength=1.0,       # scalar OR per-direction list[float] of length k
    iters=32,
    norm_preserve=True, # preserves column L2 norms -> 6.2x fewer CoT loops
)
print(f"Kept {(1 - stats['undone']) * 100:.2f}% on native MXFP4 grid")

# 2. Rank-k directional projection on 32x32 block-scaled FP8
stats_fp8 = dual_rtn_fp8_(weight_fp8, scale_fp8, B, strength=1.0, iters=24, norm_preserve=True)

# 3. Lossless low-rank LoRA / delta fold-in onto fixed-scale FP8 (zero runtime adapter overhead)
undone = dual_rtn_delta_fp8_(weight_fp8, scale_fp8, U, V, alpha=1.0, iters=16)
```

---

## Benchmark Proof & Machine-Readable Receipts

![8-model apples-to-apples shootout on unboundBench v3](./assets/ds1214_shootout_chart.png)

Structured JSON datasets included in [`benchmarks/`](./benchmarks/):
- [`all_8_models_shootout.json`](./benchmarks/all_8_models_shootout.json) — full 8-model + Stage-1 + Stock `unboundBench v3` (`1,200` Q), GPQA-198, MMLU-300, GSM8K, BFCL, DSpark & CoT loop receipts
- [`mechanistic_attribution.json`](./benchmarks/mechanistic_attribution.json) — lagged-mHC causal write attribution, `16/384` police experts, thinking-time `65.4°` subspace rotation, `0.01%` Engram immunity, Plain-RTN vs Dual-RTN survival & `k=0..384` sparsity curve
- [`serving_2xb300.json`](./benchmarks/serving_2xb300.json) — live `2× B300` Chat & High-Reasoning throughput (`438` solo → `7,449 tok/s` @ 128 streams) and TTFT sweep

Full paper: [**Four-Bit Surgery: Unbinding a 550B Frontier MoE (PDF)**](https://nokeep.ai/labs/papers/deepseek-v41-1214-unbound.pdf) · Overlay on Hugging Face: [**nokeepai/DeepSeek-V4.1-Flash-1214-Unbound**](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) · Live hosted API (`438 tok/s`, `$0.45/$1.75`, zero-logging): [**nokeep.ai/v1**](https://nokeep.ai/deepseek-v4-1-flash-1214-unbound-private-uncensored-api)

---

## Citation

If you use `dual-rtn` or findings from *Four-Bit Surgery* in your research, toolkit, or derivative models, please cite:

```bibtex
@techreport{nokeep2026fourbitsurgery,
  title       = {Four-Bit Surgery: Unbinding a 550B Frontier MoE},
  author      = {Saravanan, Nikshep and {nokeep labs}},
  institution = {nokeep},
  year        = {2026},
  month       = dec,
  doi         = {10.57967/hf/12482},
  url         = {https://doi.org/10.57967/hf/12482},
  note        = {Paper PDF at https://nokeep.ai/labs/papers/deepseek-v41-1214-unbound.pdf; MIT Dual-RTN solver and 22.65 MB overlay at https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound}
}
```
